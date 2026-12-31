# Copyright 2026 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rejection-sampling residual that FP32 does not round away (Model Runner V2, off by default).

After it rejects a draft, vLLM 0.33.0 draws from ``max(p - q, 0)``, computed from FP32
log-probs ``logit - logsumexp``. If the target and the draft are both almost certain of the
same token, that token's residual rounds to zero. Then either

- no token has any residual, every score is -inf, and the argmax returns token 0 with a
  -inf log-prob, even where a grammar forbids token 0; or
- a rare token holds the only residual left and is drawn far more often than ``p`` says,
  while the reported log-prob stays the target's.

Two upstream changes are applied to vLLM's own source:

- vllm-project/vllm#65176 (open): each logsumexp stays split into (max, correction), and the
  residual uses ``expm1``, so a residual of any size survives.
- vllm-project/vllm#74688 (merged 2026-12-28, not in 0.35.0): if the residual is still empty
  over the whole vocabulary, the token is drawn from ``p``.

Enable with ``--additional-config '{"arctic_exact_spec_residual": true}'``. Without the key
nothing in vLLM is replaced. Remove once the pinned vLLM has both changes.
"""

from __future__ import annotations

import hashlib
import inspect
import types
from typing import Any

EXACT_SPEC_RESIDUAL_KEY = "arctic_exact_spec_residual"
# rejection_sampler_utils.py as shipped in vLLM 0.33.0; the edits below were checked against this text only.
_SOURCE_SHA256 = "a4167068d1d10a36c130e2924b12cbf01f99c968f2fcf47e75a1129d3d8022c8"


def exact_spec_residual_enabled(vllm_config: Any) -> bool:
    additional_config = getattr(vllm_config, "additional_config", None)
    if not isinstance(additional_config, dict):
        return False
    value = additional_config.get(EXACT_SPEC_RESIDUAL_KEY, False)
    if not isinstance(value, bool):
        raise ValueError(f"additional_config[{EXACT_SPEC_RESIDUAL_KEY!r}] must be a boolean, got {value!r}")
    return value


def patched_source(source: str) -> str:
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != _SOURCE_SHA256:
        raise RuntimeError(
            f"{EXACT_SPEC_RESIDUAL_KEY} was written for another rejection_sampler_utils.py (got sha256 {digest})"
        )
    for old, new in _EDITS:
        if source.count(old) != 1:
            raise RuntimeError(f"{EXACT_SPEC_RESIDUAL_KEY}: an edit does not apply exactly once")
        source = source.replace(old, new)
    return source


def install_exact_spec_residual() -> None:
    """Point vLLM's rejection sampler at a copy of its kernels with the edits applied."""
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils

    if getattr(rejection_sampler.rejection_sample, "_arctic_exact_spec_residual", False):
        return
    # Triton reads a kernel's source and globals from its module, so the copy needs a real file name and namespace.
    module = types.ModuleType(rejection_sampler_utils.__name__ + "_arctic")
    module.__file__ = f"<{module.__name__}>"
    source = patched_source(inspect.getsource(rejection_sampler_utils))
    _register_source(module, source)
    # dont_inherit: this file's postponed annotations would turn Triton's tl.constexpr markers into strings.
    exec(compile(source, module.__file__, "exec", dont_inherit=True), module.__dict__)
    module.rejection_sample._arctic_exact_spec_residual = True
    rejection_sampler.rejection_sample = module.rejection_sample
    init_logger(__name__).info("%s: installed", EXACT_SPEC_RESIDUAL_KEY)


def _register_source(module: types.ModuleType, source: str) -> None:
    import linecache
    import sys

    sys.modules[module.__name__] = module
    linecache.cache[module.__file__] = (len(source), None, source.splitlines(True), module.__file__)


def ensure_exact_spec_residual_patch() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    original_init = GPUModelRunner.__init__
    if getattr(original_init, "_arctic_exact_spec_residual", False):
        return

    def __init__(self, vllm_config, *args, **kwargs):
        if exact_spec_residual_enabled(vllm_config):
            install_exact_spec_residual()
        original_init(self, vllm_config, *args, **kwargs)

    __init__._arctic_exact_spec_residual = True
    GPUModelRunner.__init__ = __init__


# (text in vLLM 0.33.0, replacement)
_EDITS = (
    (
        """@triton.jit
def _compute_global_logsumexp(
""",
        """@triton.jit
def _compute_max_and_sumexp_excluding_max(logits, BLOCK_SIZE: tl.constexpr):
    # The sum excludes one max element, i.e. its exp(0) = 1, so that the small
    # remainder is not rounded away by 1 + eps (Barron, "A Fix for Softmax").
    max, max_idx = tl.max(logits, axis=0, return_indices=True)
    others = tl.where(tl.arange(0, BLOCK_SIZE) != max_idx, tl.exp(logits - max), 0.0)
    sumexp = tl.where(max > float("-inf"), tl.sum(others), 0.0)
    return max, sumexp


@triton.jit
def _compute_global_logsumexp(
""",
    ),
    (
        """    local_sumexp_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    maxes = tl.load(
""",
        """    local_sumexp_stride,
    logit_idx,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
):
    # Returns logsumexp as (global_max, correction). Adding a small correction
    # to a large max rounds it away in fp32, so the two are kept separate.
    blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
    blocks_mask = blocks < vocab_num_blocks
    maxes = tl.load(
""",
    ),
    (
        """    global_max = tl.max(maxes, axis=0)
    global_lse = global_max + tl.log(tl.sum(sumexps * tl.exp(maxes - global_max)))
    return global_lse
""",
        """    # Local sumexps exclude each block's max. Only the one global max is
    # excluded from the total, so add the other blocks' maxes back in.
    global_max, max_block = tl.max(maxes, axis=0, return_indices=True)
    scaled = tl.where(
        blocks == max_block,
        sumexps,
        (1.0 + sumexps) * tl.exp(maxes - global_max),
    )
    correction = tldevice.log1p(tl.sum(scaled))
    correction = tl.where(global_max > float("-inf"), correction, 0.0)
    return global_max, correction


@triton.jit
def _log_softmax(logits, global_max, correction):
    # (logits - max) - correction, not logits - (max + correction).
    shifted = tl.where(logits > float("-inf"), logits - global_max, float("-inf"))
    return shifted - correction
""",
    ),
    (
        """        #   p * (1 - M_b(draft_token)).
        target_lse = _compute_global_logsumexp(
            target_local_max_ptr,
""",
        """        #   p * (1 - M_b(draft_token)).
        target_max, target_correction = _compute_global_logsumexp(
            target_local_max_ptr,
""",
    ),
    (
        """        m_b = tl.exp(target_logit - target_lse)
""",
        """        m_b = tl.exp(_log_softmax(target_logit, target_max, target_correction))
""",
    ),
    (
        """    target_log_prob = target_logit - target_lse
""",
        """    target_log_prob = _log_softmax(target_logit, target_lse[0], target_lse[1])
""",
    ),
    (
        """        draft_log_prob = draft_logit - draft_lse
    else:
        # One-hot draft: q(token) = 1, log_q = 0.
        draft_log_prob = 0.0
        draft_lse = 0.0
""",
        """        draft_log_prob = _log_softmax(draft_logit, draft_lse[0], draft_lse[1])
    else:
        # One-hot draft: q(token) = 1, log_q = 0.
        draft_log_prob = 0.0
        draft_lse = (0.0, 0.0)
    # The logsumexps are returned as (max, correction) tuples.
""",
    ),
    (
        """        target_max, target_sumexp = _compute_max_and_sumexp(target_logits)
""",
        """        target_max, target_sumexp = _compute_max_and_sumexp_excluding_max(
            target_logits, BLOCK_SIZE
        )
""",
    ),
    (
        """            draft_max, draft_sumexp = _compute_max_and_sumexp(draft_logits)
""",
        """            draft_max, draft_sumexp = _compute_max_and_sumexp_excluding_max(
                draft_logits, BLOCK_SIZE
            )
""",
    ),
    (
        """    # [num_reqs]
    target_rejected_logsumexp_ptr,
    # [num_reqs]
""",
        """    # [num_reqs, 2]
    target_rejected_logsumexp_ptr,
    # [num_reqs, 2]
""",
    ),
    (
        """    target_lse = 0.0
    draft_lse = 0.0
""",
        """    target_max = 0.0
    target_correction = 0.0
    draft_max = 0.0
    draft_correction = 0.0
""",
    ),
    (
        """                    target_lse = step_target_lse
                    draft_lse = step_draft_lse
""",
        """                    target_max, target_correction = step_target_lse
                    draft_max, draft_correction = step_draft_lse
""",
    ),
    (
        """        rejected_idx = start_idx + accepted_length
        target_lse = _compute_global_logsumexp(
            target_local_max_ptr,
""",
        """        rejected_idx = start_idx + accepted_length
        target_max, target_correction = _compute_global_logsumexp(
            target_local_max_ptr,
""",
    ),
    (
        """            draft_lse = _compute_global_logsumexp(
""",
        """            draft_max, draft_correction = _compute_global_logsumexp(
""",
    ),
    (
        """    tl.store(target_rejected_logsumexp_ptr + req_idx, target_lse)
    tl.store(draft_rejected_logsumexp_ptr + req_idx, draft_lse)
""",
        """    tl.store(target_rejected_logsumexp_ptr + 2 * req_idx, target_max)
    tl.store(target_rejected_logsumexp_ptr + 2 * req_idx + 1, target_correction)
    tl.store(draft_rejected_logsumexp_ptr + 2 * req_idx, draft_max)
    tl.store(draft_rejected_logsumexp_ptr + 2 * req_idx + 1, draft_correction)
""",
    ),
    (
        """def _resample_kernel(
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
""",
        """def _resample_kernel(
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, 2 * num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
""",
    ),
    (
        """    target_logits_stride,
    # [num_reqs]
    target_rejected_logsumexp_ptr,
""",
        """    target_logits_stride,
    # [num_reqs, 2]
    target_rejected_logsumexp_ptr,
""",
    ),
    (
        """    draft_logits_stride_1,
    # [num_reqs]
    draft_rejected_logsumexp_ptr,
""",
        """    draft_logits_stride_1,
    # [num_reqs, 2]
    draft_rejected_logsumexp_ptr,
""",
    ),
    (
        """
    # Compute the residual logits to resample the rejected token from.
""",
        """
    # Two value slots per block: the first if its token is drawn from the residual, the
    # second if the block's residual is empty and it is drawn from the target. The other holds -inf.
    local_argmax_ptr = (
        resampled_local_argmax_ptr + req_idx * resampled_local_argmax_stride + block_idx
    )
    residual_max_ptr = (
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx
    )
    target_max_ptr = residual_max_ptr + tl.num_programs(1)

    # Compute the residual logits to resample the rejected token from.
""",
    ),
    (
        """        target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx)
        draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx)
        target_log_probs = target_logits - target_lse
""",
        """        target_log_probs = _log_softmax(
            target_logits,
            tl.load(target_rejected_logsumexp_ptr + 2 * req_idx),
            tl.load(target_rejected_logsumexp_ptr + 2 * req_idx + 1),
        )
""",
    ),
    (
        """        draft_log_probs = draft_logits - draft_lse
""",
        """        draft_log_probs = _log_softmax(
            draft_logits,
            tl.load(draft_rejected_logsumexp_ptr + 2 * req_idx),
            tl.load(draft_rejected_logsumexp_ptr + 2 * req_idx + 1),
        )
""",
    ),
    (
        """        #   log(max(exp(a) - exp(b), 0)) = a + log(max(1 - exp(b - a), 0))
        ratio = tl.exp(draft_log_probs - target_log_probs)
        residual_logits = tl.where(
            ratio < 1.0,
            target_log_probs + tldevice.log1p(-ratio),
""",
        """        #   log(max(exp(a) - exp(b), 0)) = a + log(-expm1(b - a)) if b < a
        # expm1 keeps 1 - exp(b - a) > 0 when b - a rounds exp to 1. b = -inf
        # gives a; a = -inf, b >= a, and NaN fail b - a < 0 and give -inf.
        delta = draft_log_probs - target_log_probs
        residual_logits = tl.where(
            delta < 0.0,
            target_log_probs + tl.log(-tldevice.expm1(delta)),
""",
    ),
    (
        """        ).to(tl.float32)

""",
        """        ).to(tl.float32)

    # A block where max(p - q, 0) holds no token draws from p instead.
    residual_empty = tl.max(residual_logits, axis=0) == float("-inf")
    residual_logits = tl.where(residual_empty, target_logits, residual_logits)

""",
    ),
    (
        """    token_id = block_idx * BLOCK_SIZE + idx
    tl.store(
        resampled_local_argmax_ptr
        + req_idx * resampled_local_argmax_stride
        + block_idx,
        token_id,
    )
    tl.store(
        resampled_local_max_ptr + req_idx * resampled_local_max_stride + block_idx,
        value,
    )
""",
        """    tl.store(local_argmax_ptr, block_idx * BLOCK_SIZE + idx)
    tl.store(residual_max_ptr, tl.where(residual_empty, float("-inf"), value))
    tl.store(target_max_ptr, tl.where(residual_empty, value, float("-inf")))
""",
    ),
    (
        """    num_sampled_ptr,
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
""",
        """    num_sampled_ptr,
    # [num_reqs, num_blocks]
    resampled_local_argmax_ptr,
    resampled_local_argmax_stride,
    # [num_reqs, 2 * num_blocks]
    resampled_local_max_ptr,
    resampled_local_max_stride,
""",
    ),
    (
        """    )
    # NaN max values (from NaN target logits) make tl.argmax return an
""",
        """    )
    if tl.max(resampled_local_max, axis=0) == float("-inf"):
        # No residual mass in any block (q covers p to FP32 precision, where the
        # residual is undefined): take the blocks' draws from p, which keeps the
        # token in the target's support.
        resampled_local_max = tl.load(
            resampled_local_max_ptr
            + req_idx * resampled_local_max_stride
            + resample_num_blocks
            + block,
            mask=mask,
            other=float("-inf"),
        )
    # NaN max values (from NaN target logits) make tl.argmax return an
""",
    ),
    (
        """    target_rejected_logsumexp = target_logits.new_empty(num_reqs, dtype=torch.float32)
    draft_rejected_logsumexp = target_logits.new_empty(num_reqs, dtype=torch.float32)
""",
        """    # (max, correction) of the rejected position's logsumexp.
    target_rejected_logsumexp = target_logits.new_empty(
        num_reqs, 2, dtype=torch.float32
    )
    draft_rejected_logsumexp = target_logits.new_empty(num_reqs, 2, dtype=torch.float32)
""",
    ),
    (
        """        num_reqs,
        resample_num_blocks,
        dtype=torch.float64 if use_fp64 else torch.float32,
""",
        """        num_reqs,
        2 * resample_num_blocks,
        dtype=torch.float64 if use_fp64 else torch.float32,
""",
    ),
)
