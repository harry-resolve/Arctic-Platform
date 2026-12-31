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

"""The switch, the source edits, and (on a GPU) what the edited sampler draws after a rejection."""

import inspect
import math
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode import rejection_sampler
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as stock

from arctic_platform.inference.vllm import exact_spec_residual as patch
from arctic_platform.testing_utils import require_torch_gpu

NEG_INF = float("-inf")
KEEP, RARE, REFUSED = 3, 7, 5
N = 20_000


@pytest.fixture
def exact():
    return patch.exact_rejection_sample()


def config(**additional_config):
    return SimpleNamespace(additional_config=additional_config)


def test_switch():
    assert not patch.exact_spec_residual_enabled(SimpleNamespace(additional_config=None))
    assert not patch.exact_spec_residual_enabled(config())
    assert patch.exact_spec_residual_enabled(config(arctic_exact_spec_residual=True))
    with pytest.raises(ValueError, match="must be a boolean"):
        patch.exact_spec_residual_enabled(config(arctic_exact_spec_residual="1"))


def test_each_engine_keeps_its_own_setting(monkeypatch):
    """Engines built off, on, off in one process: only the second verifies with the edited kernels."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    def load_model(self):
        self.rejection_sampler = object.__new__(rejection_sampler.RejectionSampler) if self.speculates else None
        return "loaded"

    monkeypatch.setattr(GPUModelRunner, "load_model", load_model)
    patch.ensure_exact_spec_residual_patch()
    installed = GPUModelRunner.load_model
    patch.ensure_exact_spec_residual_patch()
    assert GPUModelRunner.load_model is installed

    def engine(speculates=True, **additional_config):
        runner = object.__new__(GPUModelRunner)
        runner.vllm_config, runner.speculates = config(**additional_config), speculates
        assert runner.load_model() == "loaded"
        return runner.rejection_sampler

    engines = [engine(), engine(arctic_exact_spec_residual=True), engine(arctic_exact_spec_residual=False)]
    used = [sampler._verify.__func__.__globals__["rejection_sample"] for sampler in engines]
    assert used == [stock.rejection_sample, patch.exact_rejection_sample(), stock.rejection_sample]
    assert used[0] is not used[1]
    assert engines[1]._verify.__self__ is engines[1]
    assert engine(speculates=False, arctic_exact_spec_residual=True) is None


def test_other_vllm_source_is_refused():
    with pytest.raises(RuntimeError, match="another rejection_sampler_utils.py"):
        patch.patched_source(inspect.getsource(stock) + "\n")


def test_triton_reads_the_edited_kernels(exact):
    """Triton takes a kernel's text from ``inspect`` and its compile-time arguments from the annotations."""
    assert inspect.signature(exact) == inspect.signature(stock.rejection_sample)
    for name in ("_compute_local_logits_stats_kernel", "_rejection_kernel", "_resample_kernel"):
        # vLLM replaces triton.jit by a stub without ``fn`` on a host without a GPU.
        edited, original = (getattr(k, "fn", k) for k in (exact.__globals__[name], getattr(stock, name)))
        assert inspect.signature(edited) == inspect.signature(original)
        assert inspect.getsource(edited) != inspect.getsource(original)


def draw(rejection_sample, target, draft, n=N, vocab=64, accepted=False):
    """Verify one draft of REFUSED for ``n`` requests; return the tokens drawn in its place, or both if accepted."""
    device = torch.device("cuda")

    def row(logits):
        out = torch.full((vocab,), NEG_INF, device=device)
        for token, value in logits.items():
            out[token] = value
        return out

    target_logits = row(target).repeat(2 * n, 1)
    requests = torch.arange(n, dtype=torch.int32, device=device)
    rows = torch.arange(2, dtype=torch.int32, device=device).repeat(n)
    sampled, num_sampled = rejection_sample(
        target_logits=target_logits,
        draft_logits=row(draft).repeat(n, 1, 1),
        draft_sampled=torch.tensor([0, REFUSED], device=device).repeat(n),
        cu_num_logits=torch.arange(0, 2 * n + 1, 2, dtype=torch.int32, device=device),
        pos=rows,
        idx_mapping=requests,
        expanded_idx_mapping=requests.repeat_interleave(2),
        expanded_local_pos=rows,
        temperature=torch.ones(n, device=device),
        seed=torch.arange(n, dtype=torch.int64, device=device),
        num_speculative_steps=1,
    )
    assert num_sampled.unique().tolist() == [2 if accepted else 1]
    return sampled[:, :2] if accepted else sampled[:, 0]


# (target logits, draft logits, share of KEEP in max(p - q, 0)); the target forbids REFUSED.
FORCED = ({KEEP: 0.0}, {KEEP: 0.0, REFUSED: math.log(3e-8)}, 1.0)
EMPTY = ({KEEP: 0.0}, {KEEP: 0.0}, 1.0)
FAR = 1031  # in the second 1,024-token block
SHARED = ({KEEP: 0.0, RARE: math.log(1e-7)}, {KEEP: 0.0, REFUSED: math.log(2e-7)}, 0.5)


@require_torch_gpu
@pytest.mark.parametrize("vocab", [64, 154_880])
@pytest.mark.parametrize("case", [FORCED, EMPTY], ids=["rounded_to_zero", "exactly_empty"])
def test_a_forced_token_is_drawn(exact, case, vocab):
    target, draft, _ = case
    n = N if vocab == 64 else 64
    assert draw(stock.rejection_sample, target, draft, n, vocab).unique().tolist() == [0]  # the fault
    assert draw(exact, target, draft, n, vocab).unique().tolist() == [KEEP]


@require_torch_gpu
def test_a_rare_token_keeps_its_share(exact):
    target, draft, share = SHARED
    tolerance = 5 * math.sqrt(share * (1 - share) / N)
    drawn = draw(exact, target, draft)
    assert set(drawn.unique().tolist()) == {KEEP, RARE}
    assert (drawn == KEEP).float().mean().item() == pytest.approx(share, abs=tolerance)
    stock_share = (draw(stock.rejection_sample, target, draft) == KEEP).float().mean().item()
    assert abs(stock_share - share) > tolerance  # the fault


@require_torch_gpu
def test_a_block_with_residual_beats_one_that_fell_back_to_the_target(exact):
    target, draft = {KEEP: 0.0, FAR: 0.0}, {KEEP: 0.0, REFUSED: 0.0}
    assert draw(exact, target, draft, vocab=2048).unique().tolist() == [FAR]
    assert draw(exact, {FAR: 0.0}, {FAR: 0.0}, vocab=2048).unique().tolist() == [FAR]


@require_torch_gpu
def test_the_token_after_an_accepted_draft_uses_its_own_request(exact):
    """Every draft accepted: the insert reads the count, then increments it in place (vllm#66048)."""
    n = 4096
    drawn = draw(exact, {REFUSED: 0.0}, {REFUSED: 0.0}, n, accepted=True)
    assert drawn.tolist() == [[REFUSED, REFUSED]] * n


@require_torch_gpu
def test_an_ordinary_residual_keeps_its_shares(exact):
    """Far from rounding: stock and edited kernels both follow max(p - q, 0)."""
    target = {KEEP: 1.0, RARE: 0.0, 9: -1.0}
    draft = {KEEP: 0.0, RARE: 0.5, REFUSED: 1.0}
    share = 0.84175952
    for sample in (exact, stock.rejection_sample):
        drawn = draw(sample, target, draft)
        assert set(drawn.unique().tolist()) == {KEEP, 9}
        assert (drawn == KEEP).float().mean().item() == pytest.approx(
            share, abs=5 * math.sqrt(share * (1 - share) / N)
        )
