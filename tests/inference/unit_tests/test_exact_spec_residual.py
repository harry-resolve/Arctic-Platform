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

"""The switch, the source edits, and what stock and edited samplers draw after a rejection.

The draws run on CPU in Triton's interpreter, which has no warps or races, and, where there is one, on a GPU.
"""

import functools
import inspect
import math
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.spec_decode import rejection_sampler
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as stock

from arctic_platform.inference.vllm import exact_spec_residual as patch

NEG_INF = float("-inf")
KEEP, RARE, REFUSED = 3, 7, 5
FAR = 1031  # in the second 1,024-token block
CUDA = torch.cuda.is_available()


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


def interpret_triton(monkeypatch):
    """Give vLLM a fresh Triton that runs kernels on CPU; it reads the setting on import."""
    from vllm import triton_utils

    loaded = [name for name in sys.modules if name.split(".")[0] == "triton"]
    for name in [name for name in loaded if not name.startswith("triton._C")]:  # an extension loads only once
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    import triton
    from triton.language.core import tensor
    from triton.language.extra import libdevice
    from triton.runtime.interpreter import TensorHandle

    for name in ("expm1", "log1p"):  # libdevice calls, which the interpreter lacks

        def compute(x, function=getattr(np, name)):
            with np.errstate(all="ignore"):  # log(0) and inf - inf are ordinary steps of the kernels
                return tensor(TensorHandle(function(x.handle.data), x.handle.dtype), x.type)

        monkeypatch.setattr(libdevice, name, compute)
    for name, real in (("triton", triton), ("tl", triton.language), ("tldevice", libdevice)):
        monkeypatch.setattr(triton_utils, name, real)


def cpu_samplers(monkeypatch):
    from vllm.v1.worker.gpu.sample import gumbel

    def load(name, source):
        module = types.ModuleType(name)
        exec(compile(source, f"<{name} on CPU>", "exec", dont_inherit=True), module.__dict__)
        return module

    interpret_triton(monkeypatch)
    monkeypatch.setitem(sys.modules, gumbel.__name__, load(gumbel.__name__, inspect.getsource(gumbel)))
    source = inspect.getsource(stock)
    return load("edited", patch.patched_source(source)).rejection_sample, load("stock", source).rejection_sample


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA, reason="needs a GPU"))])
def samplers(request, monkeypatch, exact):
    """``draw`` with the edited sampler, ``draw`` with the stock one, and how many requests a share needs."""
    edited, original = cpu_samplers(monkeypatch) if request.param == "cpu" else (exact, stock.rejection_sample)
    bind = functools.partial(functools.partial, draw, device=request.param)
    return bind(edited), bind(original), 500 if request.param == "cpu" else 20_000


def draw(rejection_sample, target, draft, n=32, vocab=64, accepted=False, *, device):
    """Verify one draft of REFUSED for ``n`` requests; return the tokens drawn in its place, or both if accepted."""

    def row(logits):
        out = torch.full((vocab,), NEG_INF, device=device)
        for token, value in logits.items():
            out[token] = value
        return out

    requests = torch.arange(n, dtype=torch.int32, device=device)
    rows = torch.arange(2, dtype=torch.int32, device=device).repeat(n)
    sampled, num_sampled = rejection_sample(
        target_logits=row(target).repeat(2 * n, 1),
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


def share_of_keep(drawn):
    return (drawn == KEEP).float().mean().item()


@pytest.mark.parametrize("vocab", [64, 154_880])
@pytest.mark.parametrize("draft", [{KEEP: 0.0, REFUSED: math.log(3e-8)}, {KEEP: 0.0}], ids=["rounded", "empty"])
def test_a_forced_token_is_drawn(samplers, draft, vocab):
    """The target allows one token, the draft is as sure of it, and max(p - q, 0) rounds to or is zero."""
    edited, original, _ = samplers
    n = 32 if vocab == 64 else 2
    assert original({KEEP: 0.0}, draft, n, vocab).unique().tolist() == [0]  # the fault
    assert edited({KEEP: 0.0}, draft, n, vocab).unique().tolist() == [KEEP]


def test_a_rare_token_keeps_its_share(samplers):
    """p and q leave the same 1e-7 on the common token and on the rare one."""
    edited, original, n = samplers
    target = {KEEP: 0.0, RARE: math.log(1e-7)}
    draft = {KEEP: 0.0, REFUSED: math.log(2e-7)}
    tolerance = 4 * math.sqrt(0.25 / n)
    drawn = edited(target, draft, n)
    assert set(drawn.unique().tolist()) == {KEEP, RARE}
    assert share_of_keep(drawn) == pytest.approx(0.5, abs=tolerance)
    if drawn.is_cuda:
        tolerance = 0.03  # stock's share is 0.37 or 0.54, by how the backend rounds exp
    assert abs(share_of_keep(original(target, draft, n)) - 0.5) > tolerance  # the fault


def test_a_block_with_residual_beats_one_that_fell_back_to_the_target(samplers):
    edited, _, _ = samplers
    assert edited({KEEP: 0.0, FAR: 0.0}, {KEEP: 0.0, REFUSED: 0.0}, vocab=2048).unique().tolist() == [FAR]
    assert edited({FAR: 0.0}, {FAR: 0.0}, vocab=2048).unique().tolist() == [FAR]


def test_the_token_after_an_accepted_draft_uses_its_own_request(samplers):
    """The insert reads the count and then increments it in place; on a GPU several warps race (vllm#66048)."""
    edited, _, _ = samplers
    n = 256
    assert edited({REFUSED: 0.0}, {REFUSED: 0.0}, n, accepted=True).tolist() == [[REFUSED, REFUSED]] * n


def test_an_ordinary_residual_keeps_its_shares(samplers):
    """Far from rounding: stock and edited kernels both follow max(p - q, 0)."""
    edited, original, n = samplers
    target = {KEEP: 1.0, RARE: 0.0, 9: -1.0}
    draft = {KEEP: 0.0, RARE: 0.5, REFUSED: 1.0}
    share = 0.84175952
    for sample in (edited, original):
        drawn = sample(target, draft, n)
        assert set(drawn.unique().tolist()) == {KEEP, 9}
        assert share_of_keep(drawn) == pytest.approx(share, abs=4 * math.sqrt(share * (1 - share) / n))
