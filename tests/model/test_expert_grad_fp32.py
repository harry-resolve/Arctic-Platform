# Copyright 2025 Snowflake Inc.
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
"""``ARCTIC_EXPERT_WEIGHT_GRAD_FP32``: FP32 expert weight gradients beside autograd's unchanged BF16 ones."""

import dataclasses
import os
import types

import pytest
import torch
import torch.distributed as dist
import torch.nn.utils.parametrize
from torch.utils.checkpoint import checkpoint

from arctic_platform.model.implementations.moe import expert_grad_fp32
from arctic_platform.model.implementations.moe import expert_replicas
from arctic_platform.model.implementations.moe import ultraep_replicas
from arctic_platform.model.implementations.moe.distributed import expert_parallel
from arctic_platform.model.implementations.moe.distributed.token_permute import permute_tokens
from arctic_platform.model.implementations.moe.distributed.token_permute import unpermute_tokens
from arctic_platform.model.implementations.moe.layers import moe
from arctic_platform.model.implementations.moe.layers.checkpointing import checkpoint_method
from arctic_platform.model.implementations.moe.routing_weights import apply_routing_weights

from . import test_virtual_hosts as virtual

NAMES = ("w1", "w2", "w3")
DIM, HIDDEN = 24, 16
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]


@pytest.fixture
def switch(monkeypatch):
    def set_switch(on: bool):
        monkeypatch.setenv(expert_grad_fp32.ENV, "1" if on else "0")

    set_switch(True)
    return set_switch


def _experts(num_experts=8, dim=DIM, hidden=HIDDEN, fold=True, limit=None):
    torch.manual_seed(0)
    experts = moe.GroupedExperts(dim, hidden, num_experts, use_grouped_mm=True, swiglu_limit=limit)
    experts.to(torch.bfloat16)
    experts.fp32_routed_weighting = fold
    with torch.no_grad():
        for parameter in experts.parameters():
            parameter.normal_(std=0.3)
    return experts


def _batch(counts, dim=DIM, padding=0):
    generator = torch.Generator().manual_seed(1)
    rows = sum(counts) + padding
    x = torch.randn(rows, dim, generator=generator).bfloat16()
    scores = torch.rand(rows, generator=generator)
    grad = torch.randn(rows, dim, generator=generator).bfloat16()
    return x, torch.tensor(counts), scores, grad


def _take(experts):
    """The FP32 gradients, removed from the parameters as their consumer does."""
    grads = {}
    for name in NAMES:
        param = getattr(experts, name)
        grads[name] = param._arctic_fp32_grad
        del param._arctic_fp32_grad
        assert grads[name].dtype == torch.float32 and grads[name].shape == param.shape
        assert grads[name].is_contiguous()
    return grads


def _run(experts, x, counts, scores, grad):
    x, scores = x.clone().requires_grad_(), scores.clone().requires_grad_()
    out = experts(x, counts, scores)
    out.backward(grad)
    return out.detach(), x.grad, scores.grad


@pytest.fixture
def magnitudes(monkeypatch):
    """Per parameter, sum over rows of |grad_out| * |input|: the scale of FP32 summation error."""
    totals = {}
    add = expert_grad_fp32.Fp32GradSink.add

    def spy(sink, grad_out, inputs, saved_counts):
        total = totals.setdefault(id(sink.param), torch.zeros(sink.param.shape, dtype=torch.float64))
        start = 0
        for expert, count in enumerate(sink.counts, sink.first_expert):
            rows = slice(start, start + count)
            total[expert] += grad_out[rows].double().abs().t() @ inputs[rows].double().abs()
            start += count
        return add(sink, grad_out, inputs, saved_counts)

    monkeypatch.setattr(expert_grad_fp32.Fp32GradSink, "add", spy)
    return totals


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fold", [True, False])
def test_a_small_gradient_beside_cancelling_parts_survives_in_fp32_only(switch, fold, device):
    """Rows weighted +1 and 2**-8 on one copy, -1 on another. Every other factor is a power of two, so each copy's
    true gradient is 1 + 2**-8 and -1 times a power of two: FP32 holds both, BF16 rounds the first to 1."""
    experts = _experts(num_experts=2, dim=8, hidden=8, fold=fold).to(device)
    with torch.no_grad():
        # Rows of ones: gate 16 (where silu is the identity in BF16), up 1, hidden 16.
        experts.w1.fill_(2.0)
        experts.w3.fill_(0.125)
        experts.w2.fill_(1.0)
    fp32, bf16 = [], []
    for output_grads in ([1.0, 2.0**-8], [-1.0]):
        rows = len(output_grads)
        grad = torch.tensor(output_grads).bfloat16()[:, None].expand(rows, 8).contiguous()
        experts.zero_grad(set_to_none=True)
        ones, counts = torch.ones(rows, 8).bfloat16().to(device), torch.tensor([0, rows]).to(device)
        _run(experts, ones, counts, torch.full((rows,), 0.5).to(device), grad.to(device))
        fp32.append(_take(experts))
        bf16.append({name: getattr(experts, name).grad.float() for name in NAMES})
    # Routed output gradient 0.5 g; hidden gradient 8 * 0.5 g; gate factor 1 (up), up factor 16 (silu(gate)).
    for name, unit in (("w1", 4.0), ("w2", 8.0), ("w3", 64.0)):
        total = fp32[0][name] + fp32[1][name]
        assert (total[1] == unit * 2.0**-8).all(), (name, total[1])
        assert (total[0] == 0).all()
        assert (bf16[0][name] + bf16[1][name] == 0).all(), name


def test_four_copies_sum_to_the_unsplit_gradient(switch, magnitudes):
    """Each FP32 gradient sums at most n products and the comparison adds four parts, so both are within
    (n + 4) * 2**-24 of the exact sum, relative to the sum of the products' magnitudes."""
    experts = _experts()
    counts = [16, 4, 0, 8, 12, 32, 4, 20]
    x, count_tensor, scores, grad = _batch(counts)
    _run(experts, x, count_tensor, scores, grad)
    whole = _take(experts)
    scale = {name: magnitudes[id(getattr(experts, name))].clone() for name in NAMES}
    expert_of_row = torch.repeat_interleave(torch.arange(8), count_tensor)
    parts = []
    for copy in range(4):
        rows = torch.arange(len(x)) % 4 == copy
        split = torch.bincount(expert_of_row[rows], minlength=8)
        _run(experts, x[rows], split, scores[rows], grad[rows])
        parts.append(_take(experts))
    for name in NAMES:
        error = (sum(part[name] for part in parts).double() - whole[name].double()).abs()
        assert (error <= 2 * (max(counts) + 4) * 2.0**-24 * scale[name]).all(), name
        assert whole[name].abs().sum() > 0


@pytest.mark.parametrize("fold", [True, False])
@pytest.mark.parametrize("limit", [None, 0.5])
def test_autograd_results_are_bit_equal_on_and_off(switch, fold, limit):
    counts = [5, 0, 7, 3, 0, 9, 1, 6]
    batch = _batch(counts, padding=3)
    results = {}
    for on in (False, True):
        switch(on)
        experts = _experts(fold=fold, limit=limit)
        seen = []
        for name in NAMES:
            getattr(experts, name).register_hook(lambda g, name=name: seen.append((name, g.clone())))
        out = _run(experts, *batch)
        out = [result[: sum(counts)] for result in out]  # the grouped GEMM leaves padding rows uninitialized
        order = [name for name, _ in seen]
        results[on] = (*out, *(getattr(experts, name).grad for name in NAMES), *(g for _, g in seen)), order
        assert all(hasattr(getattr(experts, name), "_arctic_fp32_grad") == on for name in NAMES)
    assert results[True][1] == results[False][1]
    for off, on in zip(results[False][0], results[True][0], strict=True):
        assert on.dtype == off.dtype and torch.equal(on, off)
    # The BF16 gradient is the same sum rounded once more: one BF16 ulp, plus slack where terms cancel.
    for name, bf16 in ((name, getattr(experts, name).grad.float()) for name in NAMES):
        fp32 = getattr(experts, name)._arctic_fp32_grad
        torch.testing.assert_close(bf16, fp32, rtol=2.0**-7, atol=1e-5 * fp32.abs().max().item())
        assert not torch.equal(bf16, fp32)


def test_off_never_enters_the_fp32_path(switch, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("called with the switch off")

    for name in ("open_sinks", "record", "check_supported"):
        monkeypatch.setattr(expert_grad_fp32, name, fail)
    switch(False)
    _run(_experts(), *_batch([2] * 8))


def test_experts_without_rows_get_zeros(switch):
    experts = _experts()
    _run(experts, *_batch([0, 4, 0, 0, 3, 0, 0, 0]))
    for gradient in _take(experts).values():
        assert (gradient.abs().sum(dim=(1, 2)) > 0).tolist() == [False, True, False, False, True, False, False, False]
    _run(experts, *_batch([0] * 8, padding=2))
    for gradient in _take(experts).values():
        assert (gradient == 0).all()


def _call_slice(experts, bounds, *args):
    views = {name: getattr(experts, name)[slice(*bounds)] for name in NAMES}
    for name, view in views.items():
        view._arctic_expert_slice = (getattr(experts, name), bounds[0])
    return torch.func.functional_call(experts, views, args)


def test_calls_on_expert_slices_equal_one_full_call(switch):
    """Four calls, each on a quarter of the experts. Every expert's rows meet the same products in either form."""
    counts = [5, 0, 7, 3, 4, 9, 1, 6]
    x, count_tensor, scores, grad = _batch(counts)
    experts = _experts()
    _run(experts, x, count_tensor, scores, grad)
    whole = _take(experts)
    whole_bf16 = {name: getattr(experts, name).grad for name in NAMES}
    experts.zero_grad(set_to_none=True)
    seen = {}
    for name in NAMES:
        param = getattr(experts, name)
        param.register_hook(lambda g, name=name, p=param: seen.update({name: p._arctic_fp32_grad.clone()}))
    rows = [0, *torch.cumsum(count_tensor, 0).tolist()]
    outputs = []
    for first in range(0, 8, 2):
        span = slice(rows[first], rows[first + 2])
        args = x[span], count_tensor[first : first + 2], scores[span]
        outputs.append(_call_slice(experts, (first, first + 2), *args))
    torch.cat(outputs).backward(grad)
    sliced = _take(experts)
    for name in NAMES:
        assert torch.equal(sliced[name], whole[name]), name
        assert torch.equal(seen[name], whole[name]), name
        assert torch.equal(getattr(experts, name).grad, whole_bf16[name])


def test_a_named_view_must_fit_its_parameter(switch):
    weight = _experts().w1
    view = weight[3:5]
    view._arctic_expert_slice = (weight, 3)
    sink = expert_grad_fp32.Fp32GradSink(view, [0, 0])
    assert sink.param is weight and sink.first_expert == 3
    with pytest.raises(ValueError, match="row counts"):
        expert_grad_fp32.Fp32GradSink(view, [0, 0, 0])
    view._arctic_expert_slice = (weight, 7)
    with pytest.raises(ValueError, match="at expert 7"):
        expert_grad_fp32.Fp32GradSink(view, [0, 0])


@dataclasses.dataclass
class _State:
    permuted_scores: torch.Tensor | None
    permuted_indices: torch.Tensor
    num_recv_tokens: int


class _OneRankDispatch:
    """Dispatch and combine with every expert on this rank: only the cross-rank exchange is replaced."""

    @staticmethod
    def dispatch_tokens_async(hidden, indices, scores, num_experts, group, *, score_before_experts):
        return hidden, indices, scores.float(), num_experts

    @staticmethod
    def finalize_dispatch_tokens(pending):
        hidden, indices, scores, num_experts = pending
        rows, row_scores, row_tokens, counts = permute_tokens(hidden, indices, scores, num_experts)
        return rows, counts, _State(row_scores, row_tokens, len(hidden))

    @staticmethod
    def combine_tokens(rows, state):
        if state.permuted_scores is not None:
            rows = apply_routing_weights(rows, state.permuted_scores)
        return unpermute_tokens(rows, state.permuted_indices, state.num_recv_tokens)

    @staticmethod
    def sync_combine():
        pass


@pytest.fixture
def layer(monkeypatch, switch):
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda values, *args, **kwargs: histc(values.float(), *args, **kwargs))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(expert_parallel, "get_ep_group", lambda experts: None)
    monkeypatch.setattr(moe, "get_ep_comm_module", lambda backend: _OneRankDispatch())
    torch.manual_seed(0)
    args = moe.MoEArgs(
        num_experts=4,
        num_shared_experts=0,
        top_k=2,
        score_before_experts=False,
        load_balance_coeff=None,
        fp32_routed_weighting=True,
    )
    layer = moe.MoE(args, dim=DIM, hidden_dim=HIDDEN).to(torch.bfloat16)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.normal_(std=0.5)
    layer.set_ep_comm_backend("deepep")
    return layer


def _layer_grads(layer, tokens, forward=None):
    layer.zero_grad(set_to_none=True)
    out = (forward or layer)(tokens)
    assert not any(hasattr(p, "_arctic_fp32_grad") for p in layer.parameters())
    out.backward(torch.cos(torch.arange(out.numel()).float()).view_as(out).to(out.dtype))
    return _take(layer.experts), {name: getattr(layer.experts, name).grad for name in NAMES}


@pytest.mark.parametrize("chunk", [None, 8])
@pytest.mark.parametrize("recompute", ["none", "full", "selective", "dispatch_chunks"])
def test_dispatch_chunks_and_recompute(layer, switch, magnitudes, recompute, chunk):
    """Every form gives the gradient of one call without recompute, and a recompute repeats its bits exactly."""
    tokens = torch.randn(1, 32, DIM).bfloat16()
    whole, _ = _layer_grads(layer, tokens)
    scale = {name: magnitudes[id(getattr(layer.experts, name))].clone() for name in NAMES}
    layer.set_deepep_token_chunk_size(chunk)
    plain, plain_bf16 = _layer_grads(layer, tokens)

    layer.checkpoint_dispatch_chunks = recompute == "dispatch_chunks"
    if recompute == "selective":
        checkpoint_method(layer, "_run_local_routed_experts")
    forward = (lambda x: checkpoint(layer, x, use_reentrant=False)) if recompute == "full" else None
    for _ in range(2):  # a second backward starts from zero
        fp32, bf16 = _layer_grads(layer, tokens, forward)
        for name in NAMES:
            assert torch.equal(fp32[name], plain[name]), name
            assert torch.equal(bf16[name], plain_bf16[name]), name
            # At most 32 rows per expert, in at most 4 chunks, on both sides.
            assert ((fp32[name].double() - whole[name].double()).abs() <= 2 * 36 * 2.0**-24 * scale[name]).all()

    switch(False)
    layer.zero_grad(set_to_none=True)
    out = (forward or layer)(tokens)
    out.backward(torch.cos(torch.arange(out.numel()).float()).view_as(out).to(out.dtype))
    for name in NAMES:
        assert torch.equal(getattr(layer.experts, name).grad, plain_bf16[name]), name


@pytest.mark.parametrize("chunk", [None, 8])
def test_hooks_see_the_finished_gradient(layer, chunk):
    """A hook on the parameter, one on its AccumulateGrad node (where ZeRO reduces) and a post-accumulate hook."""
    layer.set_deepep_token_chunk_size(chunk)
    seen = []
    nodes = []
    for name in NAMES:
        param = getattr(layer.experts, name)

        def look(*_, param=param, name=name):
            seen.append((name, param._arctic_fp32_grad.clone()))

        param.register_hook(look)
        param.register_post_accumulate_grad_hook(look)
        nodes.append(param.expand_as(param).grad_fn.next_functions[0][0])
        nodes[-1].register_hook(look)
    final, _ = _layer_grads(layer, torch.randn(1, 32, DIM).bfloat16())
    assert sorted(name for name, _ in seen) == sorted(NAMES * 3)
    for name, gradient in seen:
        assert torch.equal(gradient, final[name]), name


def test_consumer_may_delete_in_the_accumulate_hook(switch):
    experts = _experts()
    batch = _batch([3] * 8)
    _run(experts, *batch)
    expected = _take(experts)
    taken, nodes = [], []
    for name in NAMES:
        param = getattr(experts, name)

        def consume(*_, param=param, name=name):
            taken.append((name, param._arctic_fp32_grad))
            del param._arctic_fp32_grad

        nodes.append(param.expand_as(param).grad_fn.next_functions[0][0])
        nodes[-1].register_hook(consume)
    for _ in range(2):
        _run(experts, *batch)
    assert len(taken) == 6 and all(torch.equal(gradient, expected[name]) for name, gradient in taken)
    assert not any(hasattr(p, "_arctic_fp32_grad") for p in experts.parameters())


def test_a_leftover_gradient_raises(switch):
    experts = _experts()
    batch = _batch([3] * 8)
    _run(experts, *batch)
    kept = experts.w2._arctic_fp32_grad.clone()
    with pytest.raises(RuntimeError, match="left over from an earlier backward"):
        _run(experts, *batch)
    assert torch.equal(experts.w2._arctic_fp32_grad, kept)
    _take(experts)
    _run(experts, *batch)


def test_autocast_around_the_backward_keeps_fp32_products(switch):
    experts = _experts()
    x, counts, scores, grad = _batch([6] * 8)
    _run(experts, x, counts, scores, grad)
    expected = _take(experts)
    out = experts(x, counts, scores)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out.backward(grad)
    for name, gradient in _take(experts).items():
        assert torch.equal(gradient, expected[name]), name


@pytest.mark.parametrize("fold", [True, False])
def test_row_counts_are_read_from_the_device_once(switch, monkeypatch, fold):
    experts = _experts(fold=fold)
    batch = _batch([3] * 8)
    reads = []
    tolist = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda tensor: reads.append(tensor) or tolist(tensor))
    x, counts, scores, grad = batch
    out = experts(x, counts, scores)
    assert len(reads) == 1
    sinks = []
    add = expert_grad_fp32.Fp32GradSink.add
    monkeypatch.setattr(expert_grad_fp32.Fp32GradSink, "add", lambda *args: sinks.append(args[0]) or add(*args))
    out.backward(grad)
    # The backward reads only the copy of the counts that is on the host already.
    host_copies = {sink.saved_counts.data_ptr() for sink in sinks}
    assert len(sinks) == 3 and {tensor.data_ptr() for tensor in reads[1:]} <= host_copies
    assert all(sink.saved_counts.device.type == "cpu" for sink in sinks)


@pytest.mark.parametrize("value, expected", [(None, False), ("", False), ("0", False), ("1", True), (" 1 ", True)])
def test_switch_values(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(expert_grad_fp32.ENV, raising=False)
    else:
        monkeypatch.setenv(expert_grad_fp32.ENV, value)
    assert expert_grad_fp32.enabled() is expected


@pytest.mark.parametrize("value", ["true", "2", "1 1", "off"])
def test_other_switch_values_raise(monkeypatch, value):
    monkeypatch.setenv(expert_grad_fp32.ENV, value)
    with pytest.raises(ValueError, match=expert_grad_fp32.ENV):
        _run(_experts(), *_batch([1] * 8))


@pytest.mark.parametrize(
    "case, message",
    [
        ("sonic", "SonicMoE"),
        ("fp8", "quantized"),
        ("packed4", "quantized"),
        ("lora", "LoRA"),
        ("merged_lora", "LoRA"),
        ("frozen", "frozen"),
        ("for_loop", "for-loop"),
        ("replica_call", "replicas"),
        ("replica_spares", "replicas"),
        ("ultraep_spares", "replicas"),
    ],
)
def test_unsupported_experts_are_refused_by_name(switch, monkeypatch, case, message):
    experts = _experts()
    x, counts, scores, _ = _batch([1] * 8)
    kwargs = {}
    if case == "sonic":
        kwargs["expert_indices"] = torch.zeros(8, 1, dtype=torch.long)
    elif case == "fp8":
        experts.fp8_block_size = 128
    elif case == "packed4":
        experts.packed4 = "mxfp4"
    elif case == "lora":
        experts._ap_lora_ab = {"w1": object()}
    elif case == "merged_lora":  # how PEFT gives a parameter its adapter during a forward
        torch.nn.utils.parametrize.register_parametrization(experts, "w1", torch.nn.Identity())
    elif case == "frozen":
        experts.w3.requires_grad_(False)
    elif case == "for_loop":
        experts.use_grouped_mm = False
    elif case == "replica_call":
        experts._arl_replica_call = object()
    elif case == "replica_spares":
        monkeypatch.setattr(expert_replicas, "_configured_spares", 1)
    elif case == "ultraep_spares":
        monkeypatch.setattr(ultraep_replicas, "_configured", 1)
    with pytest.raises(NotImplementedError, match=message):
        experts(x, counts, scores, **kwargs)


def test_non_gated_experts_are_refused(switch):
    experts = moe.NonGatedGroupedExperts(DIM, HIDDEN, 2, use_grouped_mm=True).to(torch.bfloat16)
    x, counts, _, _ = _batch([1, 1])
    with pytest.raises(NotImplementedError, match="non-gated"):
        experts(x, counts)
    with torch.no_grad():
        experts(x, counts)


def test_calls_that_work_with_the_switch_off_work_with_it_on(switch):
    """Row counts in a floating dtype, and an in-place change of the unweighted output."""
    results = []
    for on in (False, True):
        switch(on)
        experts = _experts(num_experts=2, fold=False)
        x, counts, _, grad = _batch([1, 2])
        out = experts(x, counts.float()).add_(1)
        out.backward(grad)
        results.append([out.detach(), *(getattr(experts, name).grad for name in NAMES)])
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))


def test_peft_lora_on_the_experts_is_refused(switch):
    peft = pytest.importorskip("peft")
    model = torch.nn.Module()
    model.experts = _experts()
    model.forward = lambda *args: model.experts(*args)
    config = peft.LoraConfig(r=2, target_modules=[], target_parameters=["experts.w1", "experts.w2", "experts.w3"])
    model = peft.inject_adapter_in_model(config, model)
    x, counts, scores, _ = _batch([1] * 8)
    with pytest.raises(NotImplementedError, match="LoRA"):
        model.experts(x, counts, scores)


def test_an_unnamed_weight_is_refused(switch):
    experts = _experts()
    x, counts, scores, _ = _batch([1] * 4)
    with pytest.raises(RuntimeError, match="names one"):
        torch.func.functional_call(experts, {name: getattr(experts, name)[:4] for name in NAMES}, (x, counts, scores))


# --- the exchange with virtual hosts ---------------------------------------------------------------------------------


def _by_logical_expert(model, tensors):
    """``tensors``, shaped as this rank's expert weights, as ``[rank, logical expert, ...]`` in FP64."""
    mlp = model.layers[0].mlp
    stand_ins = {name: types.SimpleNamespace(grad=tensors[name], shape=tensors[name].shape) for name in NAMES}
    experts = types.SimpleNamespace(_ep_group=mlp.experts._ep_group, num_experts=mlp.experts.num_experts, **stand_ins)
    block = types.SimpleNamespace(mlp=types.SimpleNamespace(experts=experts, slot_expert=mlp.slot_expert))
    return virtual._weight_grads(types.SimpleNamespace(layers=[block]))


def _virtual_host_worker(rank, chunk_size, fold, checkpoint_chunks):
    from arctic_platform.model.implementations.deepseek_v41.moe import _integer_histc_on_cpu

    virtual._cpu_ucclep()
    scales, sinks = {}, []
    add = expert_grad_fp32.Fp32GradSink.add

    def spy(sink, grad_out, inputs, saved_counts):
        sinks.append(sink.first_expert)
        scale = scales.setdefault(id(sink.param), torch.zeros(sink.param.shape, dtype=torch.float64))
        start = 0
        for expert, count in enumerate(sink.counts, sink.first_expert):
            rows = slice(start, start + count)
            scale[expert] += grad_out[rows].double().abs().t() @ inputs[rows].double().abs()
            start += count
        return add(sink, grad_out, inputs, saved_counts)

    expert_grad_fp32.Fp32GradSink.add = spy
    pairs = [dist.new_group([2 * h, 2 * h + 1]) for h in range(virtual.HOSTS)]
    num_tokens = 20 + 3 * rank

    def run(group, hosts, on):
        os.environ[expert_grad_fp32.ENV] = "1" if on else "0"
        torch.manual_seed(1)
        model = virtual._shard(virtual._Stack(1, virtual.EXPERTS, fp32_routed_weighting=fold), group, hosts)
        block = model.layers[0]
        if not checkpoint_chunks:
            moe.install_combine_replay(model)
        block.mlp.set_deepep_token_chunk_size(chunk_size)
        block.mlp.checkpoint_dispatch_chunks = checkpoint_chunks
        experts, seen = block.mlp.experts, {}
        for name in NAMES:
            param = getattr(experts, name)
            if on:
                param.register_hook(lambda g, name=name, p=param: seen.update({name: p._arctic_fp32_grad.clone()}))
        scales.clear()
        sinks.clear()
        g = torch.Generator().manual_seed(10 + rank)
        x = virtual._wide((1, num_tokens, virtual.DIM), g).requires_grad_()
        with _integer_histc_on_cpu():
            out = block(x) if checkpoint_chunks else checkpoint(block, x, use_reentrant=False, early_stop=False)
            assert not any(hasattr(p, "_arctic_fp32_grad") for p in model.parameters())
            out.backward(virtual._wide(out.shape, g))
        results = [out.detach(), x.grad, *(p.grad for p in model.parameters())]
        if not on:
            assert not sinks and not any(hasattr(p, "_arctic_fp32_grad") for p in model.parameters())
            return results
        fp32 = _take(experts)
        assert all(torch.equal(seen[name], fp32[name]) for name in NAMES)  # finished when the hook ran
        # Every virtual host's block of experts, once per projection and dispatch chunk; nothing from the recompute.
        longest = 20 + 3 * (virtual.WORLD - 1 if hosts == 1 else rank | 1)
        chunks = 1 if chunk_size is None else -(-longest // chunk_size)
        assert sorted(sinks) == [h * virtual.PER_RANK for h in range(hosts) for _ in range(3 * chunks)]
        scale = {name: scales[id(getattr(experts, name))] for name in NAMES}
        bf16 = {name: getattr(experts, name).grad for name in NAMES}
        return results, *(_by_logical_expert(model, tensors) for tensors in (fp32, bf16, scale))

    _, owner, _, owner_scale = run(dist.group.WORLD, 1, True)
    results, copies, copies_bf16, copies_scale = run(pairs[rank // virtual.GPUS], virtual.HOSTS, True)
    off = run(pairs[rank // virtual.GPUS], virtual.HOSTS, False)
    unchanged = all(virtual._same(a, b) for a, b in zip(results, off, strict=True))
    # An expert has at most one row per token. Both sides sum the same products, each in FP32 with one addition per
    # row and at most one more per chunk; the sum over the copies here is in FP64.
    rows = sum(20 + 3 * r for r in range(virtual.WORLD))
    bound = 2 * (2 * rows) * 2.0**-24
    close, bf16_close = [], []
    for want, got, rounded, scale, other in zip(owner, copies, copies_bf16, owner_scale, copies_scale, strict=True):
        assert want.any()
        # The same products: any row lost, doubled or given to another expert shows here.
        torch.testing.assert_close(other.sum(0), scale.sum(0), rtol=1e-12, atol=0)
        limit = bound * scale.sum(0)
        close.append(bool(((got.sum(0) - want.sum(0)).abs() <= limit).all()))
        bf16_close.append(bool(((rounded.sum(0) - want.sum(0)).abs() <= limit).all()))
    return unchanged, close, bf16_close


@pytest.mark.parametrize(
    "chunk_size,fold,checkpoint_chunks",
    [(None, False, False), (None, True, False), (16, True, False), (16, True, True)],
)
def test_four_exchanges_on_virtual_hosts_give_the_spanning_groups_gradient(
    tmp_path, chunk_size, fold, checkpoint_chunks
):
    """Eight ranks as one expert group, and as four groups of two whose ranks run four exchanges on slices of their
    weights. The FP32 gradients summed over the copies equal the single owner's to FP32 accuracy; the BF16 ones do
    not. The layer's output and every BF16 gradient are bit-equal with the switch on and off."""
    for unchanged, close, bf16_close in virtual._spawn(
        _virtual_host_worker, tmp_path, chunk_size, fold, checkpoint_chunks
    ):
        assert unchanged
        assert close == [True, True, True]
        assert bf16_close == [False, False, False]
