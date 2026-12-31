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
"""The stage schedule against the same packs without stages: order, transfers, loss, outputs and gradients. CPU, gloo."""

from __future__ import annotations

import json
import logging
import os
import time
import weakref
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from arctic_platform.common import stage_schedule
from arctic_platform.common.stage_schedule import StageCall
from arctic_platform.common.stage_schedule import run_stage_schedule
from arctic_platform.common.stage_schedule import stage_steps
from arctic_platform.testing_utils import get_unique_port_number
from arctic_platform.testing_utils import is_deepspeed_available
from arctic_platform.testing_utils import reserve_free_port
from arctic_platform.testing_utils import torch_assert_equal

_WORLD, _LAYERS, _STREAMS, _HIDDEN, _VOCAB = 4, 8, 4, 16, 32
_LENGTHS = (5, 9, 2, 7, 12, 1, 6)
_PADDING = 4  # the pack whose loss is scaled by zero
_WEIGHT = 1e-12  # gradients far below fp16's range, so a narrower format on the way back changes bits
_LOSS_SCALE = 3.0  # not a power of two, so a scale applied twice or dropped changes bits
_CASES = {"4 stages": (4, 1), "2 stages, 2 pipelines": (2, 1), "2 stages, 2 ranks each": (2, 2), "1 stage": (1, 1)}


@dataclass(frozen=True)
class _Layout:
    """The fields of the pipeline's layout that the schedule reads."""

    num_stages: int
    stage: int
    num_pipelines: int
    pipeline: int
    sp_size: int
    prev_rank: int | None
    next_rank: int | None


def _layout(rank: int, num_stages: int, sp_size: int) -> _Layout:
    pipeline, stage = divmod(rank // sp_size, num_stages)
    return _Layout(
        num_stages=num_stages,
        stage=stage,
        num_pipelines=_WORLD // sp_size // num_stages,
        pipeline=pipeline,
        sp_size=sp_size,
        prev_rank=rank - sp_size if stage > 0 else None,
        next_rank=rank + sp_size if stage < num_stages - 1 else None,
    )


# --- the order of steps ---


def _messages(stage: int, step: tuple) -> tuple[list, list]:
    """The ``(source stage, target stage, pack)`` messages a step sends and receives. Steps that compute have none."""
    if step[0] not in ("previous", "next"):
        return [], []
    side, send, receive = step
    other = stage + (1 if side == "next" else -1)
    sends = [] if send is None else [(stage, other, send)]
    receives = [] if receive is None else [(other, stage, receive)]
    return sends, receives


def _finishes(sequences) -> bool:
    """Run every stage's steps with rendezvous transfers. False when no stage can move.

    A stage posts all transfers of its current step and stays there until each has met its other half: nothing is
    buffered. A send meets the receive that the other stage has posted at the same time, and both must name the same
    pack.
    """
    position = [0] * len(sequences)
    posted: dict[int, tuple[list, list]] = {}
    while any(position[stage] < len(steps) for stage, steps in enumerate(sequences)):
        moved = False
        for stage, steps in enumerate(sequences):
            if stage not in posted and position[stage] < len(steps):
                sends, receives = _messages(stage, steps[position[stage]])
                posted[stage] = list(sends), list(receives)
                moved = True
        for stage, (sends, _) in posted.items():
            for source, target, pack in list(sends):
                for message in list(posted.get(target, ([], []))[1]):
                    if message[0] == source:
                        assert message[2] == pack, "a stage receives another pack than it expects"
                        sends.remove(message)
                        posted[target][1].remove(message)
                        moved = True
        for stage in [stage for stage, halves in posted.items() if halves == ([], [])]:
            del posted[stage]
            position[stage] += 1
        if not moved:
            return False
    return True


@pytest.mark.parametrize("num_stages", range(1, 5))
@pytest.mark.parametrize("num_calls", range(0, 13))
def test_steps_finish_within_the_limit(num_stages, num_calls):
    sequences = [stage_steps(num_stages, stage, num_calls) for stage in range(num_stages)]
    assert _finishes(sequences)
    for stage, steps in enumerate(sequences):
        for kind in ("forward", "backward"):
            assert [step[1] for step in steps if step[0] == kind] == list(range(num_calls))
        in_flight = most = 0
        for step in steps:
            in_flight += {"forward": 1, "backward": -1}.get(step[0], 0)
            assert in_flight >= 0
            most = max(most, in_flight)
        assert most == min(num_stages - stage, num_calls)


@pytest.mark.parametrize("num_stages", range(2, 5))
@pytest.mark.parametrize("num_calls", range(0, 13))
def test_neighbours_run_the_same_exchanges(num_stages, num_calls):
    """One group carries both directions of a pair, so both ranks must issue the same exchanges in the same order."""
    for stage in range(num_stages - 1):
        upper = [step[1:] for step in stage_steps(num_stages, stage, num_calls) if step[0] == "next"]
        lower = [step[1:] for step in stage_steps(num_stages, stage + 1, num_calls) if step[0] == "previous"]
        assert upper == [(receive, send) for send, receive in lower]


def test_simulator_finds_deadlocks():
    # The same order with the two halves of every exchange one after the other, sends first.
    def halves(step):
        if step[0] in ("previous", "next") and None not in step:
            return [(step[0], step[1], None), (step[0], None, step[2])]
        return [step]

    sequences = [[half for step in stage_steps(4, stage, 5) for half in halves(step)] for stage in range(4)]
    assert not _finishes(sequences)


def test_return_gradient_ignores_the_scale_and_frees_the_output():
    source = torch.ones(3, dtype=torch.bfloat16, requires_grad=True)
    output = source * 1
    received: list = []
    start = stage_schedule._ReturnGradient.apply(output, received)
    alive = weakref.ref(output)
    del output
    assert alive() is None
    gradient = torch.tensor([1.0, 2.0**-130, -3.0], dtype=torch.bfloat16)
    received.append(gradient)
    (start * 7.0).backward()
    torch_assert_equal(source.grad, gradient)
    assert start.dtype == torch.float32 and not received


# --- four processes ---


class _Layer(torch.nn.Module):
    def __init__(self, number):
        super().__init__()
        generator = torch.Generator().manual_seed(100 + number)
        self.weight = torch.nn.Parameter(torch.randn(_HIDDEN, _HIDDEN, generator=generator).bfloat16() / 4)
        self.mix = torch.nn.Parameter(torch.randn(_STREAMS, _STREAMS, generator=generator).bfloat16() / 4)

    def forward(self, streams):
        update = torch.tanh(streams.float() @ self.weight.float()).to(streams.dtype)
        return streams + (self.mix.float() @ update.float()).to(streams.dtype)


class _Model(torch.nn.Module):
    """``layers`` of an 8-layer model under their global names, every layer checkpointed. ``failing_length`` is the
    pack length at which the forward raises."""

    failing_length = None

    def __init__(self, layers=range(_LAYERS)):
        super().__init__()
        generator = torch.Generator().manual_seed(7)
        embedding = torch.randn(_VOCAB, _STREAMS * _HIDDEN, generator=generator).bfloat16()
        head = torch.randn(_HIDDEN, _VOCAB, generator=generator).bfloat16() / 4
        self.layers = torch.nn.ModuleDict({str(number): _Layer(number) for number in layers})
        self.embedding = torch.nn.Parameter(embedding) if 0 in layers else None
        self.head = torch.nn.Parameter(head) if _LAYERS - 1 in layers else None

    def forward(self, input_ids, stage_input=None):
        if input_ids.shape[1] == self.failing_length:
            raise ValueError("injected failure")
        streams = stage_input
        if self.embedding is not None:
            assert stage_input is None
            streams = self.embedding[input_ids].unflatten(-1, (_STREAMS, _HIDDEN))
        for layer in self.layers.values():
            streams = checkpoint(layer, streams, use_reentrant=False)
        if self.head is None:
            return {"stage_output": streams}
        return {"logits": streams.float().mean(-2) @ self.head.float()}


class _Engine:
    """What the schedule uses of a DeepSpeed engine, with a loss scale as an fp16 engine applies it."""

    device = torch.device("cpu")
    optimizer = None

    def __init__(self, model):
        self.module = model
        self.boundary = None
        self.boundaries = []
        self.in_flight = self.most_in_flight = 0
        self.events = []

    def __call__(self, **kwargs):
        self.events.append(("forward", kwargs["input_ids"].shape[1]))
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        return self.module(**kwargs)

    def set_gradient_accumulation_boundary(self, boundary):
        self.boundary = boundary

    def backward(self, loss, scale_wrt_gas=True):
        assert scale_wrt_gas is False
        self.events.append(("backward",))
        (loss * _LOSS_SCALE).backward()
        self.boundaries.append(self.boundary)
        self.in_flight -= 1


def _calls(row_rank: int, outputs: list) -> list[StageCall]:
    """Packs of ``_LENGTHS`` tokens. ``outputs`` receives the loss and logits of each."""
    calls = []
    for index, length in enumerate(_LENGTHS):
        ids = torch.randint(_VOCAB, (1, length + 1), generator=torch.Generator().manual_seed(31 * row_rank + index))

        def loss(result, ids=ids, index=index):
            nll = torch.nn.functional.cross_entropy(result["logits"][0], ids[0, 1:], reduction="sum")
            outputs.append((nll.detach().clone(), result["logits"].detach().clone()))
            return nll * (0.0 if index == _PADDING else _WEIGHT)

        calls.append(
            StageCall(
                index=index,
                boundary=index == len(_LENGTHS) - 1,
                padding=index == _PADDING,
                forward_kwargs=lambda ids=ids: {"input_ids": ids[:, :-1]},
                loss=loss,
            )
        )
    return calls


def _without_stages(engine, calls):
    for call in calls:
        loss = call.loss(engine(**call.forward_kwargs()))
        engine.set_gradient_accumulation_boundary(call.boundary)
        engine.backward(loss, scale_wrt_gas=False)


def _stage_layers(layout) -> range:
    size = _LAYERS // layout.num_stages
    return range(layout.stage * size, (layout.stage + 1) * size)


def _recorded(engine, forward_kwargs):
    def recorded():
        kwargs = forward_kwargs()
        engine.events.append(("kwargs", kwargs["input_ids"].shape[1]))
        return kwargs

    return recorded


def _gradients(model) -> dict:
    return {name: parameter.grad.clone() for name, parameter in model.named_parameters()}


def _plain_case(rank, num_stages, sp_size) -> dict:
    layout = _layout(rank, num_stages, sp_size)
    row_rank = layout.pipeline * sp_size + rank % sp_size
    result = {"layout": layout}
    for name, layers in (("whole", range(_LAYERS)), ("staged", _stage_layers(layout))):
        outputs: list = []
        engine = _Engine(_Model(layers))
        calls = _calls(row_rank, outputs)
        if name == "whole":
            _without_stages(engine, calls)
        else:
            for call in calls:
                call.forward_kwargs = _recorded(engine, call.forward_kwargs)
                call.completed = lambda engine=engine, index=call.index: engine.events.append(("completed", index))
            run_stage_schedule(engine, calls, layout)
        result[name] = dict(
            events=engine.events,
            outputs=outputs,
            gradients=_gradients(engine.module),
            boundaries=engine.boundaries,
            most_in_flight=engine.most_in_flight,
        )
    return result


def _deepspeed_case(rank) -> dict:
    """Two pipelines of two stages under a real ZeRO-2 engine with gradient accumulation; the data-parallel group is
    the stage. The model without stages reduces over the same pairs of ranks."""
    import deepspeed
    from deepspeed.utils import safe_get_full_grad

    layout = _layout(rank, 2, 1)
    pairs = [dist.new_group([stage, stage + 2]) for stage in range(2)]
    solo = [dist.new_group([r]) for r in range(_WORLD)]
    mpu = SimpleNamespace(
        get_data_parallel_group=lambda: pairs[layout.stage],
        get_data_parallel_rank=lambda: layout.pipeline,
        get_data_parallel_world_size=lambda: 2,
        get_model_parallel_group=lambda: solo[rank],
        get_model_parallel_rank=lambda: 0,
        get_model_parallel_world_size=lambda: 1,
    )
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": len(_LENGTHS),
        "bf16": {"enabled": True},
        # The norm over all stages is not part of the schedule; a clip by one stage's norm would change the step.
        "gradient_clipping": 0.0,
        "zero_optimization": {"stage": 2, "overlap_comm": False},
        "zero_allow_untested_optimizer": True,
    }
    result = {"layout": layout}
    for name, layers in (("whole", range(_LAYERS)), ("staged", _stage_layers(layout))):
        outputs: list = []
        model = _Model(layers)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        engine, *_ = deepspeed.initialize(model=model, optimizer=optimizer, config=config, mpu=mpu)
        calls = _calls(layout.pipeline, outputs)
        seen, native = [], engine.backward

        def backward(loss, engine=engine, seen=seen, native=native, **kwargs):
            seen.append(engine.optimizer._backward_seen_this_step)
            native(loss, **kwargs)

        engine.backward = backward
        if name == "whole":
            _without_stages(engine, calls)
        else:
            run_stage_schedule(engine, calls, layout)
        gradients = {n: safe_get_full_grad(p).clone() for n, p in engine.module.named_parameters()}
        engine.step()
        weights = {n: p.detach().clone() for n, p in engine.module.named_parameters()}
        result[name] = dict(outputs=outputs, gradients=gradients, weights=weights, seen=seen)
    return result


def _phase_case(rank) -> list[dict]:
    layout, lines = _layout(rank, 4, 1), []

    class Lines(logging.Handler):
        def emit(self, record):
            lines.append(json.loads(record.args[0]))

    logger, handler = logging.getLogger("arctic_platform.debug.phase_timer"), Lines()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    with mock.patch.dict(os.environ, ARCTIC_PHASE_PROFILE="1"):
        run_stage_schedule(_Engine(_Model(_stage_layers(layout))), _calls(0, []), layout)
    logger.removeHandler(handler)
    return lines


def _refusal(engine, calls, layout) -> tuple[str, float]:
    start = time.monotonic()
    try:
        run_stage_schedule(engine, calls, layout)
    except RuntimeError as error:
        return str(error), time.monotonic() - start
    return "", time.monotonic() - start


def _failure_case(rank) -> dict:
    """Stage 2 fails in the forward of call 3. No process exits, so only the report can release the others."""
    layout = _layout(rank, 4, 1)
    model = _Model(_stage_layers(layout))
    model.failing_length = _LENGTHS[3] if layout.stage == 2 else None
    first = _refusal(_Engine(model), _calls(0, []), layout)
    model.failing_length = None
    return {"first": first, "again": _refusal(_Engine(model), _calls(0, []), layout)}


def _mismatch_case(rank) -> dict:
    layout = _layout(rank, 2, 1)
    calls = _calls(0, [])
    return {"first": _refusal(_Engine(_Model(_stage_layers(layout))), calls[: 5 - layout.stage], layout)}


def _reset() -> None:
    """Forget the groups and the failure, as a new process would."""
    dist.barrier()
    stage_schedule._groups.clear()
    stage_schedule._failure = None


def _rank_main(rank, port, root):
    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(_WORLD), MASTER_ADDR="127.0.0.1")
    os.environ.update(MASTER_PORT=str(port))
    if is_deepspeed_available():
        import deepspeed.comm

        deepspeed.comm.init_distributed(dist_backend="gloo", auto_mpi_discovery=False, timeout=timedelta(seconds=120))
    else:
        dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    results = {}
    for name, (num_stages, sp_size) in _CASES.items():
        results[name] = _plain_case(rank, num_stages, sp_size)
        _reset()
    if is_deepspeed_available():
        results["deepspeed"] = _deepspeed_case(rank)
        _reset()
    results["phases"] = _phase_case(rank)
    _reset()
    results["mismatch"] = _mismatch_case(rank)
    _reset()
    results["failure"] = _failure_case(rank)
    torch.save(results, f"{root}/rank{rank}.pt")
    dist.barrier()
    os._exit(0)  # transfers left by the failure cases hold gloo's threads


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage_schedule")
    port = reserve_free_port(get_unique_port_number() + 1, span=7)
    with mock.patch.dict(os.environ, DS_ACCELERATOR="cpu", CUDA_VISIBLE_DEVICES=""):
        context = torch.multiprocessing.spawn(_rank_main, args=(port, str(root)), nprocs=_WORLD, join=False)
        deadline = time.monotonic() + 240
        try:
            while not context.join(timeout=5):
                assert time.monotonic() < deadline, "the ranks did not finish"
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.kill()
    return [torch.load(root / f"rank{rank}.pt", weights_only=False) for rank in range(_WORLD)]


def _assert_same_bits(result) -> None:
    layout, whole, staged = result["layout"], result["whole"], result["staged"]
    last = layout.stage == layout.num_stages - 1
    assert len(staged["outputs"]) == (len(_LENGTHS) if last else 0)
    for (loss, logits), (want_loss, want_logits) in zip(staged["outputs"], whole["outputs"]):
        torch_assert_equal(loss, want_loss)
        torch_assert_equal(logits, want_logits)
    # The parameters of this stage's layers, plus the embedding or the head.
    ends = (layout.stage == 0) + last
    assert len(staged["gradients"]) == 2 * len(_stage_layers(layout)) + ends
    for kind in ("gradients", "weights"):
        for name, tensor in staged.get(kind, {}).items():
            assert tensor.dtype == whole[kind][name].dtype
            torch_assert_equal(tensor, whole[kind][name], msg=f"{kind} {name}")
    assert any(gradient.any() for gradient in staged["gradients"].values())


@pytest.mark.parametrize("case", _CASES)
def test_stages_give_the_same_bits(ranks, case):
    for result in ranks:
        _assert_same_bits(result[case])


@pytest.mark.parametrize("case", _CASES)
def test_boundary_flag_and_packs_in_flight(ranks, case):
    for result in ranks:
        layout, staged = result[case]["layout"], result[case]["staged"]
        assert staged["boundaries"] == [False] * (len(_LENGTHS) - 1) + [True]
        assert staged["most_in_flight"] == layout.num_stages - layout.stage


@pytest.mark.skipif(not is_deepspeed_available(), reason="test requires deepspeed")
def test_stages_give_the_same_bits_under_zero2(ranks):
    for result in ranks:
        _assert_same_bits(result["deepspeed"])
        # DeepSpeed sees every backward as the first after a forward, as it does without stages.
        for name in ("whole", "staged"):
            assert result["deepspeed"][name]["seen"] == [False] * len(_LENGTHS)


@pytest.mark.parametrize("case", _CASES)
def test_a_forward_follows_its_own_kwargs(ranks, case):
    for result in ranks:
        events = result[case]["staged"]["events"]
        assert [event[1] for event in events if event[0] == "kwargs"] == list(_LENGTHS)
        for event, after in zip(events, events[1:]):
            if event[0] == "kwargs":
                assert after == ("forward", event[1])
        assert [event[1] for event in events if event[0] == "completed"] == list(range(len(_LENGTHS)))
        assert all((event[0] == "backward") == (after[0] == "completed") for event, after in zip(events, events[1:]))


def test_phase_lines(ranks):
    """Rank 0 logs a line per forward with the backward after it, then a line per backward that is left."""
    layout = ranks[0]["4 stages"]["layout"]
    lines = ranks[0]["phases"]
    assert layout.stage == 0 and len(lines) == len(_LENGTHS) + 3
    for number, line in enumerate(lines):
        assert ("fwd_s" in line) == (number < len(_LENGTHS))
        assert ("bwd_s" in line) == (number >= 3)
        assert ("transfer_s" in line) == (number < len(lines) - 1)  # stage 0 sends no gradient on


def _refused(match, module=None):
    layout = _layout(0, 1, 1)
    model = _Model() if module is None else module
    with pytest.raises(NotImplementedError, match=match):
        run_stage_schedule(_Engine(model), [], layout)


def test_unsupported_features_are_refused(monkeypatch):
    from arctic_platform.debug import training
    from arctic_platform.model.implementations.gpu.activation_offload import install_activation_offload
    from arctic_platform.model.implementations.moe.distributed import combine_replay

    run_stage_schedule(_Engine(_Model()), [], _layout(0, 1, 1))
    with torch.no_grad():
        _refused("forward-only")
    _refused("forward-only", _Model().eval())
    offloaded = _Model()
    install_activation_offload(offloaded)
    _refused("activation offload", offloaded)
    replaying = _Model()
    replaying.combine_replay = combine_replay.CombineReplay()
    run_stage_schedule(_Engine(replaying), [], _layout(0, 1, 1))
    with mock.patch.object(combine_replay, "_checkpoint_frame", lambda: None):
        with pytest.raises(RuntimeError, match="does not expose checkpoint frames"):
            run_stage_schedule(_Engine(replaying), [], _layout(0, 1, 1))
    with mock.patch.object(training, "_active", object()):
        _refused("router-replay trace")
    monkeypatch.setenv("ARCTIC_PHASE_PROFILE", "1")
    monkeypatch.setenv("ARCTIC_PHASE_PROFILE_DETAIL", "1")
    _refused("ARCTIC_PHASE_PROFILE_DETAIL")


def test_a_failure_reaches_every_rank(ranks):
    for rank, result in enumerate(ranks):
        message, seconds = result["failure"]["first"]
        assert "failed in forward of call 3, stage 2, rank 2: ValueError: injected failure" in message
        assert (f"stage {rank}, rank {rank}, because another rank failed" in message) == (rank != 2)
        assert seconds < 30
        assert "an earlier stage schedule failed" in result["failure"]["again"][0]


def test_stages_with_different_numbers_of_calls_are_refused(ranks):
    for result in ranks:
        assert "the previous stage runs 5 calls, this stage 4" in result["mismatch"]["first"][0]
