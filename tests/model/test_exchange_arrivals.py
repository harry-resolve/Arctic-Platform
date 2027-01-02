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
"""The exchange-arrival lines (``ARCTIC_EXCHANGE_ARRIVALS``)."""

import datetime
import json
import logging
import threading
import time
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

from arctic_platform.debug import exchange_arrivals as ea
from arctic_platform.debug import phase_timer
from tests.model import test_phase_timer as timers
from tests.model.test_glm53_fp32_math import _import_ep_backend
from tests.model.test_phase_timer import _call
from tests.model.test_phase_timer import _cpu_kernels  # noqa: F401  autouse: CPU stand-ins, timers restarted
from tests.model.test_phase_timer import _Engine

WORLD = 4
LATE = 2


def fake_cuda(monkeypatch) -> None:
    """The timers' stand-in with the calls that only this module makes."""
    syncs = timers.fake_cuda(monkeypatch)
    monkeypatch.setattr(torch.cuda.Event, "synchronize", lambda self: syncs.append(1), raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: types.SimpleNamespace(stream_id=7))


@pytest.fixture(autouse=True)
def _not_recording(monkeypatch, caplog):
    monkeypatch.delenv(ea.ARRIVALS_ENV, raising=False)
    ea.install(frozenset(), 0)
    caplog.set_level(logging.INFO)


def _record(monkeypatch, text: str, rank: int = 0, optimizer=None) -> None:
    monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    ea.install(ea.calls_from_env(), rank, optimizer)


def _messages(caplog, prefix: str) -> list[dict]:
    found = [r.getMessage() for r in caplog.records]
    return [json.loads(m.removeprefix(prefix)) for m in found if m.startswith(prefix + "{")]


def _rows(lines: list[dict]) -> list[tuple]:
    """(op, group, start, held, lead) of one call's lines, times in microseconds."""
    head, at, rows = lines[0], lines[0]["t0_us"], []
    for item in filter(None, ";".join(line["ev"] for line in lines).split(";")):
        op, gap, held, lead = map(int, item.split(","))
        at += gap
        rows.append((*head["ops"][op], at, held, lead))
    return rows


@pytest.mark.parametrize("text, calls", [("3,8-10", {3, 8, 9, 10}), ("  5 ", {5}), ("0-7", set(range(8)))])
def test_the_switch_names_calls(monkeypatch, text, calls):
    monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    assert ea.calls_from_env() == calls


@pytest.mark.parametrize("text", [None, "", "  "])
def test_without_the_switch_nothing_is_counted_recorded_or_logged(monkeypatch, caplog, text):
    if text is not None:
        monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    optimizer = _Reducer()
    ea.install(ea.calls_from_env(), 0, optimizer)
    phase_timer.begin_call()
    assert ea._STATE == ea._State() and ea._RECORDER is None and ea.at("x") is ea._NOTHING
    assert "allreduce_bucket" not in vars(optimizer) and caplog.records == []


@pytest.mark.parametrize(
    "text", ["a", "3-1", "0-8", "0-999999999", "99999999999", "0-4,6-9", "1 2", "calls=1", "1;2", "-1", "1,", ","]
)
def test_a_malformed_or_unbounded_switch_is_refused(monkeypatch, text):
    monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    with pytest.raises(ValueError, match=ea.ARRIVALS_ENV):
        ea.calls_from_env()


class _Reducer:
    """DeepSpeed's names on the way of a gradient reduce."""

    def __init__(self, group=None):
        self.dp_process_group = group

    def allreduce_bucket(self, bucket, communication_data_type, rank=None, log=None, divide=True, process_group=None):
        dist.all_reduce(bucket, group=self.dp_process_group)
        return bucket


def test_a_call_that_is_not_selected_is_left_alone(monkeypatch, caplog):
    _record(monkeypatch, "5")
    engine = _Engine()
    _call(engine)
    assert not phase_timer._ON and phase_timer._TIMER.host == {} and vars(engine.optimizer) == dict(reduces=1)
    assert ea._RECORDER is None and ea._STATE.call == 0
    (arrival,) = [r.getMessage() for r in caplog.records if r.name == ea.__name__]
    assert arrival.startswith("exchange arrivals: on, rank=0 host=") and "calls=[5]" in arrival


@pytest.fixture
def one_rank(single_rank_group):
    """A group of this process that takes CPU tensors: with a GPU, the default one is on NCCL and doesn't."""
    group = dist.new_group([0], backend="gloo")
    yield group
    dist.destroy_process_group(group)


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize("profile", [None, "all"])
def test_a_selected_call_logs_its_exchanges_and_changes_no_value(monkeypatch, caplog, one_rank, cuda, profile):
    """``run_pipeline`` and the backward on GLM-5.3, with a reduce in the backward as ZeRO's."""

    def reducing():
        engine = _Engine()
        engine.optimizer.dp_process_group = one_rank
        engine.optimizer.allreduce_bucket = _Reducer(one_rank).allreduce_bucket
        engine.optimizer.reduce_ipg_grads = lambda: engine.optimizer.allreduce_bucket(torch.ones(3), torch.float32)
        return engine

    plain = _call(reducing())
    if profile is not None:
        monkeypatch.setenv(phase_timer.PROFILE_ENV, profile)
    engine = reducing()
    _record(monkeypatch, "1", optimizer=engine.optimizer)
    if cuda:
        fake_cuda(monkeypatch)
    results = [_call(engine) for _ in range(3)]

    for result in results:
        assert plain.keys() == result.keys() and all(torch.equal(plain[name], result[name]) for name in plain)
    (line,) = _messages(caplog, ea.PREFIX)
    assert [line[key] for key in ("call", "rank", "part", "parts", "lost")] == [1, 0, 0, 1, 0]
    assert [row[:2] for row in _rows([line])] == [("zero_reduce", 0)] and line["groups"] == [[0]]
    assert abs(line["t0_us"] / 1e6 - time.time()) < 60 and line["anchor_us"] >= 0
    # The timers run only where PROFILE_ENV selects them.
    assert [line["call"] for line in _messages(caplog, "phase profile: ")] == ([] if profile is None else [0, 1, 2])


def test_a_failed_call_ends_the_recording_without_touching_the_device(monkeypatch, caplog):
    _record(monkeypatch, "0-1")
    engine = _Engine()
    engine.fail = RuntimeError("out of memory")
    monkeypatch.setattr(ea.Arrivals, "log", lambda *_: pytest.fail("waits for the device"))
    with pytest.raises(RuntimeError) as raised:
        _call(engine)
    assert raised.value is engine.fail and ea._RECORDER is None and not ea._STATE.calls
    _call(_Engine())
    assert _messages(caplog, ea.PREFIX) == []
    assert f"{ea.PREFIX}ended: a model call raised" in [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize("profile", [None, "1"])
def test_every_rank_numbers_the_calls_alike(monkeypatch, caplog, profile):
    """Merged forwards are one call on a rank that times it and on one that does not, forward-only calls count."""
    if profile is not None:
        monkeypatch.setenv(phase_timer.PROFILE_ENV, profile)
    _record(monkeypatch, "1-2")
    seen = []
    for merged in (0, 3, 0, 2):
        if merged:
            phase_timer.merge_calls(True)
        for _ in range(max(merged, 1)):
            phase_timer.begin_call()
            seen.append(ea._STATE.call)
        phase_timer.merge_calls(False)
        phase_timer.end_call()
    assert seen == [0, 1, 1, 1, 2, 3, 3]
    assert [line["call"] for line in _messages(caplog, ea.PREFIX)] == [1, 2]


def test_a_call_given_up_before_its_backward_logs_nothing(monkeypatch, caplog):
    _record(monkeypatch, "0-1")
    phase_timer.begin_call()
    phase_timer.merge_calls(True)  # the next begins, merged
    phase_timer.begin_call()
    phase_timer.merge_calls(False)
    phase_timer.end_call()
    assert [line["call"] for line in _messages(caplog, ea.PREFIX)] == [1]
    _record(monkeypatch, "0-1")
    phase_timer.begin_call()
    phase_timer.begin_call()
    phase_timer.end_call()
    assert [line["call"] for line in _messages(caplog, ea.PREFIX)] == [1, 1]


def test_an_expert_handle_dropped_while_an_exchange_starts_does_not_block(monkeypatch):
    ep = _import_ep_backend("ucclep")
    waited = []
    monkeypatch.setitem(
        ep._pending_dispatch_events, 7, types.SimpleNamespace(current_stream_wait=lambda: waited.append(1))
    )
    monkeypatch.setitem(ep._handle_cache, 7, object())
    _record(monkeypatch, "0")
    phase_timer.begin_call()
    with ea._RECORDER.lock:  # as a garbage collection inside Arrivals.start would find it
        thread = threading.Thread(target=ep._release_dispatch_handle, args=(7,), daemon=True)
        thread.start()
        thread.join(5)
        assert waited == [1] and not thread.is_alive()


def test_the_real_exchanges_are_marked_and_unchanged(monkeypatch, caplog):
    """The sequence-parallel and expert stand-ins' own checks of values and gradients, with a record running."""
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: {"sp": [0, 1], "ep": [0, 2]}[group])
    _record(monkeypatch, "0-1")
    seen = []
    for exchanges in (
        lambda: timers.test_profiled_sequence_parallel_exchanges_return_the_same_values_and_gradients(
            monkeypatch, caplog
        ),
        lambda: timers.test_profiled_expert_exchanges_return_the_same_values_and_gradients(
            monkeypatch, caplog, "ucclep"
        ),
    ):
        caplog.clear()
        monkeypatch.delenv(phase_timer.PROFILE_ENV, raising=False)
        exchanges()
        (line,) = _messages(caplog, ea.PREFIX)
        seen.append([(name, line["groups"][group]) for name, group, *_ in _rows([line])])
    sp, moe = seen
    assert sp == [(name, [0, 1]) for name in ("sp_a2a", "sp_gather", "bwd/sp_gather_grad", "bwd/sp_a2a_grad")]
    names = ("moe_combine", "moe_combine_wait", "bwd/moe_combine_grad", "bwd/moe_grad_wait", "moe_dispatch_grad")
    assert moe == [(name, [0, 2]) for name in (*names, "moe_grad_wait")]


def test_a_reduce_passes_through_unchanged(monkeypatch, single_rank_group):
    seen = []

    class Reducer(_Reducer):
        def allreduce_bucket(self, *args, **kwargs):
            seen.append((args, kwargs))
            return args[0]

    optimizer, bucket = Reducer(), torch.ones(2, dtype=torch.float32)
    _record(monkeypatch, "0", optimizer=optimizer)
    phase_timer.begin_call()
    assert optimizer.allreduce_bucket(bucket, torch.float32, rank=3, divide=False) is bucket
    ((args, kwargs),) = seen
    assert args[0] is bucket and args[1] is torch.float32
    assert kwargs == dict(rank=3, log=None, divide=False, process_group=None)
    assert ea._RECORDER.failed is None and [op for op, _ in ea._RECORDER.ops] == ["zero_reduce_to_owner"]


@pytest.mark.parametrize("fails", ["gethostname", "info"])
def test_an_error_while_switching_on_leaves_it_off(monkeypatch, fails):
    def broken(*_):
        raise OSError(fails)

    monkeypatch.setattr(ea.socket if fails == "gethostname" else ea.logger, fails, broken)
    optimizer = _Reducer()
    _record(monkeypatch, "0", optimizer=optimizer)
    assert ea._STATE == ea._State() and "allreduce_bucket" not in vars(optimizer)


def test_an_error_of_the_device_reaches_the_training(monkeypatch):
    def lost():
        raise RuntimeError("device lost")

    _record(monkeypatch, "0")
    phase_timer.begin_call()
    fake_cuda(monkeypatch)
    monkeypatch.setattr(torch.cuda, "synchronize", lost)
    with pytest.raises(RuntimeError, match="device lost"):
        phase_timer.end_call()


class _Double(torch.autograd.Function):
    """An exchange in the forward and one in the backward."""

    @staticmethod
    def forward(ctx, x):
        with ea.at("a2a"):
            dist.all_reduce(x.clone())
        return x * 2

    @staticmethod
    def backward(ctx, grad):
        with ea.at("a2a_grad"):
            dist.all_reduce(grad.clone())
        return grad * 2


def _worker(rank: int, path: str) -> None:
    """Exchanges in two groups, a transfer between two ranks and a recomputed layer; rank LATE is late to the second."""
    timeout = datetime.timedelta(seconds=60)
    dist.init_process_group("gloo", init_method=f"file://{path}/store", rank=rank, world_size=WORLD, timeout=timeout)
    mine = [dist.new_group([0, 1]), dist.new_group([2, 3])][rank // 2]
    lines: list[str] = []
    ea.logger.setLevel(logging.INFO)
    ea.logger.addHandler(types.SimpleNamespace(level=0, handle=lambda record: lines.append(record.getMessage())))
    ea.install(frozenset({1}), rank)
    results = []
    for _ in range(2):
        phase_timer.begin_call()
        value = torch.full((2,), float(rank))
        with ea.at("half", mine):
            dist.all_reduce(value, group=mine)
        if rank == LATE:
            time.sleep(0.4)
        with ea.at("all"):
            dist.all_reduce(value, op=dist.ReduceOp.MAX)
        first = rank // 2 * 2
        with ea.at("chain", to=first + 1) if rank == first else ea.at("chain", source=first):
            dist.send(value, rank + 1) if rank == first else dist.recv(value, first)
        x = value.clone().requires_grad_()
        checkpoint(_Double.apply, x, use_reentrant=True).sum().backward()
        phase_timer.end_call()
        results.append([value, x.grad])
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))
    lines = [json.loads(line.removeprefix(ea.PREFIX)) for line in lines if line.startswith(ea.PREFIX + "{")]
    torch.save(lines, f"{path}/{rank}.pt")
    dist.destroy_process_group()


def test_the_rank_the_others_wait_for_shows_in_the_lines(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path),), nprocs=WORLD, join=True)
    lines = [torch.load(tmp_path / f"{rank}.pt") for rank in range(WORLD)]
    everyone = {"from": 0, "to": WORLD - 1, "step": 1}
    for rank, some in enumerate(lines):
        assert [(line["call"], line["rank"], line["lost"]) for line in some] == [(1, rank, 0)]
        half = [rank // 2 * 2, rank // 2 * 2 + 1]
        assert [(row[0], some[0]["groups"][row[1]]) for row in _rows(some)] == [
            ("half", half),
            ("all", everyone),
            ("chain", half),
            ("a2a", everyone),
            ("bwd/a2a", everyone),
            ("bwd/a2a_grad", everyone),
        ]
    second = [_rows(some)[1] for some in lines]
    arrived, held = [row[2] for row in second], [row[3] for row in second]
    assert max(range(WORLD), key=arrived.__getitem__) == LATE
    assert all(
        arrived[LATE] - arrived[rank] > 200_000 and held[rank] > 200_000 for rank in range(WORLD) if rank != LATE
    )
    assert held[LATE] < 100_000


def _recorded(count: int) -> ea.Arrivals:
    arrivals = ea.Arrivals()
    arrivals.known[None], arrivals.groups = 0, [[0]]
    for index in range(count):
        row = arrivals.run(arrivals.start, f"op{index % 7}", None, None, None)
        if row is not None:
            arrivals.run(arrivals.end, row)
    return arrivals


@pytest.mark.parametrize("clock", ["host", "events"])
@pytest.mark.parametrize("count", [0, 1, 3000])
def test_long_calls_take_several_bounded_lines_that_add_up(monkeypatch, caplog, count, clock):
    """Each reading of the clock is one tick after the last, and a fake event reads it one tick after its host stamp: an
    exchange takes two ticks, and its lead is that tick and the one from the anchor's event to the host's ``now``."""
    ticks = iter(range(10**6))
    monkeypatch.setattr(time, "perf_counter", lambda: next(ticks) * 0.123456789)
    if clock == "events":
        fake_cuda(monkeypatch)
    else:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    arrivals = _recorded(count)
    starts = [row[1] if clock == "host" else row[2].at for row in arrivals.rows]
    held, lead = (123457, 0) if clock == "host" else (246914, 246914)
    arrivals.log(4, 9)
    raw = [r.getMessage() for r in caplog.records]
    assert all(len(message) <= ea.MAX_LINE for message in raw)
    lines = _messages(caplog, ea.PREFIX)
    assert [line["part"] for line in lines] == list(range(lines[0]["parts"])) and lines[0]["lost"] == 0
    assert len(lines) == 1 if count < 2 else len(lines) > 3
    if count:
        rows = _rows(lines)
        assert len(rows) == count
        assert all(
            abs(row[2] - rows[0][2] - (at - starts[0]) * 1e6) <= 1 for row, at in zip(rows, starts, strict=True)
        )
        assert {row[3] for row in rows} == {held} and {row[4] for row in rows} == {lead}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU: times a real stream with CUDA events")
def test_on_a_gpu_the_events_time_the_stream_and_not_the_host(monkeypatch, caplog, one_rank):
    """The line against the recorder's events, other events around the work, and the host's times, all of one call."""
    matrix = torch.ones(4096, 4096, device="cuda")
    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    _record(monkeypatch, "0")
    phase_timer.begin_call()
    with ea.at("busy", one_rank):
        first.record()
        torch.mm(matrix, matrix)
        last.record()
    with ea.at("next", one_rank):
        pass
    (_, issued, start, end, _), (_, next_issued, next_start, next_end, _) = ea._RECORDER.rows
    phase_timer.end_call()
    (line,) = _messages(caplog, ea.PREFIX)
    busy, following = _rows([line])
    assert (busy[0], following[0]) == ("busy", "next") and line["groups"] == [[0]] and line["lost"] == 0
    gap = start.elapsed_time(next_start) * 1000
    assert 10 < first.elapsed_time(last) * 1000 <= busy[3] + 10
    assert abs(busy[3] - start.elapsed_time(end) * 1000) <= 1
    assert abs(following[3] - next_start.elapsed_time(next_end) * 1000) <= 1
    assert abs(following[2] - busy[2] - gap) <= 10
    assert abs(following[4] - busy[4] - (gap - (next_issued - issued) * 1e6)) <= 10


def test_only_the_end_of_a_call_is_ever_lost(monkeypatch, caplog):
    monkeypatch.setattr(ea, "MAX_EVENTS", 2000)
    monkeypatch.setattr(ea, "MAX_PARTS", 2)
    arrivals = _recorded(2500)
    arrivals.rows[3][3] = None  # its exchange raised
    kept = [f"op{index % 7}" for index in range(2500)]
    arrivals.log(0, 0)
    lines = _messages(caplog, ea.PREFIX)
    rows = _rows(lines)
    assert len(lines) == 2 and len(rows) + lines[0]["lost"] == 2500 and lines[0]["lost"] > 501
    assert [row[0] for row in rows] == kept[: len(rows)] and rows[3][3] == -1


def test_the_modules_own_errors_end_the_record_and_not_the_call(monkeypatch, caplog, one_rank):
    def broken(*_):
        raise RuntimeError("no event")

    _record(monkeypatch, "0")
    monkeypatch.setattr(ea.Arrivals, "_stamp", broken)
    phase_timer.begin_call()
    value = torch.ones(2)
    with ea.at("one"):
        dist.all_reduce(value, group=one_rank)
    with pytest.raises(TypeError):  # the collective's own error still reaches its caller
        with ea.at("one"):
            dist.all_reduce(value, nonsense=1)
    phase_timer.end_call()
    assert torch.equal(value, torch.ones(2)) and _messages(caplog, ea.PREFIX) == []
    assert f"{ea.PREFIX}dropped for call 0 after its own RuntimeError" in [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize("text", ["2", None])
def test_the_training_engine_reads_the_switch(monkeypatch, caplog, text):
    import deepspeed

    from arctic_platform.common import deepspeed_engine

    engine = types.SimpleNamespace(optimizer=None)
    monkeypatch.setattr(deepspeed, "initialize", lambda **_: (engine, None, None, None))
    if text is not None:
        monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    model = torch.nn.Linear(2, 2)
    kwargs = dict(optimizer=None, ep_size=1, mpu=None, model_path="", rank=5)
    built = deepspeed_engine.initialize_training_engine(model, {}, **kwargs)
    assert built == (engine, None, None)
    assert ea._STATE.calls == (set() if text is None else {2})
    assert [("rank=5" in r.getMessage()) for r in caplog.records if r.name == ea.__name__] == [True] * (
        text is not None
    )
    monkeypatch.setenv(ea.ARRIVALS_ENV, "nonsense")
    with pytest.raises(ValueError, match=ea.ARRIVALS_ENV):
        deepspeed_engine.initialize_training_engine(model, {}, **kwargs)
