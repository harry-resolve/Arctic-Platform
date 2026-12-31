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
"""The exchange-arrival lines and the kernel-trace lines (``ARCTIC_EXCHANGE_ARRIVALS``)."""

import datetime
import json
import logging
import time
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from arctic_platform.debug import exchange_arrivals as ea
from arctic_platform.debug import kernel_trace as kt
from arctic_platform.debug import phase_timer
from tests.model.test_phase_timer import _call
from tests.model.test_phase_timer import _cpu_kernels  # noqa: F401  autouse: CPU stand-ins, timers restarted
from tests.model.test_phase_timer import _Engine
from tests.model.test_phase_timer import fake_cuda

WORLD = 4
LATE = 2


@pytest.fixture(autouse=True)
def _no_plan(monkeypatch, caplog):
    monkeypatch.delenv(ea.ARRIVALS_ENV, raising=False)
    monkeypatch.setattr(ea, "_PLAN", None)
    monkeypatch.setattr(ea, "_CALLS", -1)
    monkeypatch.setattr(phase_timer, "_ARRIVALS", None)
    monkeypatch.setattr(phase_timer, "_TRACE", None)
    caplog.set_level(logging.INFO)


def _plan(monkeypatch, text: str, rank: int = 0) -> None:
    monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    ea.install(ea.plan_from_env(), rank)


def _messages(caplog, prefix: str) -> list[dict]:
    found = [r.getMessage() for r in caplog.records]
    return [json.loads(m.removeprefix(prefix)) for m in found if m.startswith(prefix + "{")]


def _rows(lines: list[dict]) -> list[tuple]:
    """(op, group, start, held, lead) in microseconds of one call's lines."""
    head, at, rows = lines[0], lines[0]["t0_us"], []
    for item in ";".join(line["ev"] for line in lines).split(";"):
        op, gap, held, lead = map(int, item.split(","))
        at += gap
        rows.append((*head["ops"][op], at, held, lead))
    return rows


@pytest.mark.parametrize(
    "text, calls, kernels, ranks",
    [
        ("calls=3,8-10", {3, 8, 9, 10}, set(), {0}),
        ("  kernels=5-6   ranks=0,64 ", set(), {5, 6}, {0, 64}),
        ("calls=0-7 kernels=9", set(range(8)), {9}, {0}),
    ],
)
def test_the_switch_names_calls_and_ranks(monkeypatch, text, calls, kernels, ranks):
    monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    assert ea.plan_from_env() == ea.Plan(frozenset(calls), frozenset(kernels), frozenset(ranks))


@pytest.mark.parametrize("text", [None, "", "  "])
def test_without_the_switch_there_is_no_plan(monkeypatch, caplog, text):
    if text is not None:
        monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    ea.install(ea.plan_from_env(), 0)
    assert ea._PLAN is None and ea.next_call(0) == (None, False, False) and caplog.records == []


@pytest.mark.parametrize(
    "text",
    ["1", "calls=", "calls=a", "calls=3-1", "calls=0-8", "calls=0-999999999", "calls=0-4,6-9", "calls=1 calls=2"]
    + ["kernels=0-2", "kernels=1 ranks=0-8", "ranks=0", "calls=1 ranks=0", "call=1", "calls=1;kernels=2", "calls=-1"],
)
def test_a_malformed_or_unbounded_switch_is_refused(monkeypatch, text):
    monkeypatch.setenv(ea.ARRIVALS_ENV, text)
    with pytest.raises(ValueError, match=ea.ARRIVALS_ENV):
        ea.plan_from_env()


def test_a_call_that_is_not_selected_is_left_alone(monkeypatch, caplog):
    own = {name: getattr(dist, name) for name in ea.COLLECTIVES}
    _plan(monkeypatch, "calls=5")
    engine = _Engine()
    _call(engine)
    assert not phase_timer._ON and phase_timer._TIMER.host == {} and vars(engine.optimizer) == dict(reduces=1)
    assert {name: getattr(dist, name) for name in ea.COLLECTIVES} == own
    (arrival,) = [r.getMessage() for r in caplog.records if r.name == ea.__name__]
    assert arrival.startswith("exchange arrivals: on, rank=0 host=") and "calls=[5] kernels=[]" in arrival


@pytest.fixture
def one_rank(tmp_path):
    if dist.is_initialized():  # another test module's, of this one process
        yield
        return
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.mark.parametrize("cuda", [False, True])
@pytest.mark.parametrize("profile", [None, "all"])
def test_a_selected_call_logs_its_exchanges_and_changes_no_value(monkeypatch, caplog, one_rank, cuda, profile):
    """``run_pipeline`` and the backward on GLM-5.3, with a reduce in the backward as ZeRO's."""

    def reducing(engine):
        engine.optimizer.reduce_ipg_grads = lambda: dist.all_reduce(torch.ones(3))
        return engine

    own = {name: getattr(dist, name) for name in ea.COLLECTIVES}
    plain = _call(reducing(_Engine()))
    if profile is not None:
        monkeypatch.setenv(phase_timer.PROFILE_ENV, profile)
    _plan(monkeypatch, "calls=1")
    engine = reducing(_Engine())
    if cuda:
        syncs = fake_cuda(monkeypatch)
        monkeypatch.setattr(torch.cuda.Event, "synchronize", lambda self: syncs.append(1), raising=False)
    results = [_call(engine) for _ in range(3)]

    for result in results:
        assert plain.keys() == result.keys() and all(torch.equal(plain[name], result[name]) for name in plain)
    assert {name: getattr(dist, name) for name in ea.COLLECTIVES} == own
    lines = _messages(caplog, ea.PREFIX)
    assert [(line["call"], line["rank"], line["part"], line["parts"], line["lost"]) for line in lines] == [
        (1, 0, 0, 1, 0)
    ]
    ops = [row[0] for row in _rows(lines)]
    assert ops.count("zero_reduce/all_reduce") == 1 and lines[0]["groups"] == [[0]]
    assert abs(lines[0]["t0_us"] / 1e6 - time.time()) < 60
    # A selected call logs its profile line too; the others only where PROFILE_ENV selects them.
    profiled = [line["call"] for line in _messages(caplog, "phase profile: ")]
    assert profiled == ([1] if profile is None else [0, 1, 2])


def test_a_failed_call_restores_torch_distributed_and_logs_nothing(monkeypatch, caplog):
    own = {name: getattr(dist, name) for name in ea.COLLECTIVES}
    _plan(monkeypatch, "calls=0-1 kernels=0")
    engine = _Engine()
    engine.fail = RuntimeError("out of memory")
    with pytest.raises(RuntimeError) as raised:
        _call(engine)
    assert raised.value is engine.fail and phase_timer._ARRIVALS is None and phase_timer._TRACE is None
    assert {name: getattr(dist, name) for name in ea.COLLECTIVES} == own
    assert _messages(caplog, ea.PREFIX) == _messages(caplog, kt.PREFIX) == []


@pytest.mark.parametrize("profile", [None, "1"])
def test_every_rank_numbers_the_calls_alike(monkeypatch, profile):
    """Merged forwards are one call on a rank that times it and on one that does not, forward-only calls count."""
    if profile is not None:
        monkeypatch.setenv(phase_timer.PROFILE_ENV, profile)
    _plan(monkeypatch, "calls=7")
    seen = []
    for merged in (0, 3, 0, 2):
        if merged:
            phase_timer.merge_calls(True)
        for _ in range(max(merged, 1)):
            phase_timer.begin_call()
            seen.append(ea._CALLS)
        phase_timer.merge_calls(False)
        phase_timer.end_call()
    assert seen == [0, 1, 1, 1, 2, 3, 3]


def _worker(rank: int, path: str) -> None:
    """Three exchanges in two groups, and one through ``batch_isend_irecv``; rank LATE is late to the second."""
    timeout = datetime.timedelta(seconds=60)
    dist.init_process_group("gloo", init_method=f"file://{path}/store", rank=rank, world_size=WORLD, timeout=timeout)
    halves = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    mine = halves[rank // 2]
    lines: list[str] = []
    ea.logger.setLevel(logging.INFO)
    ea.logger.addHandler(types.SimpleNamespace(level=0, handle=lambda record: lines.append(record.getMessage())))
    ea.install(ea.Plan(frozenset({1}), frozenset(), frozenset({0})), rank)
    results = []
    for _ in range(2):
        phase_timer.begin_call()
        with phase_timer.phase("fwd"):
            value = torch.full((2,), float(rank))
            dist.all_reduce(value, group=mine)
            if rank == LATE:
                time.sleep(0.4)
            work = dist.all_reduce(value, op=dist.ReduceOp.MAX)
            assert work is None
            out = [torch.empty(2) for _ in range(2)]
            dist.all_gather(out, value + rank, group=mine)
            peer = rank ^ 1
            received = torch.empty(2)
            operations = [dist.P2POp(dist.isend, value, peer, mine), dist.P2POp(dist.irecv, received, peer, mine)]
            for request in dist.batch_isend_irecv(operations):
                request.wait()
            dist.all_reduce(value, async_op=True).wait()
        phase_timer.end_call()
        results.append([value, *out, received])
    assert all(torch.equal(a, b) for a, b in zip(*results, strict=True))
    lines = [json.loads(line.removeprefix(ea.PREFIX)) for line in lines if line.startswith(ea.PREFIX + "{")]
    torch.save(lines, f"{path}/{rank}.pt")
    dist.destroy_process_group()


def test_the_rank_the_others_wait_for_shows_in_the_lines(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path),), nprocs=WORLD, join=True)
    lines = [torch.load(tmp_path / f"{rank}.pt") for rank in range(WORLD)]
    everyone = [0, WORLD - 1, 1]
    for rank, some in enumerate(lines):
        assert [(line["call"], line["rank"], line["lost"]) for line in some] == [(1, rank, 0)]
        half = [rank // 2 * 2, rank // 2 * 2 + 1]
        assert [(op, some[0]["groups"][group]) for op, group, *_ in _rows(some)] == [
            ("fwd/all_reduce", half),
            ("fwd/all_reduce", everyone),
            ("fwd/all_gather", half),
            ("fwd/batch_isend_irecv", half),
            ("fwd/all_reduce~", everyone),
        ]
    second = [_rows(some)[1] for some in lines]
    arrived, held = [row[2] for row in second], [row[3] for row in second]
    assert max(range(WORLD), key=arrived.__getitem__) == LATE
    assert all(
        arrived[LATE] - arrived[rank] > 200_000 and held[rank] > 200_000 for rank in range(WORLD) if rank != LATE
    )
    assert held[LATE] < 100_000


def _recorded(count: int) -> ea.Arrivals:
    arrivals = ea.Arrivals(["fwd"])
    for index in range(count):
        arrivals.end(arrivals.start_expert(f"op{index % 7}", None))
    arrivals.seal()
    return arrivals


@pytest.mark.parametrize("count", [0, 1, 3000])
def test_long_calls_take_several_bounded_lines_that_add_up(monkeypatch, caplog, count):
    ticks = iter(range(10**6))
    monkeypatch.setattr(time, "perf_counter", lambda: next(ticks) * 0.123456789)
    arrivals = _recorded(count)
    starts = [event[1] for event in arrivals.events]
    arrivals.log(4, 9)
    raw = [r.getMessage() for r in caplog.records]
    assert all(len(message) <= ea.MAX_LINE for message in raw)
    lines = _messages(caplog, ea.PREFIX)
    assert [line["part"] for line in lines] == list(range(lines[0]["parts"])) and lines[0]["lost"] == 0
    assert len(lines) == (1 if count < 2 else len(lines)) and (count < 2 or len(lines) > 3)
    if count:
        rows = _rows(lines)
        assert len(rows) == count
        assert all(
            abs(row[2] - rows[0][2] - (at - starts[0]) * 1e6) <= 1 for row, at in zip(rows, starts, strict=True)
        )
        assert {row[3] for row in rows} == {123457} and {row[4] for row in rows} == {0}


def test_exchanges_over_the_limits_are_counted_as_lost(monkeypatch, caplog):
    monkeypatch.setattr(ea, "MAX_EVENTS", 2000)
    monkeypatch.setattr(ea, "MAX_PARTS", 2)
    arrivals = _recorded(2500)
    arrivals.events[3][3] = None  # one that never ended
    arrivals.log(0, 0)
    lines = _messages(caplog, ea.PREFIX)
    assert len(lines) == 2 and len(_rows(lines)) + lines[0]["lost"] == 2500 and lines[0]["lost"] > 501


def test_the_modules_own_errors_end_the_record_and_not_the_call(monkeypatch, caplog, one_rank):
    def broken(*_):
        raise RuntimeError("no event")

    _plan(monkeypatch, "calls=0")
    monkeypatch.setattr(ea.Arrivals, "_stamp", broken)
    phase_timer.begin_call()
    value = torch.ones(2)
    dist.all_reduce(value)
    with pytest.raises(TypeError):  # the collective's own error still reaches its caller
        dist.all_reduce(value, nonsense=1)
    phase_timer.end_call()
    assert torch.equal(value, torch.ones(2)) and _messages(caplog, ea.PREFIX) == []
    assert f"{ea.PREFIX}dropped for call 0 after its own RuntimeError" in [r.getMessage() for r in caplog.records]


def test_the_expert_exchange_keeps_the_dispatchs_group(monkeypatch, caplog, one_rank):
    group = dist.new_group([0])

    @phase_timer.timed("moe_dispatch", "dispatch_submit")
    def submit(value, group):
        return value

    @phase_timer.timed("moe_combine", "combine_consume")
    def consume():
        pass

    _plan(monkeypatch, "calls=0")
    phase_timer.begin_call()
    with phase_timer.phase("fwd"):
        submit(1, group)
        consume()
        dist.barrier()
    phase_timer.end_call()
    (line,) = _messages(caplog, ea.PREFIX)
    assert line["ops"] == [["dispatch_submit", 0], ["combine_consume", 0], ["fwd/barrier", 1]]


def _event(name, start, end, stream=None, correlation=0, annotation=False):
    """A profiler event in microseconds: on the device with a stream, else on the host."""
    kind = torch.profiler.DeviceType.CPU if stream is None else torch.profiler.DeviceType.CUDA
    values = dict(device_type=kind, name=name, start_ns=start * 1000, duration_ns=(end - start) * 1000)
    values.update(device_resource_id=stream or 0, correlation_id=correlation, is_user_annotation=annotation)
    return types.SimpleNamespace(**{key: lambda value=value: value for key, value in values.items()})


EVENTS = [
    _event("cudaLaunchKernel", 0, 1, correlation=1),
    _event("mm", 100, 200, 7, 1),
    _event("cudaLaunchKernel", 230, 231, correlation=2),
    _event("mm", 250, 300, 7, 2),  # idle 50: 30 until its launch, 20 held
    _event("cudaLaunchKernel", 240, 241, correlation=3),
    _event("softmax", 500, 900, 7, 3),  # idle 200, launched before it: held, 150 of them behind stream 20
    _event("ncclKernel", 280, 450, 20, 4),
    _event("orphan", 950, 1000, 7, 5),  # idle 50, no launch
    _event("aten::mm", 0, 900, correlation=6),
    _event("Stream Wait Event", 300, 500, 7, 8),
    _event("fwd", 0, 1000, 7, 0, annotation=True),
]


def test_a_traces_idle_time_is_split_by_what_the_next_kernel_waited_for():
    work, truncated = kt.read(EVENTS)
    assert [item.name for item in work] == ["mm", "mm", "ncclKernel", "softmax", "orphan"] and truncated == 0
    summary, kernels, gaps, timeline = kt.report(work, truncated)
    assert summary["span_us"] == 1000 and summary["main"] == 7 and summary["main_busy_us"] == 600
    assert (summary["host_us"], summary["held_us"], summary["unknown_us"]) == (30, 320, 50)
    assert summary["held_other_busy_us"] == 150 and summary["tail_us"] == 0
    assert summary["main_busy_us"] + 30 + 320 + 50 + summary["tail_us"] == summary["span_us"]
    assert summary["streams"] == [[7, 4, 600, "softmax"], [20, 1, 170, "ncclKernel"]]
    assert kernels["top"] == [["softmax", 1, 400], ["mm", 2, 150], ["orphan", 1, 50]]
    assert gaps["top"] == [["softmax", 1, 0, 200], ["mm", 2, 30, 120]]
    busy, host = ([line[key] for line in [timeline]][0] for key in ("busy", "host"))
    assert len(busy) == len(host) == kt.BINS
    assert busy[: kt.BINS // 10] == "0" * (kt.BINS // 10) and busy[kt.BINS // 10 : kt.BINS // 5] == "9" * (
        kt.BINS // 10
    )
    assert host.count("9") == 30 * kt.BINS // 1000 and host.strip("0") == "9" * host.count("9")


def test_a_traces_lines_are_bounded_and_an_empty_one_says_so():
    long = [kt.Work(i * 10, i * 10 + 5, i % 60, f"kernel<{i}>" + "x" * 200, i * 10 - 1) for i in range(500)]
    lines = [kt._bounded(dict(call=1, rank=2, **line)) for line in kt.report(long, 3)]
    assert len(lines) == 4 and all(len(kt.PREFIX) + len(line) <= kt.MAX_LINE for line in lines)
    assert json.loads(lines[0])["truncated"] == 3
    assert kt.report([], 0) == [dict(part="summary", kernels=0, truncated=0)]


def test_a_listed_rank_traces_the_listed_call(monkeypatch, caplog):
    made = []

    class Profile:
        def __init__(self, activities):
            assert activities == [torch.profiler.ProfilerActivity.CUDA]
            self.calls, self.profiler = [], types.SimpleNamespace(
                kineto_results=types.SimpleNamespace(events=lambda: EVENTS)
            )
            made.append(self)

        def start(self):
            self.calls.append("start")

        def stop(self):
            self.calls.append("stop")

    monkeypatch.setattr(torch.profiler, "profile", Profile)
    for rank in (0, 3):
        monkeypatch.setattr(phase_timer, "_rank", lambda rank=rank: rank)
        _plan(monkeypatch, "kernels=1 ranks=3", rank)
        for _ in range(3):
            phase_timer.begin_call()
            phase_timer.end_call()
    assert [profile.calls for profile in made] == [["start", "stop"]]
    lines = _messages(caplog, kt.PREFIX)
    assert [(line["call"], line["rank"], line["part"]) for line in lines] == [
        (1, 3, part) for part in ("summary", "kernels", "gaps", "timeline")
    ]


@pytest.fixture
def host_profiler(monkeypatch):
    """The profiler recording the host: a CPU build of torch refuses to record the device alone."""
    profile = torch.profiler.profile
    host = [torch.profiler.ProfilerActivity.CPU]
    monkeypatch.setattr(torch.profiler, "profile", lambda activities: profile(activities=host))
    return profile


@pytest.mark.parametrize("step", ["start", "stop"])
def test_a_failing_profiler_does_not_end_the_call(monkeypatch, caplog, host_profiler, step):
    def fail(self):
        raise RuntimeError("CUPTI")

    monkeypatch.setattr(host_profiler, step, fail)
    _plan(monkeypatch, "kernels=0")
    _call(_Engine())
    assert f"{kt.PREFIX}dropped for call 0 after its own RuntimeError" in [r.getMessage() for r in caplog.records]


def test_the_real_profiler_runs_over_a_call(monkeypatch, caplog, host_profiler):
    """On a CPU host it records no device work; its results still have the interface that ``read`` uses."""
    _plan(monkeypatch, "kernels=0")
    plain = _call(_Engine())
    traced = _call(_Engine())
    assert all(torch.equal(plain[name], traced[name]) for name in plain)
    assert [line["kernels"] for line in _messages(caplog, kt.PREFIX)] == [0]
    from torch._C._autograd import _KinetoEvent

    used = (
        "device_type",
        "is_user_annotation",
        "name",
        "correlation_id",
        "start_ns",
        "duration_ns",
        "device_resource_id",
    )
    assert all(callable(getattr(_KinetoEvent, name)) for name in used)


@pytest.mark.parametrize("text", ["calls=2", None])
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
    assert ea._PLAN == (None if text is None else ea.Plan(frozenset({2}), frozenset(), frozenset({0})))
    assert [("rank=5" in r.getMessage()) for r in caplog.records if r.name == ea.__name__] == [True] * (
        text is not None
    )
    monkeypatch.setenv(ea.ARRIVALS_ENV, "nonsense")
    with pytest.raises(ValueError, match=ea.ARRIVALS_ENV):
        deepspeed_engine.initialize_training_engine(model, {}, **kwargs)
