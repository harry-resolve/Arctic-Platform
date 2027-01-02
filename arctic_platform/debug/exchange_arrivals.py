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
"""When each rank reaches each exchange of chosen model calls.

:data:`ARRIVALS_ENV` names the calls, for example ``24-27,40``. In each of them every rank logs when its stream reached
every exchange and how long the exchange held it (``exchange arrivals:`` lines, below). Unset, nothing is recorded or
logged.

Calls count from 0 in each worker process: every forward of ``run_pipeline``, those without a backward included.
Forwards whose losses are summed into one backward count once. A call that raises ends all recording in its process,
because the ranks may no longer count alike.

**What is recorded.** The places in our code that exchange data between GPUs and are wrapped in :func:`at`: sequence
parallelism, the expert token-count agreement (``moe_chunk_count``), the UCCL expert exchange, the KDA state chain,
ZeRO's gradient reduces and the deferred expert exchange. Not recorded, so ranks can wait there unseen: the reductions
of the losses and metrics, the NCCL and DeepEP expert exchanges, expert replica fetches, the UCCL backward barrier, the
waits for a KDA send to finish and for an expert handle that is dropped unused, and everything outside a call, such as the optimizer step.

**What the start of an exchange means.** The moment the calling stream reached the marked block:

- ``sp_*``, ``moe_chunk_count``, ``kda_conv_grad``, ``expert_check``, ``expert_reduce``: this rank was ready for the
  exchange, and the block ends when the stream may go on. Every rank needs every other here, so the last one to start is
  the one the others wait for.
- ``kda_edges``, ``expert_reduce_to_owner``: the same, but only neighbours, or the owner, need the others.
- ``zero_reduce*``: it entered DeepSpeed's bucket reduce, which may first copy, cast and average.
- ``moe_dispatch``, ``moe_combine`` and their ``_grad``: it submitted work to the expert exchange's own stream and went
  on. ``moe_*_wait``: it waited for one submitted earlier, briefly if other work covered the exchange.
- ``kda_state_send``: it posted a send. ``kda_state_receive``: it waited for one. The two are one exchange.

**The lines.** A call takes one or more lines of at most :data:`MAX_LINE` characters: ``call``, ``rank``, ``part`` of
``parts``, ``ev``. Part 0 also has:

- ``t0_us``: Unix time of the first exchange's start on this host's clock; ``anchor_us``: an upper bound of the error
  made when the device's and the host's clocks were read together. Hosts' clocks may differ.
- ``ops``: ``[<site>, <group>]``. ``bwd/`` before a site: this thread was running autograd, so a forward's site there
  is its recompute; a gradient reduce without it came after the backward. ``groups``: the global ranks of each group,
  as ``{"from", "to", "step"}`` or a list.
- ``lost``: exchanges at the end of the call that are missing from the lines, over :data:`MAX_EVENTS` or
  :data:`MAX_PARTS`. It doesn't count lines that a log handler lost: check that every rank and part is there.

``ev`` holds ``op,gap,held,lead`` per exchange in the order they were issued, separated by ``;``, in microseconds: the
start after the previous one's start (the first's is 0), start to end on the stream (-1: it raised), and how long the
start waited in the stream's queue after the host issued it. The k-th exchange of an op is the same one on every rank
of its group only if the ranks did equally many of it and none raised.

It only observes: two CUDA events per exchange on the current stream, one device synchronization after the call, and no
tensor, stream order or collective changes. An error of its own ends the record, never the call; an error the device
reports at the synchronization is the call's own and is raised.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import re
import socket
import threading
import time

import torch
import torch.distributed

ARRIVALS_ENV = "ARCTIC_EXCHANGE_ARRIVALS"
PREFIX = "exchange arrivals: "
# Log volume: a rank logs at most MAX_CALLS x MAX_PARTS data lines per install. With 256 ranks that is at most 8 x 12 x 256
# lines of 8,000 characters (197 MB), plus one short line per rank at the start.
MAX_CALLS = 8
MAX_PARTS = 12
MAX_LINE = 8000
MAX_NUMBER = 10**7
# Exchanges one call records, each two CUDA events, and kinds of them (site and group).
MAX_EVENTS = 8192
MAX_OPS = 48

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _State:
    calls: frozenset[int] = frozenset()
    rank: int = 0
    call: int = -1  # the current call's number
    open: bool = False
    merge: bool = False


_STATE = _State()
_RECORDER: Arrivals | None = None  # of the open call, if it is selected: the one check each exchange makes
_NOTHING = contextlib.nullcontext()


def calls_from_env() -> frozenset[int]:
    """The calls :data:`ARRIVALS_ENV` names, none when it is unset or empty. Raises on anything else."""
    text = os.environ.get(ARRIVALS_ENV, "").strip()
    found: set[int] = set()
    for item in text.split(",") if text else []:
        match = re.fullmatch(r"(\d{1,8})(?:-(\d{1,8}))?", item)
        if match is None:
            raise ValueError(f"{ARRIVALS_ENV}={text!r} is not a list of numbers and ranges like 3,8-11")
        first, last = int(match[1]), int(match[2] or match[1])
        if last < first or last - first >= MAX_CALLS or last > MAX_NUMBER:
            raise ValueError(
                f"{ARRIVALS_ENV} takes at most {MAX_CALLS} calls with numbers up to {MAX_NUMBER}, got {item}"
            )
        found.update(range(first, last + 1))
    if len(found) > MAX_CALLS:
        raise ValueError(f"{ARRIVALS_ENV} takes at most {MAX_CALLS} calls, got {len(found)}")
    return frozenset(found)


def install(calls: frozenset[int], rank: int, optimizer=None) -> None:
    """Records ``calls`` of this process's model calls, counted from the next one on. Call it after every other change to
    ``optimizer``: with calls, DeepSpeed's ``allreduce_bucket``, through which all its gradient reduces go, is wrapped
    for good."""
    global _STATE, _RECORDER
    _STATE, _RECORDER = _State(calls=calls, rank=rank), None
    if not calls:
        return
    try:
        reduces = hasattr(optimizer, "allreduce_bucket")
        host = socket.gethostname()[:64]
        logger.info("%son, rank=%d host=%s calls=%s gradient_reduces=%s", PREFIX, rank, host, sorted(calls), reduces)
        if reduces:
            _watch_reduces(optimizer)
    except Exception:  # a rank that failed here alone would leave the others waiting for it
        _STATE = _State()


def _watch_reduces(optimizer) -> None:
    reduce = optimizer.allreduce_bucket

    def allreduce_bucket(bucket, communication_data_type, rank=None, log=None, divide=True, process_group=None):
        group = (lambda: optimizer.dp_process_group) if process_group is None else process_group
        with at("zero_reduce" if rank is None else "zero_reduce_to_owner", group):
            return reduce(
                bucket, communication_data_type, rank=rank, log=log, divide=divide, process_group=process_group
            )

    optimizer.allreduce_bucket = allreduce_bucket


def begin_call() -> None:
    """Counts a model call and starts its record if it is selected. While calls are merged, the later ones continue the
    first."""
    global _RECORDER
    state = _STATE
    if not state.calls or (state.merge and state.open):
        return
    _RECORDER = None  # still there only if a call was given up between its forward and its backward
    state.call, state.open = state.call + 1, True
    if state.call in state.calls:
        _RECORDER = Arrivals()


def merge_calls(merge: bool) -> None:
    global _RECORDER
    if merge:
        _RECORDER, _STATE.open = None, False  # as in begin_call
    _STATE.merge = merge


def end_call() -> None:
    """Logs the open call, if it was selected."""
    global _RECORDER
    recorder, _RECORDER, _STATE.open = _RECORDER, None, False
    if recorder is not None:
        recorder.log(_STATE.call, _STATE.rank)


def abort_call() -> None:
    """The open call raised: drops it and ends all recording. Never touches the device, which may be stuck."""
    global _STATE, _RECORDER
    if _STATE.calls:
        _STATE, _RECORDER = _State(), None
        with contextlib.suppress(Exception):
            logger.warning("%sended: a model call raised", PREFIX)


def at(site: str, group=None, to: int | None = None, source: int | None = None):
    """Marks the exchange in this block. ``group``: its process group, or a function that returns it, called only while
    recording. ``to`` or ``source``: the other end's global rank in a point-to-point transfer."""
    recorder = _RECORDER
    return _NOTHING if recorder is None else _Exchange(recorder, site, group, to, source)


class _Exchange:
    """A class and not a generator: the block's own exceptions pass through no code of this module."""

    __slots__ = ("recorder", "row", "what")

    def __init__(self, recorder: Arrivals, *what):
        self.recorder, self.what, self.row = recorder, what, None

    def __enter__(self) -> None:
        self.row = self.recorder.run(self.recorder.start, *self.what)

    def __exit__(self, kind, value, traceback) -> None:
        if self.row is not None and kind is None:
            self.recorder.run(self.recorder.end, self.row)


class Arrivals:
    """One model call's exchanges. Training code reaches it only through :meth:`run` and :meth:`log`, which raise no
    error of this module's own."""

    def __init__(self) -> None:
        self.lock = threading.Lock()  # backward hooks run on autograd's threads
        self.failed: str | None = None
        self.rows: list[list] = []  # [op index, host seconds, start event, end event or host seconds or None, stream]
        self.ops: dict[tuple, int] = {}
        self.groups: list[list[int]] = []
        self.known: dict[object, int] = {}  # a group's index in groups
        self.lost = 0

    def run(self, operation, *args):
        """``operation(*args)``. An error in it ends this call's record and goes no further."""
        try:
            with self.lock:
                return operation(*args) if self.failed is None else None
        except Exception as error:
            self.failed = type(error).__name__
            return None

    def start(self, site: str, group, to: int | None, source: int | None) -> list | None:
        if self.lost or len(self.rows) >= MAX_EVENTS:  # only the end is ever cut: the rows before keep their places
            self.lost += 1
            return None
        group = group() if callable(group) else group
        pair = (_STATE.rank, to) if to is not None else (source, _STATE.rank) if source is not None else None
        key = pair or group
        if key not in self.known:
            # Read now: the group may be gone when the call is logged.
            ranks = list(pair) if pair else torch.distributed.get_process_group_ranks(group)
            if ranks not in self.groups:
                self.groups.append(ranks)
            self.known[key] = self.groups.index(ranks)
        host, event, stream = self._stamp()
        backward = torch._C._current_graph_task_id() != -1
        op = f"{'bwd/' if backward else ''}{site[:40]}", self.known[key]
        if op not in self.ops and len(self.ops) >= MAX_OPS:
            raise OverflowError
        row = [self.ops.setdefault(op, len(self.ops)), host, event, None, stream]
        self.rows.append(row)
        return row

    def end(self, row: list) -> None:
        host, event, stream = self._stamp()
        if stream != row[4]:
            raise RuntimeError("the stream changed during an exchange")
        row[3] = host if event is None else event

    def _stamp(self) -> tuple[float, torch.cuda.Event | None, int]:
        host = time.perf_counter()
        if not torch.cuda.is_available():
            return host, None, 0
        event, stream = torch.cuda.Event(enable_timing=True), torch.cuda.current_stream()
        event.record()
        return host, event, stream.stream_id

    def log(self, call: int, rank: int) -> None:
        """Waits for the device and logs the call's lines, or a warning that there are none."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # not in run(): what fails here is the training's work
        lines = self.run(self._lines, call, rank)
        with contextlib.suppress(Exception):  # a log handler that raises must not end the training step
            if lines is None:
                logger.warning("%sdropped for call %d after its own %s", PREFIX, call, self.failed)
            for line in lines or []:
                logger.info("%s%s", PREFIX, line)
        self.rows, self.known = [], {}

    def _lines(self, call: int, rank: int) -> list[str]:
        """The call's lines, each at most :data:`MAX_LINE` characters with its prefix."""
        before, anchor, _ = self._stamp()
        if anchor is not None:
            anchor.synchronize()
        now, wall, after = time.perf_counter(), time.time(), time.perf_counter()

        def since_anchor(stamp) -> float:
            return stamp - now if isinstance(stamp, float) else -stamp.elapsed_time(anchor) / 1000

        rows, previous, first = [], None, 0.0
        for op, host, start, end, _ in self.rows:
            start = host if start is None else start
            at = since_anchor(start)
            first = at if previous is None else first
            gap = 0 if previous is None else round((at - previous) * 1e6)
            previous = at if previous is None else previous + gap / 1e6  # rounded gaps still add up
            if end is None:
                held = -1
            else:
                held = round((end - start if isinstance(end, float) else start.elapsed_time(end) / 1000) * 1e6)
            rows.append(f"{op},{gap},{held},{round((at - (host - now)) * 1e6)}")
        head = dict(
            t0_us=round((wall + first) * 1e6),
            anchor_us=math.ceil((after - before) * 1e6),
            ops=[list(op) for op in self.ops],
            groups=[_compact(ranks) for ranks in self.groups],
        )

        def text(part: int, parts: int, some: list[str], lost: int) -> str:
            more = {**head, "lost": lost} if part == 0 else {}
            return json.dumps(
                dict(call=call, rank=rank, part=part, parts=parts, **more, ev=";".join(some)), separators=(",", ":")
            )

        parts: list[list[str]] = []
        taken = 0
        while len(parts) < MAX_PARTS and (taken < len(rows) or not parts):
            room = MAX_LINE - len(PREFIX) - len(text(len(parts), MAX_PARTS, [], self.lost + len(rows)))
            some: list[str] = []
            while taken < len(rows) and len(rows[taken]) + 1 <= room:
                room -= len(rows[taken]) + 1
                some.append(rows[taken])
                taken += 1
            if room < 0 or (not some and taken < len(rows)):
                raise OverflowError("the line's fixed fields pass its limit")
            parts.append(some)
        lost = self.lost + len(rows) - taken
        return [text(part, len(parts), some, lost) for part, some in enumerate(parts)]


def _compact(ranks: list[int]) -> list[int] | dict[str, int]:
    """More than three evenly spaced ranks by their ends and step, else the ranks."""
    step = ranks[1] - ranks[0] if len(ranks) > 3 else 0
    if step > 0 and ranks == list(range(ranks[0], ranks[-1] + 1, step)):
        return {"from": ranks[0], "to": ranks[-1], "step": step}
    return ranks
