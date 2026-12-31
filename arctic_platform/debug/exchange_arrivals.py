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
"""When each rank reaches each exchange of chosen model calls, and what a few GPUs run in them.

:data:`ARRIVALS_ENV` selects both, for example ``calls=24-27 kernels=30 ranks=0,64``. Unset, nothing is recorded or logged.

- ``calls``: every rank logs, for each of these model calls, the moment its compute stream reached every exchange and how
  long the exchange held it (``exchange arrivals:`` lines, below).
- ``kernels``, ``ranks``: these ranks (default ``0``) run ``torch.profiler`` over these calls and log a summary of their
  GPU kernels (``kernel_trace.py``). The profiler slows its rank, and so every rank that waits for it: choose other calls
  than for ``calls``, and later ones.

Calls count from 0 in each worker process: every forward of ``run_pipeline``, those without a backward included.
Forwards whose losses are summed into one backward count once.

**What is recorded.** The blocking collectives of ``torch.distributed`` in :data:`COLLECTIVES`, whoever calls them
(sequence parallelism, the losses, DeepSpeed's and our own gradient reduces), and the expert exchanges that
``phase_timer`` names, which do not use ``torch.distributed``. Not recorded: ``isend`` / ``irecv`` (``P2POp`` compares
them by identity), object collectives, and exchanges between model calls. A name bound with
``from torch.distributed import ...`` is missed.

**The lines.** A call takes one or more lines of at most :data:`MAX_LINE` characters: ``call``, ``rank``, ``part`` of
``parts``, ``ev``. Part 0 also has:

- ``t0_us``: Unix time of the first exchange's start on this host's clock, and ``anchor_us``, how long the device took to
  answer when the two clocks were read together (an upper bound of that error). Hosts' clocks may differ.
- ``ops``: ``[<open phase>/<collective>, <group>]``; ``~`` marks an asynchronous one, whose end is only its launch.
  ``groups``: the global ranks of each group, as ``[first, last, step]`` or a list.
- ``lost``: exchanges missing from the lines, over :data:`MAX_EVENTS` or :data:`MAX_PARTS`, or left open.

``ev`` holds ``op,gap,held,lead`` per exchange, separated by ``;``, in microseconds: the start after the previous
exchange's start (the first's is 0), start to end on the compute stream, and how long before the device's start the
host issued it. A lead near 0 means the device had run out of work. The k-th exchange of an op on one rank is the k-th of
that op on every rank of its group.

It only observes: two CUDA events per exchange on the current stream, no added synchronization inside a call, and no
tensor, stream order or collective changes. An error of its own ends the call's record, never the call.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import os
import re
import socket
import threading
import time
from collections.abc import Callable

import torch
import torch.distributed

ARRIVALS_ENV = "ARCTIC_EXCHANGE_ARRIVALS"
PREFIX = "exchange arrivals: "
COLLECTIVES = (
    "all_reduce",
    "all_reduce_coalesced",
    "reduce",
    "broadcast",
    "all_gather",
    "all_gather_into_tensor",
    "reduce_scatter",
    "reduce_scatter_tensor",
    "all_to_all",
    "all_to_all_single",
    "batch_isend_irecv",
    "barrier",
)
# Log volume: a rank logs at most MAX_CALLS x MAX_PARTS lines, a traced rank 4 more per traced call. With 256 ranks that
# is at most 8 x 12 x 256 lines of 8,000 characters (197 MB) and 2 x 8 x 4 more (0.5 MB) in a job's life.
MAX_CALLS = 8
MAX_PARTS = 12
MAX_LINE = 8000
MAX_KERNEL_CALLS = 2
MAX_KERNEL_RANKS = 8
# Exchanges one call records, each two CUDA events.
MAX_EVENTS = 8192

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Plan:
    """The calls to record, the calls to trace, and whether this rank traces."""

    calls: frozenset[int]
    kernels: frozenset[int]
    ranks: frozenset[int]


_PLAN: Plan | None = None
_CALLS = -1  # the current call's number


def _numbers(name: str, text: str, most: int) -> frozenset[int]:
    found: set[int] = set()
    for item in text.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", item)
        if match is None:
            raise ValueError(f"{ARRIVALS_ENV}: {name}={text!r} is not a list of numbers and ranges like 3,8-11")
        first, last = int(match[1]), int(match[2] or match[1])
        if last < first or last - first >= most:
            raise ValueError(f"{ARRIVALS_ENV}: {name} takes 1 to {most} numbers, got the range {item}")
        found.update(range(first, last + 1))
    if len(found) > most:
        raise ValueError(f"{ARRIVALS_ENV}: {name} takes 1 to {most} numbers, got {len(found)}")
    return frozenset(found)


def plan_from_env() -> Plan | None:
    """The plan :data:`ARRIVALS_ENV` describes, ``None`` when it is unset or empty. Raises on anything else."""
    text = os.environ.get(ARRIVALS_ENV, "").strip()
    if not text:
        return None
    most = dict(calls=MAX_CALLS, kernels=MAX_KERNEL_CALLS, ranks=MAX_KERNEL_RANKS)
    fields: dict[str, frozenset[int]] = {}
    for item in text.split():
        name, equals, value = item.partition("=")
        if not equals or name not in most or name in fields:
            raise ValueError(f"{ARRIVALS_ENV}: {item!r} is not one of calls=, kernels=, ranks=, each at most once")
        fields[name] = _numbers(name, value, most[name])
    if "calls" not in fields and "kernels" not in fields:
        raise ValueError(f"{ARRIVALS_ENV}: {text!r} selects no call")
    if "ranks" in fields and "kernels" not in fields:
        raise ValueError(f"{ARRIVALS_ENV}: ranks= only applies to kernels=")
    return Plan(
        fields.get("calls", frozenset()), fields.get("kernels", frozenset()), fields.get("ranks", frozenset({0}))
    )


def install(plan: Plan | None, rank: int) -> None:
    """Applies ``plan`` to this process's model calls from the next one on, which is call 0."""
    global _PLAN, _CALLS
    _PLAN, _CALLS = plan, -1
    if plan is not None:
        logger.info(
            "exchange arrivals: on, rank=%d host=%s calls=%s kernels=%s kernel_ranks=%s, at most %d lines of %d "
            "characters per call and rank",
            rank,
            socket.gethostname(),
            sorted(plan.calls),
            sorted(plan.kernels),
            sorted(plan.ranks) if plan.kernels else [],
            MAX_PARTS,
            MAX_LINE,
        )


def next_call(rank: int) -> tuple[int | None, bool, bool]:
    """Counts a model call: its number (``None`` without a plan), whether this rank records its exchanges, and whether
    it traces its kernels."""
    global _CALLS
    if _PLAN is None:
        return None, False, False
    _CALLS += 1
    return _CALLS, _CALLS in _PLAN.calls, _CALLS in _PLAN.kernels and rank in _PLAN.ranks


def find_group(args: tuple, kwargs: dict):
    """The process group among a function's arguments, ``None`` (every rank) without one."""
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.distributed.ProcessGroup):
            return value
    return None


class Arrivals:
    """One model call's exchanges. Training code reaches it only through methods that never raise an error of this
    module's own."""

    def __init__(self, phases: list[str]):
        self.phases = phases  # the open phases, outermost first
        self.lock = threading.RLock()  # backward hooks fire on autograd's threads
        self.closed, self.failed = False, None
        self.events: list[list] = []  # [op index, host seconds, start event, end event or host seconds]
        self.ops: dict[tuple[str, int], int] = {}
        self.groups: dict[object, int] = {}
        self.lost = 0
        self.expert_group = None
        self.own: dict[str, Callable] = {}
        self.cuda = torch.cuda.is_available()

    def _run(self, operation, *args):
        """``operation(*args)`` while the call is open. An error in it ends this call's record and goes no further."""
        try:
            with self.lock:
                return None if self.closed else operation(*args)
        except Exception as error:
            self.failed = type(error).__name__
            self.closed = True
            return None

    def watch(self) -> None:
        """Records the collectives of ``torch.distributed`` until :meth:`seal`."""
        self._run(self._watch)

    def _watch(self) -> None:
        for name in COLLECTIVES:
            function = getattr(torch.distributed, name, None)
            if function is not None:
                self.own[name] = function
                setattr(torch.distributed, name, self._watched(name, function))

    def _watched(self, name: str, function: Callable) -> Callable:
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            event = self._run(self._start_collective, name, args, kwargs)
            try:
                return function(*args, **kwargs)
            finally:
                self.end(event)

        return wrapper

    def _start_collective(self, name: str, args: tuple, kwargs: dict) -> list | None:
        group = find_group(args, kwargs)
        if name == "batch_isend_irecv":
            operations = args[0] if args else kwargs.get("p2p_op_list")
            group = operations[0].group if operations else None
        phase = self.phases[-1] if self.phases else "outside"
        return self._start(f"{phase}/{name}{'~' if kwargs.get('async_op') else ''}", group)

    def start_expert(self, name: str, group) -> list | None:
        """An expert exchange's part ``name``, or its backward. Only the first part of a dispatch gets the ``group``:
        the parts and backwards after it belong to the same one."""
        return self._run(self._start_expert, name, group)

    def _start_expert(self, name: str, group) -> list | None:
        self.expert_group = self.expert_group if group is None else group
        return self._start(name, self.expert_group)

    def _start(self, op: str, group) -> list | None:
        if len(self.events) >= MAX_EVENTS:
            self.lost += 1
            return None
        key = op, self.groups.setdefault(group, len(self.groups))
        event = [self.ops.setdefault(key, len(self.ops)), *self._stamp(), None]
        self.events.append(event)
        return event

    def _stamp(self) -> tuple[float, torch.cuda.Event | None]:
        host = time.perf_counter()
        if not self.cuda:
            return host, None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return host, event

    def end(self, event: list | None) -> None:
        if event is not None:
            self._run(self._end, event)

    def _end(self, event: list) -> None:
        host, stamp = self._stamp()
        event[3] = host if stamp is None else stamp

    def seal(self) -> None:
        """Puts ``torch.distributed`` back and records nothing more; what was recorded can still be logged."""
        with self.lock:
            self.closed = True
            own, self.own = self.own, {}
        for name, function in own.items():
            setattr(torch.distributed, name, function)

    def log(self, call: int, rank: int) -> None:
        """Logs a sealed call's lines, or a warning that they are lost. The caller has synchronized the device."""
        try:
            if self.failed is None:
                try:
                    lines = self._lines(call, rank)
                except Exception as error:
                    self.failed = type(error).__name__
                else:
                    for line in lines:
                        logger.info("%s%s", PREFIX, line)
                    return
            logger.warning("%sdropped for call %d after its own %s", PREFIX, call, self.failed)
        except Exception:  # a log handler that raises must not end the training step
            pass
        finally:
            self.events, self.groups = [], {}

    def _lines(self, call: int, rank: int) -> list[str]:
        """The call's lines, each at most :data:`MAX_LINE` characters with its prefix."""
        # The device is idle: this event completes when the host reads its clocks.
        before, anchor = self._stamp()
        if anchor is not None:
            anchor.synchronize()
        now, wall = time.perf_counter(), time.time()

        def since_anchor(stamp) -> float:
            return stamp - now if isinstance(stamp, float) else -stamp.elapsed_time(anchor) / 1000

        complete = [event for event in self.events if event[3] is not None]
        lost = self.lost + len(self.events) - len(complete)
        rows, previous, first = [], None, 0.0
        for op, host, start, end in complete:
            at = since_anchor(host if start is None else start)
            held, lead = since_anchor(end) - at, at - (host - now)
            first = at if previous is None else first
            gap = 0.0 if previous is None else at - previous
            previous = at if previous is None else previous + round(gap * 1e6) / 1e6  # rounded gaps still add up
            rows.append(",".join(str(value) for value in (op, *(round(s * 1e6) for s in (gap, held, lead)))))
        ranks = [
            _compact(list(range(_world())) if group is None else torch.distributed.get_process_group_ranks(group))
            for group in self.groups
        ]
        head = dict(
            t0_us=round((wall + first) * 1e6),
            anchor_us=round((now - before) * 1e6),
            ops=[[name, group] for name, group in self.ops],
            groups=ranks,
        )

        def text(part: int, parts: int, some: list[str], lost: int) -> str:
            more = {**head, "lost": lost} if part == 0 else {}
            return json.dumps(
                dict(call=call, rank=rank, part=part, parts=parts, **more, ev=";".join(some)), separators=(",", ":")
            )

        parts: list[list[str]] = []
        taken = 0
        while len(parts) < MAX_PARTS and (taken < len(rows) or not parts):
            room = MAX_LINE - len(PREFIX) - len(text(len(parts), MAX_PARTS, [], MAX_EVENTS + len(rows)))
            some: list[str] = []
            while taken < len(rows) and len(rows[taken]) + 1 <= room:
                room -= len(rows[taken]) + 1
                some.append(rows[taken])
                taken += 1
            if not some and taken < len(rows):
                raise ValueError("the line's fixed fields pass its limit")
            parts.append(some)
        lost += len(rows) - taken
        return [text(part, len(parts), some, lost) for part, some in enumerate(parts)]


def _world() -> int:
    return torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1


def _compact(ranks: list[int]) -> list[int]:
    """``[first, last, step]`` for more than three evenly spaced ranks, else the ranks."""
    step = ranks[1] - ranks[0] if len(ranks) > 3 else 0
    if step > 0 and ranks == list(range(ranks[0], ranks[-1] + 1, step)):
        return [ranks[0], ranks[-1], step]
    return ranks
