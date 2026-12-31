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
"""A summary of the GPU kernels one rank runs in one model call (``kernels=`` of ``exchange_arrivals.ARRIVALS_ENV``).

``torch.profiler`` records the call's kernels, copies and their launches. Four ``kernel trace:`` lines say what the
stream with the most kernels (``main``) did, in microseconds:

- ``summary``: ``t0_us`` (Unix time of the first launch or kernel) and ``span_us``; per stream ``[id, kernels and
  copies, busy, longest kernel's name]``; ``main_busy_us``; and the main stream's idle time, split by what the next
  kernel waited for: ``host_us``, it was not launched yet; ``held_us``, it was launched but could not start (an exchange
  or another stream's work it depends on), of which other streams were busy for ``held_other_busy_us``; ``unknown_us``,
  its launch was not recorded. ``truncated`` counts events over :data:`MAX_EVENTS`.
- ``kernels``: the main stream's longest totals, ``[name, count, busy]``.
- ``gaps``: the longest idle times before a kernel, by its name, ``[name, gaps, host, held]``.
- ``timeline``: ``bins`` equal parts of the span, one digit each: tenths of the bin the main stream was busy (``busy``)
  and waited for the host (``host``), 9 for nine tenths or more.

A kernel that waits by spinning, as an exchange's own kernels do on their streams, counts as busy.

The profiler changes no value. It adds host time per launch, memory for its records, and a pause while they are read.
CUPTI may stay attached afterwards and slow later calls.
"""

from __future__ import annotations

import collections
import json
import logging
from typing import NamedTuple

import torch

PREFIX = "kernel trace: "
MAX_LINE = 8000
MAX_EVENTS = 2_000_000
BINS = 2000
TOP = 40
NAME = 90
# Device-side records that are no work.
_NOT_WORK = ("Context Sync", "Event Sync", "Stream Sync", "Stream Wait Event")

logger = logging.getLogger(__name__)


class Work(NamedTuple):
    """A kernel or copy, in nanoseconds."""

    start: int
    end: int
    stream: int
    name: str
    launch: int | None  # when the host launched it


class KernelTrace:
    """The profiler over one call. No method raises."""

    def __init__(self) -> None:
        self.profiler = None
        self.failed = None

    def start(self) -> None:
        try:
            self.profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])
            self.profiler.start()
        except Exception as error:
            self.profiler, self.failed = None, type(error).__name__

    def stop(self) -> None:
        """Ends the recording. A trace that is not logged afterwards is dropped with this object."""
        if self.profiler is None:
            return
        try:
            self.profiler.stop()
        except Exception as error:
            self.profiler, self.failed = None, type(error).__name__

    def log(self, call: int, rank: int) -> None:
        try:
            if self.failed is None:
                try:
                    lines = report(*read(self.profiler.profiler.kineto_results.events()))
                except Exception as error:
                    self.failed = type(error).__name__
                else:
                    for line in lines:
                        logger.info("%s%s", PREFIX, _bounded(dict(call=call, rank=rank, **line)))
                    return
            logger.warning("%sdropped for call %d after its own %s", PREFIX, call, self.failed)
        except Exception:  # a log handler that raises must not end the training step
            pass
        finally:
            self.profiler = None


def read(events) -> tuple[list[Work], int]:
    """The device's work in start order, each with its launch, and how many events were left out."""
    launches: dict[int, int] = {}
    device = []
    for event in events[:MAX_EVENTS]:
        if event.device_type() == torch.profiler.DeviceType.CUDA:
            if not event.is_user_annotation() and not event.name().startswith(_NOT_WORK):
                device.append(event)
        elif event.correlation_id() > 0 and event.name().startswith("cu"):  # the CUDA runtime's and driver's calls
            launches[event.correlation_id()] = event.start_ns()
    work = [
        Work(
            e.start_ns(),
            e.start_ns() + e.duration_ns(),
            e.device_resource_id(),
            e.name(),
            launches.get(e.correlation_id()),
        )
        for e in device
    ]
    return sorted(work), max(0, len(events) - MAX_EVENTS)


def _union(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], end)
        else:
            out.append((start, end))
    return out


def _length(spans: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in spans)


def _shared(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    """The length that two unions have in common."""
    total = i = j = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        i, j = (i + 1, j) if a[i][1] < b[j][1] else (i, j + 1)
    return total


def _digits(spans: list[tuple[int, int]], start: int, width: float) -> str:
    """Tenths of each bin that a union covers."""
    covered = [0.0] * BINS
    for a, b in spans:
        for index in range(int((a - start) / width), min(BINS - 1, int((b - start) / width)) + 1):
            low = start + index * width
            covered[index] += max(0.0, min(b, low + width) - max(a, low))
    return "".join(str(min(9, int(10 * part / width))) for part in covered)


def report(work: list[Work], truncated: int) -> list[dict]:
    """The four lines."""
    if not work:
        return [dict(part="summary", kernels=0, truncated=truncated)]
    streams: dict[int, list[Work]] = collections.defaultdict(list)
    for item in work:
        streams[item.stream].append(item)
    main = max(streams, key=lambda stream: len(streams[stream]))
    begin = min(item.start if item.launch is None else min(item.start, item.launch) for item in work)
    end = max(item.end for item in work)
    busy = _union([(item.start, item.end) for item in streams[main]])
    others = _union([(item.start, item.end) for item in work if item.stream != main])

    waits: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    host_spans, held_spans, unknown, reached = [], [], 0, begin
    for item in streams[main]:
        if item.start > reached:
            launched = item.start if item.launch is None else min(max(item.launch, reached), item.start)
            if item.launch is None:
                unknown += item.start - reached
            else:
                host_spans.append((reached, launched))
                held_spans.append((launched, item.start))
                wait = waits[item.name]
                wait[0], wait[1], wait[2] = wait[0] + 1, wait[1] + launched - reached, wait[2] + item.start - launched
        reached = max(reached, item.end)

    def us(nanoseconds: float) -> int:
        return round(nanoseconds / 1000)

    totals: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for item in streams[main]:
        totals[item.name][0] += 1
        totals[item.name][1] += item.end - item.start
    width = max(1, end - begin) / BINS
    return [
        dict(
            part="summary",
            t0_us=begin // 1000,
            span_us=us(end - begin),
            streams=[
                [stream, len(some), us(_length(_union([(i.start, i.end) for i in some]))), max(some, key=lambda i: i.end - i.start).name[:NAME]]
                for stream, some in sorted(streams.items(), key=lambda entry: -len(entry[1]))[:TOP]
            ],
            main=main,
            main_busy_us=us(_length(busy)),
            host_us=us(_length(host_spans)),
            held_us=us(_length(held_spans)),
            held_other_busy_us=us(_shared([span for span in held_spans if span[1] > span[0]], others)),
            unknown_us=us(unknown),
            tail_us=us(end - reached),
            truncated=truncated,
        ),
        dict(
            part="kernels",
            top=[[n[:NAME], count, us(total)] for n, (count, total) in sorted(totals.items(), key=lambda e: -e[1][1])[:TOP]],
        ),
        dict(
            part="gaps",
            top=[[n[:NAME], c, us(a), us(b)] for n, (c, a, b) in sorted(waits.items(), key=lambda e: -e[1][1] - e[1][2])[:TOP]],
        ),
        dict(part="timeline", bins=BINS, busy=_digits(busy, begin, width), host=_digits(host_spans, begin, width)),
    ]  # fmt: skip


def _bounded(line: dict) -> str:
    """``line`` as JSON that fits :data:`MAX_LINE` with its prefix: a list loses its last entries first."""
    while True:
        text = json.dumps(line, separators=(",", ":"))
        if len(PREFIX) + len(text) <= MAX_LINE:
            return text
        entries = line.get("top") or line.get("streams")
        if not entries:
            raise ValueError("the line's fixed fields pass its limit")
        entries.pop()
