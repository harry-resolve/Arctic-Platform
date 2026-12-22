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

"""Per-phase timers for a training model call.

:class:`PhaseTimer` times named spans with CUDA events (no device synchronization) and the host clock; the
vLLM-aligned GLM-5.3 forward's profiler is built on it too. The functions below it time the stock path: one model
call runs from :func:`begin_call` (``run_pipeline``) to :func:`end_call` (after ``engine.backward``), which logs one
JSON line of seconds per phase. The timers only observe: they change no tensor, stream order or collective.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import time

import torch

# "1": rank 0 times every model call and logs one "phase profile" line for it ("all": every rank logs its own).
PROFILE_ENV = "ARCTIC_PHASE_PROFILE"
# "1" (debug, with PROFILE_ENV): synchronize the device around every timed phase, so each phase owns its collectives'
# waits; slows the call.
PROFILE_SYNC_ENV = "ARCTIC_PHASE_PROFILE_SYNC"

logger = logging.getLogger(__name__)


class PhaseTimer:
    """Sums spans by key: seconds between two CUDA events on the current stream (the host clock without CUDA), and
    host seconds."""

    def __init__(self) -> None:
        self.spans: list = []
        self.host: dict[str, float] = {}

    @contextlib.contextmanager
    def span(self, key: str, sync: bool = False):
        cuda = torch.cuda.is_available()
        if cuda:
            # NCCL runs on its own stream: without a device sync a collective's wait shows in the next kernel reading it.
            if sync:
                torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        host_start = time.perf_counter()
        try:
            yield
        finally:
            if cuda:
                if sync:
                    torch.cuda.synchronize()
                end.record()
                self.spans.append((key, start, end))
            self.host[key] = self.host.get(key, 0.0) + time.perf_counter() - host_start

    def totals(self) -> tuple[dict[str, float], dict[str, float]]:
        """Device and host seconds per key since the last read. The caller synchronizes the device first."""
        host, self.host = self.host, {}
        if not torch.cuda.is_available():
            return dict(host), host
        device: dict[str, float] = {}
        for key, start, end in self.spans:
            device[key] = device.get(key, 0.0) + start.elapsed_time(end) / 1000
        self.spans.clear()
        return device, host


_TIMER = PhaseTimer()
_NO_PHASE = contextlib.nullcontext()
# True from begin_call to end_call on a rank that logs: the one check an unprofiled call pays per phase.
_ON = False
# The open call: its index, the names of its open phases (outermost first) and the host times it began and the
# previous one ended.
_CALL: dict = dict(index=-1, open=[], sync=False, start=0.0, end=None, idle=None, shape={})


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def begin_call(engine=None) -> None:
    """Starts a model call's timers when :data:`PROFILE_ENV` selects this rank."""
    global _ON
    end_call()
    mode = os.environ.get(PROFILE_ENV)
    if mode != "all" and (mode != "1" or _rank() != 0):
        return
    _ON = True
    now = time.perf_counter()
    idle = None if _CALL["end"] is None else now - _CALL["end"]
    sync = os.environ.get(PROFILE_SYNC_ENV) == "1"
    _CALL.update(index=_CALL["index"] + 1, sync=sync, start=now, idle=idle, shape={})
    # DeepSpeed ZeRO reduces gradients inside engine.backward, bucket by bucket.
    reduce = getattr(getattr(engine, "optimizer", None), "reduce_ipg_grads", None)
    if reduce is not None and not hasattr(reduce, "__wrapped__"):
        engine.optimizer.reduce_ipg_grads = timed("zero_reduce")(reduce)


def describe_call(tokens: int, cu_seqlens: torch.Tensor) -> None:
    """The open call's packed tokens over its sequence-parallel group and its rows' boundaries."""
    if _ON:
        rows = cu_seqlens.diff()
        _CALL["shape"] = dict(tokens=tokens, rows=rows.numel(), max_row=int(rows.max()))


def phase(name: str):
    """Times the block in a profiled call: as ``name`` at the top level, as ``<top-level phase>.<name>`` inside one
    (a nested phase counts in its parents too). A forward function that the backward's recompute reruns therefore
    reports under both ``fwd`` and ``bwd``."""
    return _phase(name) if _ON else _NO_PHASE


@contextlib.contextmanager
def _phase(name: str):
    names = _CALL["open"]
    names.append(name)
    try:
        with _TIMER.span(name if len(names) == 1 else f"{names[0]}.{name}", _CALL["sync"]):
            yield
    finally:
        names.pop()


def timed(name: str):
    """:func:`phase` as a decorator."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not _ON:
                return fn(*args, **kwargs)
            with _phase(name):
                return fn(*args, **kwargs)

        return wrapper

    return decorate


def end_call() -> None:
    """Logs the open call: ``<phase>_s`` per top-level phase and ``{<phase>: {<nested>: s}}``, in seconds between
    CUDA events; ``call_s`` (the call) and ``idle_s`` (since the previous call ended) on the host clock; the call's
    packed ``tokens``, its ``rows`` and the longest (``max_row``)."""
    global _ON
    if not _ON:
        return
    _ON = False
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _CALL["end"] = time.perf_counter()
    line = dict(call=_CALL["index"], rank=_rank(), sync=int(_CALL["sync"]), **_CALL["shape"])
    line.update(idle_s=_CALL["idle"], call_s=_CALL["end"] - _CALL["start"])
    nested: dict[str, dict[str, float]] = {}
    for key, seconds in _TIMER.totals()[0].items():
        top, _, name = key.partition(".")
        if name:
            nested.setdefault(top, {})[name] = round(seconds, 3)
        else:
            line[f"{top}_s"] = seconds
    line = {k: round(v, 3) if isinstance(v, float) else v for k, v in line.items()}
    logger.info("phase profile: %s", json.dumps({**line, **nested}, separators=(",", ":")))
