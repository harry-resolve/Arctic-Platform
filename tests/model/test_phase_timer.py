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

import time

import torch

from arctic_platform.debug import phase_timer


class _Event:
    """``torch.cuda.Event`` on the host clock."""

    def __init__(self, enable_timing=False):
        self.at = 0.0

    def record(self):
        self.at = time.perf_counter()

    def elapsed_time(self, end):
        return (end.at - self.at) * 1000


def fake_cuda(monkeypatch) -> list:
    """Makes the timers take their CUDA-event path on a CPU host; returns the list each device sync appends to."""
    syncs: list = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: syncs.append(1))
    return syncs


def test_spans_of_a_key_sum_in_device_seconds_and_host_seconds(monkeypatch):
    syncs = fake_cuda(monkeypatch)
    ticks = iter(range(100))
    monkeypatch.setattr(time, "perf_counter", lambda: float(next(ticks)))
    timer = phase_timer.PhaseTimer()
    with timer.span("a"):  # events at 0 and 6, host clock 1 to 7
        with timer.span("b", sync=True):  # events at 2 and 4, host clock 3 to 5
            pass
    with timer.span("b"):  # events at 8 and 10, host clock 9 to 11
        pass
    assert len(syncs) == 2
    assert timer.totals() == ({"a": 6.0, "b": 4.0}, {"a": 6.0, "b": 4.0})
    assert timer.totals() == ({}, {})
