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

"""Phase timing shared by the trainers' profilers: named spans timed with CUDA events (no device synchronization)
and the host clock."""

from __future__ import annotations

import contextlib
import time

import torch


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
