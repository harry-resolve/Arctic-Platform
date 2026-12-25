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

"""EP32 EFA rings: the default dispatch and combine configs, with CPU tensors and a stand-in for the uccl runtime."""

import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

INT32_MAX = (1 << 31) - 1


class _Config:
    def __init__(self, num_sms, nvl_send, nvl_recv, rdma_send, rdma_recv):
        self.num_sms = num_sms
        self.nvl_send = nvl_send
        self.nvl_recv = nvl_recv
        self.slots = rdma_recv
        self.send = rdma_send

    def get_rdma_buffer_size_hint(self, hidden_bytes, num_ranks):
        # Normal-mode uccl::Config hint with eight NVL peers.
        size = (self.num_sms // 2) * (num_ranks // 8) * (144 + self.slots * (2 * hidden_bytes + 4144))
        return (size + 127) // 128 * 128


def _buffer(monkeypatch, num_ranks=32, efa=True):
    distributed = Path(__file__).resolve().parents[2] / "arctic_platform/model/implementations/moe/distributed"
    monkeypatch.syspath_prepend(str(distributed))
    ep = SimpleNamespace(Config=_Config, EventHandle=object)
    with patch.dict(sys.modules, {"uccl": SimpleNamespace(ep=ep), "uccl.ep": ep}):
        buffer_type = import_module("uccl_ep").Buffer
    monkeypatch.setattr(buffer_type, "_is_efa", staticmethod(lambda: efa))
    buffer = object.__new__(buffer_type)
    buffer.group_size = num_ranks
    buffer.proxies = []
    buffer.runtime = Mock()
    buffer.runtime.get_num_rdma_ranks.return_value = 4
    buffer._ll_compute_stream_ptr = lambda device: 0
    buffer.get_comm_stream = lambda: None
    return buffer


def _combine_config(buffer, hidden=4096):
    rows = torch.empty((0, hidden), dtype=torch.bfloat16)
    buffer.combine(rows, handle=(rows,) * 12)
    return next(arg for arg in buffer.runtime.internode_combine.call_args.args if isinstance(arg, _Config))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_ep32_efa_dispatch_ring_holds_a_channels_stream(monkeypatch, dtype):
    buffer = _buffer(monkeypatch)

    def dispatch(hidden):
        rows = torch.empty((0, hidden), dtype=dtype)
        x = (rows, torch.empty((0, hidden // 128))) if rows.element_size() == 1 else rows
        handle = (rows,) * 7 + (0, 0) + (rows,) * 3
        buffer.dispatch(x, handle=handle)
        config = next(arg for arg in buffer.runtime.internode_dispatch.call_args.args if isinstance(arg, _Config))
        assert config.get_rdma_buffer_size_hint(2 * hidden, 32) <= INT32_MAX
        return config

    narrow = dispatch(4096)
    # 1,024 rows per SM per rank fit without wrapping, and a full ring spans at most 16 EFA tail updates.
    assert narrow.slots * (narrow.num_sms // 2) >= 1024 * narrow.num_sms
    assert narrow.slots % narrow.send == 0 and narrow.slots // narrow.send <= 16
    dispatch(7168)


def test_ep32_efa_combine_writes_many_rows_inside_a_16_write_ring(monkeypatch):
    buffer = _buffer(monkeypatch)
    config = _combine_config(buffer)
    hosts, forwarder_warps, rows_per_channel_host = 4, 16, 1637
    # uccl's combine launch: nvl_recv splits over the hosts and each share exceeds a chunk; a chunk feeds every warp.
    assert config.nvl_recv % hosts == 0 and config.nvl_recv // hosts > max(config.send, config.nvl_send)
    assert forwarder_warps // hosts <= config.send <= config.slots // 2
    # The EFA tail update: its count rides in 8 bits, and a full ring stays within its 16 sequence numbers.
    assert config.send <= 255
    assert config.slots % config.send == 0 and config.slots // config.send <= 16
    # A 1,637-row stream to one host wraps the ring at most once, where 512 slots took four ring-fulls.
    assert -(-rows_per_channel_host // config.slots) <= 2
    assert config.get_rdma_buffer_size_hint(2 * 4096, 32) <= INT32_MAX
    # Past int32 bytes (hidden 7168 at 32 SMs) combine keeps a ring that fits.
    monkeypatch.setattr(type(buffer), "num_sms", 32)
    assert _combine_config(buffer, 7168).get_rdma_buffer_size_hint(2 * 7168, 32) <= INT32_MAX


# (ranks, EFA) -> the (nvl_send, nvl_recv, rdma_send, rdma_recv) handed to Config before EP32 EFA combine branched.
_OTHER_COMBINE_CONFIGS = {
    (2, True): (10, 256, 6, 128),
    (4, True): (9, 256, 6, 128),
    (8, True): (4, 256, 6, 128),
    (16, True): (4, 288, 12, 512),
    (24, True): (1, 288, 8, 128),
    (64, True): (1, 288, 20, 128),
    (128, True): (1, 560, 12, 128),
    (144, True): (2, 720, 8, 128),
    (160, True): (2, 720, 8, 128),
    (2, False): (10, 256, 6, 128),
    (4, False): (9, 256, 6, 128),
    (8, False): (4, 256, 6, 128),
    (16, False): (4, 288, 12, 128),
    (24, False): (1, 288, 8, 128),
    (32, False): (1, 288, 8, 128),
    (64, False): (1, 288, 20, 128),
    (128, False): (1, 560, 12, 128),
    (144, False): (2, 720, 8, 128),
    (160, False): (2, 720, 8, 128),
}


@pytest.mark.parametrize("case", sorted(_OTHER_COMBINE_CONFIGS))
def test_combine_config_outside_ep32_efa_is_unchanged(monkeypatch, case):
    config = _combine_config(_buffer(monkeypatch, *case))
    assert (config.nvl_send, config.nvl_recv, config.send, config.slots) == _OTHER_COMBINE_CONFIGS[case]
    assert config.num_sms == 20
