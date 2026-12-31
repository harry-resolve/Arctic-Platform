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

"""Sum every gradient across a request's model calls in FP32 and exchange it once per request.

DeepSpeed ZeRO-2 reduces every gradient bucket on every backward: each slice goes to its owner's FP32 partition through
an all-reduce over the parameter group's process group, so every rank of that group waits for the slowest one on
every call. With :data:`ENV` set to ``host``, :func:`install` wraps methods of one optimizer instance so that no call
runs a collective across hosts:

- In a process group whose members sit on several hosts with the same number on each (the dense data-parallel group),
  each chunk is summed in FP32 by the members on the same host (one reduce-scatter there), and each member adds its
  segment to an FP32 accumulator in host memory.
- In any other group (an expert's copies, one per host), an owner adds its own term into its FP32 partition on every
  call, as before, and every other slice is copied as its raw gradient values to host memory and added there in FP32.

:meth:`RequestGradientAccumulator.drain` exchanges the accumulators once per request: per group, an FP32 all-reduce
over the group (or over the members with the same position on every host, then a gather on the host), and the owner
adds the result into its FP32 partition. It runs by itself at the gradient accumulation boundary, or when the caller
asks (``auto_drain=False``). ``step()`` refuses while anything is not drained. Every contribution is converted to
FP32, divided by the averaging divisor and summed in FP32 (the in-place division of the bf16 staging tensor is
skipped through :mod:`fp32_gradient_average`), so the partition at ``step()`` equals the per-call path's up to FP32
summation order.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import queue
import socket
import threading
import time
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Callable

import torch

from arctic_platform.common import fp32_gradient_average

ENV = "ARCTIC_REQUEST_GRADIENT_ACCUMULATE"
_EXCLUSIVE = ("ARCTIC_EXPERT_REDUCE_INTERVAL", "ARCTIC_EXPERT_REDUCE_DEFER_GIB", "ARCTIC_EXPERT_REDUCE_TO_OWNER")
_STAGING_SLOTS = 3
_ADD_TILE = 1 << 20  # elements per host-add tile: the FP32 copy of the source stays in cache

_SIGNATURES = dict(
    allreduce_and_copy_with_multiple_ranks=(
        "small_bucket",
        "communication_data_type",
        "log",
        "divide",
        "process_group",
        "bucket_ranks",
        "output_bucket",
    ),
    reduce_ipg_grads=("comm_dtype",),
    independent_gradient_partition_epilogue=(),
    step=("closure",),
    load_state_dict=(
        "state_dict_list", "load_optimizer_states", "load_from_fp32_weights", "checkpoint_folder", "load_serial", "param_shapes"
    ),
    is_gradient_accumulation_boundary=(),
    _use_compact_grad_partition_buffer=("group_idx",),
)
_WRAPPED = (
    "allreduce_and_copy_with_multiple_ranks",
    "reduce_ipg_grads",
    "independent_gradient_partition_epilogue",
    "step",
    "load_state_dict",
)
_ATTRIBUTES = (
    "real_dp_process_group",
    "bit16_groups",
    "ipg_buckets",
    "partition_size",
    "reduce_bucket_size",
    "device",
    "overlap_comm",
    "cpu_offload",
    "contiguous_gradients",
    "reduce_scatter",
    "use_multi_rank_bucket_allreduce",
)

logger = logging.getLogger(__name__)


def enabled_from_env() -> bool:
    value = os.environ.get(ENV, "").strip()
    if value not in ("", "host"):
        raise ValueError(f'{ENV} must be unset or "host"; got {value!r}')
    return value == "host"


def _host_name() -> str:
    """The host a rank runs on: the DSS server names it per rank (a container's own host name may not be unique)."""
    return os.environ.get("DSS_RANK_HOST") or socket.gethostname()


def _digest(items: Any) -> int:
    return int.from_bytes(hashlib.blake2b(repr(items).encode(), digest_size=8).digest(), "big") >> 2


class _HostAdder:
    """One thread that adds staged gradient tiles into host FP32 accumulators, in submission order."""

    def __init__(self) -> None:
        self._queue: queue.Queue = queue.Queue()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="request-gradient-host-add", daemon=True)
        self._thread.start()

    def submit(self, target, source, divisor, write, event, release) -> None:
        self._queue.put((target, source, divisor, write, event, release))

    def wait(self) -> None:
        self._queue.join()
        if self._error is not None:
            error, self._error = self._error, None
            raise RuntimeError(f"{ENV}: a host gradient add failed") from error

    def _run(self) -> None:
        tile = torch.empty(_ADD_TILE, dtype=torch.float32)
        while True:
            target, source, divisor, write, event, release = self._queue.get()
            try:
                if self._error is None:
                    if event is not None:
                        event.synchronize()  # the copy into the staging slot has landed
                    _accumulate(target, source, divisor, write, tile)
            except BaseException as error:  # reported by wait(); later items are skipped
                self._error = error
            finally:
                release()
                self._queue.task_done()


def _accumulate(target: torch.Tensor, source: torch.Tensor, divisor: float, write: bool, tile: torch.Tensor) -> None:
    """``target`` (FP32) += or = ``source`` / ``divisor`` in FP32, tile by tile: the FP32 conversion of a tile stays in
    cache, which is several times faster than a mixed-dtype in-place add and gives the same bits."""
    for start in range(0, source.numel(), tile.numel()):
        count = min(tile.numel(), source.numel() - start)
        piece = tile[:count]
        piece.copy_(source[start : start + count])
        if divisor != 1.0:
            piece.div_(divisor)
        if write:
            target[start : start + count].copy_(piece)
        else:
            target[start : start + count].add_(piece)


class _Stager:
    """Moves a device tensor to host memory in slot-sized pieces without blocking the compute stream.

    On a GPU: a copy into a device slot on the current stream (where the bucket is read before it is reused), then a
    non-blocking copy into a pinned host slot on a copy stream that waits for it. A slot is reused once the host add of
    its contents has finished; waiting for one is the only point where a backward can block (``waited`` seconds)."""

    def __init__(self, slot_bytes: int, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self.slot_bytes = slot_bytes
        self.host = [torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=self.cuda) for _ in range(_STAGING_SLOTS)]
        self.gpu = [torch.empty(slot_bytes, dtype=torch.uint8, device=device) for _ in range(_STAGING_SLOTS)] if self.cuda else []
        self.copy_stream = torch.cuda.Stream(device=device) if self.cuda else None
        self.free: queue.Queue = queue.Queue()
        for index in range(_STAGING_SLOTS):
            self.free.put(index)
        self.waited = 0.0

    def pieces(self, source: torch.Tensor):
        """Yields (host view, offset, event or None, release) for consecutive slot-sized pieces of ``source``."""
        source = source.reshape(-1)
        per_slot = self.slot_bytes // source.element_size()
        for start in range(0, source.numel(), per_slot):
            count = min(per_slot, source.numel() - start)
            begin = time.perf_counter()
            slot = self.free.get()
            self.waited += time.perf_counter() - begin
            host = self.host[slot][: count * source.element_size()].view(source.dtype)
            release = (lambda index=slot: self.free.put(index))
            if not self.cuda:
                host.copy_(source[start : start + count])
                yield host, start, None, release
                continue
            device = self.gpu[slot][: count * source.element_size()].view(source.dtype)
            device.copy_(source[start : start + count])
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream())
            self.copy_stream.wait_event(ready)
            with torch.cuda.stream(self.copy_stream):
                host.copy_(device, non_blocking=True)
                landed = torch.cuda.Event()
                landed.record(self.copy_stream)
            yield host, start, landed, release


@dataclass
class _Chunk:
    """One exchange of a model call: its slices (elements, owned here) and the host FP32 accumulators."""

    layout: tuple[tuple[int, bool], ...]
    total: int
    sums: list[torch.Tensor | None]  # per slice (per window in a host-summed group)
    outputs: list[torch.Tensor | None] = field(default_factory=list)  # owned slices' FP32 partition views, latest call
    fresh: bool = True  # the next call writes the sums instead of adding


@dataclass
class _Group:
    """The state of one process group whose gradients this rank holds."""

    process_group: Any
    ranks: tuple[int, ...]
    host: Any = None  # the members on this rank's host (host-summed groups only)
    host_size: int = 1
    host_rank: int = 0
    column: Any = None  # the members at this rank's position on every host (None: one host)
    chunks: list[_Chunk] = field(default_factory=list)
    params: list[tuple[int, int, int]] = field(default_factory=list)  # (group index, index in group, elements)
    sealed: bool = False
    position: int = 0
    bucketed: int = 0


class RequestGradientAccumulator:
    def __init__(self, optimizer: Any, groups: list[_Group], auto_drain: bool) -> None:
        self.optimizer = optimizer
        self.auto_drain = auto_drain
        self.groups = sorted(groups, key=lambda group: group.ranks)  # the same order on every rank
        self.by_process_group = {id(group.process_group): group for group in groups}
        self.window = int(optimizer.reduce_bucket_size)
        self.stager = _Stager(4 * self.window, torch.device(optimizer.device))
        self.adder = _HostAdder()
        self.calls = 0
        self.in_epilogue = False
        self.drains = 0
        self._exchange = optimizer.allreduce_and_copy_with_multiple_ranks
        self._reduce = optimizer.reduce_ipg_grads
        self._epilogue = optimizer.independent_gradient_partition_epilogue
        self._step = optimizer.step
        self._load_state_dict = optimizer.load_state_dict
        optimizer.allreduce_and_copy_with_multiple_ranks = self.allreduce_and_copy_with_multiple_ranks
        optimizer.reduce_ipg_grads = self.reduce_ipg_grads
        optimizer.independent_gradient_partition_epilogue = self.independent_gradient_partition_epilogue
        optimizer.step = self.step
        optimizer.load_state_dict = self.load_state_dict

    def _error(self, what: str) -> RuntimeError:
        return RuntimeError(f"{what} ({ENV} is on: gradients are exchanged once per request)")

    # Per call -------------------------------------------------------------------------------------------------------

    def allreduce_and_copy_with_multiple_ranks(
        self,
        small_bucket,
        communication_data_type,
        log=None,
        divide=True,
        process_group=None,
        bucket_ranks=None,
        output_bucket=None,
    ):
        group = self.by_process_group.get(id(process_group))
        if group is None:
            raise self._error(f"a gradient exchange over a process group this rank did not register: {process_group}")
        if divide:  # average_tensor passes divide=False; a dividing caller is unknown
            raise self._error("a gradient exchange asked to divide by the group size")
        output_bucket = list(output_bucket) if output_bucket is not None else [None] * len(small_bucket)
        layout = tuple((buf.numel(), output is not None) for buf, output in zip(small_bucket, output_bucket, strict=True))
        total = sum(numel for numel, _ in layout)
        if not group.sealed and group.position == len(group.chunks):
            windows = len(self._windows(total, group.host_size, self.window))
            sums = [None] * (len(layout) if group.host is None else windows)
            group.chunks.append(_Chunk(layout, total, sums))
        if group.position >= len(group.chunks) or group.chunks[group.position].layout != layout:
            known = group.chunks[group.position].layout if group.position < len(group.chunks) else None
            raise self._error(
                f"gradient chunk {group.position} of process group {group.ranks[:4]}... has slices (elements, owned) "
                f"{layout}, an earlier call had {known}: the bucket layout changed between calls"
            )
        chunk = group.chunks[group.position]
        group.position += 1
        chunk.outputs = output_bucket
        divisor = getattr(self.optimizer, fp32_gradient_average._PENDING, None) or 1.0
        if group.host is not None:
            self._sum_on_host(group, chunk, small_bucket, divisor)
        else:
            self._stage_slices(chunk, small_bucket, output_bucket, divisor)
        chunk.fresh = False

    def _stage_slices(self, chunk, small_bucket, output_bucket, divisor) -> None:
        for index, (buf, output) in enumerate(zip(small_bucket, output_bucket, strict=True)):
            if output is not None:
                output.add_(fp32_gradient_average.to_fp32(self.optimizer, buf))  # divided, as the per-call path
                continue
            if chunk.sums[index] is None:
                chunk.sums[index] = torch.empty(buf.numel(), dtype=torch.float32, pin_memory=self.stager.cuda)
            self._to_host(chunk.sums[index], buf, divisor, chunk.fresh)

    def _sum_on_host(self, group, chunk, small_bucket, divisor) -> None:
        """Every slice, owned or not, in FP32 and divided; summed over this host's members; this rank's segment to
        host memory. A tiny check first, so members that disagree raise together instead of waiting for each other."""
        import torch.distributed as dist

        mine = [_digest(group.ranks), group.position - 1, chunk.total]
        self._agree(mine, group.host, ("process group", "chunk position", "chunk elements"), "the members on this host")
        flats = [buf.reshape(-1) for buf in small_bucket]
        offsets = [0]
        for buf in flats:
            offsets.append(offsets[-1] + buf.numel())
        device = torch.device(self.optimizer.device)
        for window, (start, length, segment) in enumerate(self._windows(chunk.total, group.host_size, self.window)):
            # One window at a time in FP32, divided: GPU memory stays bounded by the window, whatever the slice sizes.
            padded = torch.zeros(segment * group.host_size, dtype=torch.float32, device=device)
            for buf, offset in zip(flats, offsets, strict=False):
                low, high = max(offset, start), min(offset + buf.numel(), start + length)
                if low < high:
                    piece = fp32_gradient_average.to_fp32(self.optimizer, buf[low - offset : high - offset])
                    padded[low - start : high - start].copy_(piece)
            if divisor != 1.0 and getattr(self.optimizer, fp32_gradient_average._PENDING, None) is None:
                padded.div_(divisor)
            if dist.get_backend(group.host) == "nccl":
                summed = torch.empty(segment, dtype=torch.float32, device=device)
                dist.reduce_scatter_tensor(summed, padded, group=group.host)
            else:  # gloo has no reduce-scatter
                dist.all_reduce(padded, group=group.host)
                summed = padded[group.host_rank * segment : (group.host_rank + 1) * segment]
            if chunk.sums[window] is None:
                chunk.sums[window] = torch.empty(segment, dtype=torch.float32, pin_memory=self.stager.cuda)
            self._to_host(chunk.sums[window], summed, 1.0, chunk.fresh)

    def _to_host(self, target: torch.Tensor, source: torch.Tensor, divisor: float, write: bool) -> None:
        for host, start, event, release in self.stager.pieces(source):
            self.adder.submit(target[start : start + host.numel()], host, divisor, write, event, release)

    @staticmethod
    def _windows(total: int, members: int, window: int):
        """(start, length, segment) of the windows a chunk is reduced in: lengths at most ``window`` elements,
        segments a padded 1/``members`` of each."""
        out = []
        for start in range(0, total, window):
            length = min(window, total - start)
            out.append((start, length, -(-length // members)))
        return out

    def _agree(self, mine: list[int], process_group, names: tuple[str, ...], who: str) -> None:
        import torch.distributed as dist

        values = torch.tensor(mine, dtype=torch.int64, device=torch.device(self.optimizer.device))
        extremes = torch.cat([values, -values])
        dist.all_reduce(extremes, op=dist.ReduceOp.MAX, group=process_group)
        count = len(mine)
        differing = [
            f"{name} (this rank {int(own)}, {who} {int(low)} to {int(high)})"
            for name, own, low, high in zip(names, values, -extremes[count:], extremes[:count], strict=True)
            if low != high
        ]
        if differing:
            raise self._error(f"{who} are about to exchange different gradients, they differ in " + "; ".join(differing))

    def independent_gradient_partition_epilogue(self):
        self.in_epilogue = True
        try:
            self._epilogue()
        finally:
            self.in_epilogue = False

    def reduce_ipg_grads(self, comm_dtype=None):
        self._check_order(comm_dtype)
        self._reduce(comm_dtype=comm_dtype)
        if self.in_epilogue:  # the epilogue's reduce is the last of a model call
            self._end_call()

    def _bucketed(self, comm_dtype=None) -> dict[int, list[tuple[int, int, int]]]:
        optimizer = self.optimizer
        dtypes = sorted(optimizer.ipg_buckets, key=str) if comm_dtype is None else [comm_dtype]
        out: dict[int, list[tuple[int, int, int]]] = {}
        for dtype in dtypes:
            for group_index, index, _ in optimizer.ipg_buckets[dtype].params:
                process_group = optimizer.real_dp_process_group[group_index]
                numel = optimizer.bit16_groups[group_index][index].numel()
                out.setdefault(id(process_group), []).append((group_index, index, numel))
        return out

    def _check_order(self, comm_dtype) -> None:
        """Raises before a bucket is reduced unless its parameters continue the first call's sequence for their group:
        sums are kept by position."""
        for key, flushed in self._bucketed(comm_dtype).items():
            group = self.by_process_group[key]
            if not group.sealed:
                group.params.extend(flushed)
            elif group.params[group.bucketed : group.bucketed + len(flushed)] != flushed:
                raise self._error(
                    f"parameters (group, index, elements) {flushed} reached the gradient buckets of process group "
                    f"{group.ranks[:4]}... where earlier calls had "
                    f"{group.params[group.bucketed : group.bucketed + len(flushed)]}: the order changed between calls"
                )
            group.bucketed += len(flushed)

    def _end_call(self) -> None:
        self.in_epilogue = False
        for group in self.groups:
            if group.sealed and (group.bucketed, group.position) != (len(group.params), len(group.chunks)):
                raise self._error(
                    f"this model call reduced {group.bucketed} parameters in {group.position} chunks for process group "
                    f"{group.ranks[:4]}..., earlier calls {len(group.params)} in {len(group.chunks)}"
                )
            group.sealed = group.sealed or group.bucketed > 0
            group.bucketed = group.position = 0
        self.calls += 1
        if self.auto_drain and self.optimizer.is_gradient_accumulation_boundary():
            self.drain()

    # Once per request -----------------------------------------------------------------------------------------------

    def drain(self) -> None:
        """Exchanges the accumulated sums and adds them to the owners' FP32 partitions; every member of every group
        this rank holds must call it at the same point. A no-op with no call since the last drain."""
        if any(group.position or group.bucketed for group in self.groups):
            raise self._error("drain() inside a model call: some gradient buckets of this call are not reduced yet")
        if self.calls == 0:
            return
        arrived = time.time()
        self.adder.wait()
        exchanged = [group for group in self.groups if len(group.ranks) > 1]  # a group of one holds all its slices
        for group in exchanged:
            mine = [self.calls, len(group.chunks), _digest([chunk.total for chunk in group.chunks]), _digest(group.params)]
            self._agree(mine, group.process_group, ("calls", "chunks", "chunk sizes", "parameters"), "the group's members")
        host_bytes = 0
        for group in self.groups:
            for chunk in group.chunks:
                host_bytes += sum(4 * total.numel() for total in chunk.sums if total is not None)
                if group in exchanged and group.host is None:
                    self._drain_slices(group, chunk)
                elif group in exchanged:
                    self._drain_host_summed(group, chunk)
                chunk.fresh, chunk.outputs = True, []  # views of the partition must not outlive step()
        if self.stager.cuda:
            torch.cuda.current_stream().synchronize()  # host-to-device reads done before the sums are written again
        if self.drains == 0:
            logger.info(
                "request gradient accumulation: first drain after %d model calls, %d process groups, %d bytes of host "
                "FP32 sums on this rank",
                self.calls,
                len(self.groups),
                host_bytes,
            )
        logger.info(
            "request gradient accumulation: drain %d at %.3f after %d calls, staging waits %.3f s, drain %.3f s",
            self.drains,
            arrived,
            self.calls,
            self.stager.waited,
            time.time() - arrived,
        )
        self.drains += 1
        self.calls = 0
        self.stager.waited = 0.0

    def _device_copy(self, host: torch.Tensor) -> torch.Tensor:
        return host.to(torch.device(self.optimizer.device), non_blocking=True)

    def _drain_slices(self, group: _Group, chunk: _Chunk) -> None:
        """Window by window: this rank's sums of the slices it does not own, an FP32 all-reduce over the group (an owner
        contributes zeros: its own terms are in its partition), the owner adds the result."""
        import torch.distributed as dist

        offsets = []
        start = 0
        for numel, _ in chunk.layout:
            offsets.append(start)
            start += numel
        for begin, length, _ in self._windows(chunk.total, 1, self.window):
            exchanged = torch.zeros(length, dtype=torch.float32, device=torch.device(self.optimizer.device))
            for index, ((numel, owned), offset) in enumerate(zip(chunk.layout, offsets, strict=True)):
                low, high = max(offset, begin), min(offset + numel, begin + length)
                if owned or low >= high:
                    continue
                exchanged[low - begin : high - begin].copy_(self._device_copy(chunk.sums[index][low - offset : high - offset]))
            dist.all_reduce(exchanged, group=group.process_group)
            self._add_owned(chunk, offsets, begin, exchanged)

    def _drain_host_summed(self, group: _Group, chunk: _Chunk) -> None:
        """Window by window: this rank's segment of its host's sums, an FP32 all-reduce over the members at the same
        position on every host, a gather over the host's members, the owner adds its slices."""
        import torch.distributed as dist

        offsets = []
        start = 0
        for numel, _ in chunk.layout:
            offsets.append(start)
            start += numel
        for window, (begin, length, segment) in enumerate(self._windows(chunk.total, group.host_size, self.window)):
            summed = self._device_copy(chunk.sums[window])
            if group.column is not None:
                dist.all_reduce(summed, group=group.column)
            gathered = [torch.empty_like(summed) for _ in range(group.host_size)]
            dist.all_gather(gathered, summed, group=group.host)
            self._add_owned(chunk, offsets, begin, torch.cat(gathered)[:length])

    @staticmethod
    def _add_owned(chunk: _Chunk, offsets: list[int], begin: int, totals: torch.Tensor) -> None:
        for (numel, owned), offset, output in zip(chunk.layout, offsets, chunk.outputs, strict=True):
            low, high = max(offset, begin), min(offset + numel, begin + totals.numel())
            if owned and low < high:
                output.view(-1)[low - offset : high - offset].add_(totals[low - begin : high - begin])

    def step(self, closure=None):
        pending = sum(len(params) for params in self._bucketed().values())
        if self.calls > 0 or pending > 0 or any(group.position for group in self.groups):
            raise self._error(
                f"step() with gradients of {self.calls} model calls not drained and {pending} parameters still in a "
                "gradient bucket: drain() has not run since the last call (with auto_drain, no call since was a "
                "request's last)"
            )
        return self._step(closure)

    def load_state_dict(self, *args, **kwargs):
        """A restore starts with nothing accumulated: sums of calls before it are dropped, not drained (after a failed
        operation no collective may start). The server restores at engine build or between requests; inside a request
        the FP32 partitions would keep the owners' own terms of the dropped calls, as the per-call path keeps all of
        them: DeepSpeed's ``zero_grad`` clears neither."""
        try:
            self.adder.wait()
        finally:
            self.calls = 0
            for group in self.groups:
                group.position = group.bucketed = 0
                for chunk in group.chunks:
                    chunk.fresh, chunk.outputs = True, []
        return self._load_state_dict(*args, **kwargs)


def log_arrival(optimizer: Any, accumulator: RequestGradientAccumulator | None) -> None:
    """One line on every rank at engine build, with the switch on or off, so a job can show it arrived."""
    import torch.distributed as dist

    groups = list(getattr(optimizer, "real_dp_process_group", []))
    dense = getattr(optimizer, "dp_process_group", None)
    copies = [dist.get_world_size(group=pg) for pg in groups if pg is not dense]
    logger.info(
        "request gradient accumulator: mode=%s auto_drain=%s dense_ranks=%d expert_copies=%d host_bytes=%d",
        "host" if accumulator is not None else "off",
        accumulator.auto_drain if accumulator is not None else False,
        dist.get_world_size(group=dense) if dense is not None else 0,
        max(copies, default=0),
        accumulator.host_bytes if accumulator is not None else 0,
    )


def install(optimizer: Any, auto_drain: bool = True) -> RequestGradientAccumulator:
    """Wraps ``optimizer`` so its gradients are exchanged once per request. Collective over the world: every rank calls
    it once, at engine build, before any model call. Raises when the optimizer is not the ZeRO-2 configuration this
    was written against."""
    import torch.distributed as dist

    def refuse(condition: str) -> ValueError:
        return ValueError(f"{ENV} is set, and exchanging gradients once per request needs {condition}")

    others = [name for name in _EXCLUSIVE if os.environ.get(name, "").strip() not in ("", "1" if "INTERVAL" in name else "")]
    if others:
        raise refuse(f"none of {_EXCLUSIVE} (it replaces them); set: {others}")
    replaced = [name for name in _WRAPPED if name in getattr(optimizer, "__dict__", {})]
    if replaced:
        raise refuse(f"to wrap {_WRAPPED} of an optimizer nobody has wrapped; {replaced} are already replaced")
    if not getattr(optimizer, "partition_gradients", False):
        raise refuse(f"a ZeRO stage 2 optimizer (partition_gradients); got {type(optimizer).__name__}")
    for name, expected in _SIGNATURES.items():
        method = getattr(optimizer, name, None)
        found = tuple(inspect.signature(method).parameters) if method is not None else None
        if found != expected:
            raise refuse(f"{type(optimizer).__name__}.{name}{expected}; this DeepSpeed has {found}")
    missing = [attribute for attribute in _ATTRIBUTES if not hasattr(optimizer, attribute)]
    if missing:
        raise refuse(f"{type(optimizer).__name__} attributes {missing}, which this DeepSpeed does not have")
    if getattr(optimizer, "zenflow", False):
        raise refuse("zero_optimization without zenflow")
    if type(getattr(optimizer, "optimizer", None)).__name__ == "MuonWithAuxAdam":
        raise refuse("an optimizer other than Muon (it copies reduced gradients back to the staging tensor)")
    for attribute, needed in dict(
        overlap_comm=False,
        cpu_offload=False,
        contiguous_gradients=True,
        reduce_scatter=True,
        use_multi_rank_bucket_allreduce=True,
    ).items():
        if getattr(optimizer, attribute) != needed:
            raise refuse(f"zero_optimization {attribute}={needed}; it is {getattr(optimizer, attribute)}")
    for index in range(len(optimizer.bit16_groups)):
        if not optimizer._use_compact_grad_partition_buffer(index):
            raise refuse(
                f"an FP32 gradient partition for parameter group {index} (data_types.grad_accum_dtype fp32 with bf16 "
                "or fp16 parameters)"
            )
    # The averaging divide in FP32, after the conversion, instead of on the bf16 staging tensor.
    if "average_tensor" not in getattr(optimizer, "__dict__", {}):
        fp32_gradient_average.install(optimizer)

    # Hosts of every rank, and every process group any rank holds, so every rank creates the same subgroups in order.
    world = dist.get_world_size()
    hosts: list = [None] * world
    dist.all_gather_object(hosts, _host_name())
    mine = {id(pg): pg for pg in optimizer.real_dp_process_group}
    my_ranks = {key: tuple(dist.get_process_group_ranks(pg)) for key, pg in mine.items()}
    every: list = [None] * world
    dist.all_gather_object(every, sorted(set(my_ranks.values())))
    all_groups = sorted({ranks for per_rank in every for ranks in per_rank})
    host_sets, column_sets = {}, {}
    for ranks in all_groups:
        by_host: dict[str, list[int]] = {}
        for rank in ranks:
            by_host.setdefault(hosts[rank], []).append(rank)
        sizes = {len(members) for members in by_host.values()}
        if len(sizes) != 1 or sizes == {1}:
            continue  # one member per host, or uneven hosts: exchanged slice by slice
        members_per_host = [sorted(members) for _, members in sorted(by_host.items(), key=lambda item: min(item[1]))]
        for members in members_per_host:
            host_sets.setdefault(tuple(members), None)
        if len(members_per_host) > 1:
            for position in range(len(members_per_host[0])):
                column_sets.setdefault(tuple(members[position] for members in members_per_host), None)
    me = dist.get_rank()
    for sets in (host_sets, column_sets):
        for ranks in sorted(sets):
            created = dist.new_group(list(ranks))  # every rank creates every subgroup, in the same order
            sets[ranks] = created if me in ranks else None
    groups = []
    for key, pg in mine.items():
        ranks = my_ranks[key]
        group = _Group(process_group=pg, ranks=ranks)
        host_members = tuple(sorted(rank for rank in ranks if hosts[rank] == hosts[me]))
        if host_members in host_sets and len(host_members) > 1:
            group.host, group.host_size = host_sets[host_members], len(host_members)
            group.host_rank = host_members.index(me)
            column = next((cs for cs in column_sets if me in cs and set(cs) <= set(ranks)), None)
            group.column = column_sets[column] if column is not None else None
        groups.append(group)
    host_bytes = 0
    for index, params in enumerate(optimizer.bit16_groups):
        group = next(g for g in groups if g.process_group is optimizer.real_dp_process_group[index])
        local = sum(param.numel() for param in params)
        own = int(optimizer.partition_size[index])
        host_bytes += 4 * (local // group.host_size if group.host is not None else max(0, local - own))
    accumulator = RequestGradientAccumulator(optimizer, groups, auto_drain)
    accumulator.host_bytes = host_bytes
    logger.info(
        "request gradient accumulation installed: %s=host, %d ranks on %d hosts, %d process groups (%d summed on the "
        "host first), about %d bytes of host FP32 sums on this rank (allocated at the first call), staging %d x %d "
        "bytes, auto_drain=%s",
        ENV,
        world,
        len(set(hosts)),
        len(groups),
        sum(group.host is not None for group in groups),
        host_bytes,
        _STAGING_SLOTS,
        accumulator.stager.slot_bytes,
        auto_drain,
    )
    return accumulator
