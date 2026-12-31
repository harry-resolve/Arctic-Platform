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
"""Run the packs of one request through a model split into stages, one forward and one backward at a time.

Every rank holds the layers of one stage. Stage ``s`` of ``n`` starts ``n - s`` packs, then alternates the backward of
its oldest pack with the forward of the next one, then runs the backwards that are left. The last stage runs forward,
loss and backward of each pack in turn. All stages visit the packs in the same order and run one ``engine.backward``
per pack, so a parameter sees the same sequence of gradients as without stages.

Two tensors cross a boundary for each pack: the lower stage's ``stage_output`` upwards and its gradient downwards, both
in the output's own dtype, which is also the dtype autograd gives the gradient. Sends are asynchronous; the schedule
needs that, because neighbouring stages may send to each other at the same time. For the same reason each rank pair has
one process group per direction.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from arctic_platform.model.parallel.stages import StageLayout

_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)
_HEADER_SIZE = 8
_POLL_SECONDS = 0.0005
_FAILURE_CHECK_SECONDS = 1.0

_groups: dict[tuple[int, int], Any] = {}  # (source rank, destination rank) -> 2-rank group
_runs = 0
_failure: str | None = None


@dataclass
class StageCall:
    """One pack. Every stage gets the same calls in the same order."""

    index: int
    boundary: bool  # the last backward before the optimizer step
    padding: bool  # repeats a pack to keep ranks in step; its loss is scaled by zero, and it runs like any other
    forward_kwargs: Callable[[], dict]  # called when the forward starts; the result is held until the backward ends
    loss: Callable[[Any], torch.Tensor] | None  # last stage: the scaled loss from the model's outputs


def stage_operations(num_stages: int, stage: int, num_calls: int) -> list[tuple[str, int]]:
    """The ``("forward" | "backward", position)`` sequence of one stage. At most ``num_stages - stage`` packs are
    between their forward and their backward."""
    ahead = num_stages - stage
    operations = [("forward", i) for i in range(min(ahead, num_calls))]
    for i in range(num_calls):
        operations.append(("backward", i))
        if i + ahead < num_calls:
            operations.append(("forward", i + ahead))
    return operations


class _ReturnGradient(torch.autograd.Function):
    """A scalar whose backward hands ``received[0]`` to ``output`` unchanged.

    ``engine.backward`` may multiply the scalar by a loss scale. The incoming gradient is ignored, because the last
    stage's loss already carried that scale into the received gradient. ``(output * gradient).sum()`` would apply it
    twice and would also keep ``output`` alive.
    """

    @staticmethod
    def forward(ctx, output, received):
        ctx.received = received
        return output.new_zeros((), dtype=torch.float32)

    @staticmethod
    def backward(ctx, _scale):
        return ctx.received.pop(), None


class _PeerFailed(RuntimeError):
    """Another rank reported a failure, so there is nothing to report again."""


class _Transfer:
    """A send or receive in flight. Holds the tensor until the transfer is complete."""

    def __init__(self, work, tensor: torch.Tensor):
        self.work = work
        self.tensor = tensor
        self._error: BaseException | None = None
        self._waiter = None
        if tensor.device.type == "cpu":  # gloo reports completion only through wait()
            self._waiter = threading.Thread(target=self._wait, daemon=True)
            self._waiter.start()

    def _wait(self) -> None:
        try:
            self.work.wait()
        except BaseException as error:
            self._error = error

    def done(self) -> bool:
        if self._waiter is None:
            if not self.work.is_completed():
                return False
            self.work.wait()  # raises the transfer's error, if any
            return True
        if self._waiter.is_alive():
            return False
        if self._error is not None:
            raise self._error
        return True


@dataclass
class _Pack:
    """What a stage keeps between a pack's forward and its backward."""

    kwargs: dict
    stage_input: torch.Tensor | None  # leaf; its .grad goes to the previous stage
    loss: torch.Tensor
    received: list  # the gradient for _ReturnGradient
    output_shape: torch.Size | None
    output_dtype: torch.dtype | None


def _pair_groups(layout: StageLayout) -> dict[tuple[int, int], Any]:
    """One group per boundary, rank pair and direction.

    All ranks create all groups in the same order: with a device bound to the default group, ``new_group`` splits the
    world communicator, which is collective over the world.
    """
    if not _groups:
        sp, stages = layout.sp_size, layout.num_stages
        for low in range(layout.num_pipelines * stages * sp):
            if low // sp % stages == stages - 1:
                continue
            for pair in ((low, low + sp), (low + sp, low)):
                _groups[pair] = dist.new_group(sorted(pair))
    rank = dist.get_rank()
    for neighbour in (layout.prev_rank, layout.next_rank):
        if neighbour is not None and (rank, neighbour) not in _groups:
            raise RuntimeError(f"rank {rank} has no process group with its neighbour stage's rank {neighbour}")
    return _groups


class _Runner:
    def __init__(self, engine, calls: list[StageCall], layout: StageLayout, run: int):
        self.engine = engine
        self.calls = calls
        self.layout = layout
        self.is_last = layout.stage == layout.num_stages - 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.groups = _pair_groups(layout) if layout.num_stages > 1 else {}
        self.store = dist.distributed_c10d._get_default_store() if self.groups else None
        self.failure_key = f"stage_schedule/{run}/failure"
        self.packs: dict[int, _Pack] = {}
        self.sends: list[_Transfer] = []
        self.input_spec: tuple[torch.dtype, list[int]] | None = None
        self.output_spec: tuple[torch.dtype, list[int]] | None = None

    # --- transfers ---

    def _wait(self, transfer: _Transfer) -> torch.Tensor:
        """Wait for a transfer, but raise when another rank has reported a failure."""
        next_check = time.monotonic() + _FAILURE_CHECK_SECONDS
        while not transfer.done():
            if time.monotonic() >= next_check:
                if self.store.check([self.failure_key]):
                    raise _PeerFailed(self.store.get(self.failure_key).decode())
                next_check = time.monotonic() + _FAILURE_CHECK_SECONDS
            time.sleep(_POLL_SECONDS)
        return transfer.tensor

    def _send(self, tensor: torch.Tensor, peer: int) -> None:
        self.sends = [send for send in self.sends if not send.done()]
        tensor = tensor.detach().contiguous()
        self.sends.append(_Transfer(dist.isend(tensor, peer, group=self.groups[self.rank, peer]), tensor))

    def _receive(self, shape, dtype: torch.dtype, peer: int) -> torch.Tensor:
        tensor = torch.empty(tuple(shape), dtype=dtype, device=self.engine.device)
        return self._wait(_Transfer(dist.irecv(tensor, peer, group=self.groups[peer, self.rank]), tensor))

    def _send_output(self, output: torch.Tensor, input_ids: torch.Tensor) -> None:
        """Send the streams. The first pack also announces what the receiver cannot derive from its own rows."""
        spec = (output.dtype, list(output.shape[2:]))
        if self.output_spec is None:
            header = [len(self.calls), _DTYPES.index(output.dtype), len(spec[1]), *spec[1]]
            header += [0] * (_HEADER_SIZE - len(header))
            self._send(torch.tensor(header, dtype=torch.int64, device=self.engine.device), self.layout.next_rank)
            self.output_spec = spec
        if spec != self.output_spec or output.shape[:2] != input_ids.shape[:2]:
            raise RuntimeError(
                f"stage_output is {output.dtype} {tuple(output.shape)}; the next stage expects "
                f"{self.output_spec[0]} {(*input_ids.shape[:2], *self.output_spec[1])}"
            )
        self._send(output, self.layout.next_rank)

    def _receive_input(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.input_spec is None:
            header = self._receive((_HEADER_SIZE,), torch.int64, self.layout.prev_rank).tolist()
            if header[0] != len(self.calls):
                raise RuntimeError(f"the previous stage runs {header[0]} calls, this stage {len(self.calls)}")
            self.input_spec = (_DTYPES[header[1]], header[3 : 3 + header[2]])
        dtype, trailing = self.input_spec
        return self._receive((*input_ids.shape[:2], *trailing), dtype, self.layout.prev_rank).requires_grad_()

    # --- operations ---

    def forward(self, position: int) -> None:
        call = self.calls[position]
        kwargs = call.forward_kwargs()
        stage_input = None
        if self.layout.stage > 0:
            stage_input = self._receive_input(kwargs["input_ids"])
            outputs = self.engine(**kwargs, stage_input=stage_input)
        else:
            outputs = self.engine(**kwargs)
        if self.is_last:
            self.packs[position] = _Pack(kwargs, stage_input, call.loss(outputs), [], None, None)
            return
        output = outputs["stage_output"] if isinstance(outputs, dict) else outputs.stage_output
        received: list = []
        start = _ReturnGradient.apply(output, received)
        self.packs[position] = _Pack(kwargs, stage_input, start, received, output.shape, output.dtype)
        self._send_output(output, kwargs["input_ids"])

    def backward(self, position: int) -> None:
        pack = self.packs[position]
        if not self.is_last:
            pack.received.append(self._receive(pack.output_shape, pack.output_dtype, self.layout.next_rank))
        self.engine.set_gradient_accumulation_boundary(self.calls[position].boundary)
        # The loss is already scaled: DeepSpeed must not divide by the accumulation steps.
        self.engine.backward(pack.loss, scale_wrt_gas=False)
        if pack.stage_input is not None:
            if pack.stage_input.grad is None:
                raise RuntimeError("the backward gave the received streams no gradient")
            self._send(pack.stage_input.grad, self.layout.prev_rank)
        del self.packs[position]

    def run(self) -> None:
        operation, position = "start", 0
        try:
            for operation, position in stage_operations(self.layout.num_stages, self.layout.stage, len(self.calls)):
                getattr(self, operation)(position)
            operation = "last sends after"
            for send in self.sends:
                self._wait(send)
        except Exception as error:
            index = self.calls[position].index if self.calls else None
            where = f"{operation} of call {index}, stage {self.layout.stage}, rank {self.rank}"
            if isinstance(error, _PeerFailed):
                message = f"stage schedule stopped in {where}, because another rank failed: {error}"
            else:
                message = f"stage schedule failed in {where}: {type(error).__name__}: {error}"
                if self.store is not None and not self.store.check([self.failure_key]):
                    self.store.set(self.failure_key, message)
            raise RuntimeError(message) from error


def run_stage_schedule(engine, calls: list[StageCall], layout: StageLayout) -> None:
    """Forward and backward of all ``calls`` through the stages. Every rank calls this with the same calls.

    An error on one rank is published, and ranks waiting for a neighbour stage raise it too. Ranks blocked inside a
    collective of their own stage are not reached; the collective's timeout ends those. Transfers may be left half
    done by an error, so later schedules are refused.
    """
    global _runs, _failure
    if _failure is not None:
        raise RuntimeError(f"an earlier stage schedule failed, and its transfers cannot be resumed: {_failure}")
    _runs += 1
    try:
        _Runner(engine, calls, layout, _runs).run()
    except Exception as error:
        if layout.num_stages > 1:
            _failure = str(error)
        raise
