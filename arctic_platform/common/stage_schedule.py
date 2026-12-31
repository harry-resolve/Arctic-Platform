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

Every rank holds the layers of one stage. Stage ``s`` of ``n`` starts ``n - 1 - s`` packs, then alternates the forward
of the next pack with the backward of its oldest one, then runs the backwards that are left. All stages visit the packs
in the same order and run one ``engine.backward`` per pack, so a parameter sees the same sequence of gradients as
without stages.

Two tensors cross a boundary for each pack: the lower stage's ``stage_output`` upwards and its gradient downwards, both
in the output's own dtype, which is also the dtype autograd gives the gradient. After a forward a stage sends the
output and receives an older pack's gradient in one paired exchange; after a backward it sends a gradient and receives
the next pack's input in one. It waits for the whole exchange before it computes again. The exchanges of two
neighbours match one to one, so no send has to be buffered and one 2-rank group per neighbour pair is enough.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

import torch
import torch.distributed as dist

from arctic_platform.debug import phase_timer

if TYPE_CHECKING:
    from arctic_platform.model.parallel.stages import StageLayout

_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)
_HEADER_SIZE = 8
_POLL_SECONDS = 0.0005
_FAILURE_CHECK_SECONDS = 1.0

_groups: dict[tuple[int, int], Any] = {}  # (lower rank, higher rank) -> 2-rank group
_runs = 0
_failure: str | None = None


@dataclass
class StageCall:
    """One pack. Every stage gets the same calls in the same order.

    ``forward_kwargs`` is called once, and this call's forward is the next computation after it: no other call's
    forward or backward runs in between. State that a forward reads, such as the flag that keeps padding out of the
    expert counts, can therefore be set there. Its result is held until the call's backward ends.
    """

    index: int
    boundary: bool  # the last backward before the optimizer step
    padding: bool  # repeats a pack to keep ranks in step; its loss is scaled by zero, and it runs like any other
    forward_kwargs: Callable[[], dict]
    loss: Callable[[Any], torch.Tensor] | None  # last stage: takes the model's outputs, returns the scaled loss
    completed: Callable[[], None] | None = None  # called after the call's backward


def stage_steps(num_stages: int, stage: int, num_calls: int) -> list[tuple]:
    """One stage's sequence of ``("forward", i)``, ``("backward", i)`` and ``(side, send, receive)`` steps.

    ``side`` is ``"previous"`` (receives the input of pack ``receive``, sends the gradient of pack ``send``) or
    ``"next"`` (sends the output of pack ``send``, receives the gradient of pack ``receive``); ``None`` leaves that
    half out. At most ``num_stages - stage`` packs are between their forward and their backward.
    """
    ahead = min(num_calls, num_stages - 1 - stage)
    steps: list[tuple] = []

    def exchange(side: str, send: int | None = None, receive: int | None = None) -> None:
        if stage != (0 if side == "previous" else num_stages - 1) and (send, receive) != (None, None):
            steps.append((side, send, receive))

    for i in range(ahead):
        exchange("previous", receive=i)
        steps.append(("forward", i))
        exchange("next", send=i)
    if num_calls > ahead:
        exchange("previous", receive=ahead)
    for i in range(ahead, num_calls):
        steps.append(("forward", i))
        exchange("next", send=i, receive=i - ahead)
        steps.append(("backward", i - ahead))
        exchange("previous", send=i - ahead, receive=i + 1 if i + 1 < num_calls else None)
    for i in range(num_calls - ahead, num_calls):
        exchange("next", receive=i)
        steps.append(("backward", i))
        exchange("previous", send=i)
    return steps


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


class _Works:
    """Transfers in flight. ``done`` raises a transfer's error."""

    def __init__(self, works: list, device: torch.device):
        self.works = works
        self._error: BaseException | None = None
        self._waiter = None
        if device.type == "cpu":  # gloo reports completion only through wait()
            self._waiter = threading.Thread(target=self._wait, daemon=True)
            self._waiter.start()

    def _wait(self) -> None:
        try:
            for work in self.works:
                work.wait()
        except BaseException as error:
            self._error = error

    def done(self) -> bool:
        if self._waiter is None:
            if not all(work.is_completed() for work in self.works):
                return False
            for work in self.works:
                work.wait()  # orders the current stream after the transfer
            return True
        if self._waiter.is_alive():
            return False
        if self._error is not None:
            raise self._error
        return True


@dataclass
class _Pack:
    """What a stage keeps of a pack from the receive of its input to the send of its gradient."""

    kwargs: dict | None
    stage_input: torch.Tensor | None = None  # leaf; its .grad goes to the previous stage
    stage_output: torch.Tensor | None = None  # until it is sent
    output_like: tuple[torch.Size, torch.dtype] | None = None
    received: list = field(default_factory=list)  # the gradient for _ReturnGradient
    loss: torch.Tensor | None = None


def _pair_groups(layout: StageLayout) -> dict[tuple[int, int], Any]:
    """One group per pair of ranks in neighbouring stages.

    All ranks create all groups in the same order: with a device bound to the default group, ``new_group`` splits the
    world communicator, which is collective over the world.
    """
    if not _groups:
        sp, stages = layout.sp_size, layout.num_stages
        for low in range(layout.num_pipelines * stages * sp):
            if low // sp % stages != stages - 1:
                _groups[low, low + sp] = dist.new_group([low, low + sp])
    rank = dist.get_rank()
    for neighbour in (layout.prev_rank, layout.next_rank):
        if neighbour is not None and (min(rank, neighbour), max(rank, neighbour)) not in _groups:
            raise RuntimeError(f"rank {rank} has no process group with its neighbour stage's rank {neighbour}")
    return _groups


def _refuse_unsupported(engine) -> None:
    """Raise for what keeps the state of one forward at a time. Each would mix packs up or fail much later."""
    from arctic_platform.debug import training
    from arctic_platform.model.implementations.gpu.activation_offload import _MANAGER_ATTR

    if not torch.is_grad_enabled() or not engine.module.training:
        raise NotImplementedError("stages do not support forward-only passes: every call runs its backward")
    if any(getattr(getattr(module, _MANAGER_ATTR, None), "enabled", False) for module in engine.module.modules()):
        raise NotImplementedError("stages do not support activation offload: each forward drops the offloaded tensors")
    if any(getattr(module, "combine_replay", None) is not None for module in engine.module.modules()):
        from arctic_platform.model.implementations.moe.distributed.combine_replay import require_checkpoint_frames

        require_checkpoint_frames()
    if training.active() is not None:
        raise NotImplementedError("stages do not support the router-replay trace: it records one open call")
    if os.environ.get(phase_timer.PROFILE_ENV) and os.environ.get(phase_timer.PROFILE_DETAIL_ENV) == "1":
        raise NotImplementedError(
            f"stages do not support {phase_timer.PROFILE_DETAIL_ENV}: it times a forward and its own backward"
        )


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
        self.input_spec: tuple[torch.dtype, list[int]] | None = None
        self.output_spec: tuple[torch.dtype, list[int]] | None = None

    # --- transfers ---

    def _exchange(self, peer: int, send: torch.Tensor | None, receive: torch.Tensor | None) -> None:
        """One paired exchange. Returns when it is complete; raises when another rank has reported a failure."""
        group = self.groups[min(self.rank, peer), max(self.rank, peer)]
        operations = []
        if send is not None:
            send = send.detach().contiguous()
            operations.append(dist.P2POp(dist.isend, send, peer, group=group))
        if receive is not None:
            operations.append(dist.P2POp(dist.irecv, receive, peer, group=group))
        works = _Works(dist.batch_isend_irecv(operations), operations[0].tensor.device)
        next_check = time.monotonic() + _FAILURE_CHECK_SECONDS
        while not works.done():
            if time.monotonic() >= next_check:
                if self.store.check([self.failure_key]):
                    raise _PeerFailed(self.store.get(self.failure_key).decode())
                next_check = time.monotonic() + _FAILURE_CHECK_SECONDS
            time.sleep(_POLL_SECONDS)

    def _empty(self, shape, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty(tuple(shape), dtype=dtype, device=self.engine.device)

    def _check_output(self, pack: _Pack) -> None:
        """The first pack announces to the next stage what that stage cannot derive from its own rows."""
        output, rows = pack.stage_output, pack.kwargs["input_ids"].shape[:2]
        spec = (output.dtype, list(output.shape[2:]))
        if self.output_spec is None:
            header = [len(self.calls), _DTYPES.index(output.dtype), len(spec[1]), *spec[1]]
            header += [0] * (_HEADER_SIZE - len(header))
            header = torch.tensor(header, dtype=torch.int64, device=self.engine.device)
            self._exchange(self.layout.next_rank, header, None)
            self.output_spec = spec
        if spec != self.output_spec or output.shape[:2] != rows:
            raise RuntimeError(
                f"stage_output is {output.dtype} {tuple(output.shape)}; the next stage expects "
                f"{self.output_spec[0]} {(*rows, *self.output_spec[1])}"
            )

    def _read_header(self) -> None:
        header = self._empty((_HEADER_SIZE,), torch.int64)
        self._exchange(self.layout.prev_rank, None, header)
        header = header.tolist()
        if header[0] != len(self.calls):
            raise RuntimeError(f"the previous stage runs {header[0]} calls, this stage {len(self.calls)}")
        self.input_spec = (_DTYPES[header[1]], header[3 : 3 + header[2]])

    # --- steps ---

    def previous(self, send: int | None, receive: int | None) -> None:
        gradient = stage_input = None
        if send is not None:
            gradient = self.packs.pop(send).stage_input.grad
            if gradient is None:
                raise RuntimeError(f"the backward of call {self.calls[send].index} gave its input no gradient")
        if receive is not None:
            if self.input_spec is None:
                self._read_header()
            pack = self._start(receive)
            dtype, trailing = self.input_spec
            stage_input = self._empty((*pack.kwargs["input_ids"].shape[:2], *trailing), dtype)
        self._exchange(self.layout.prev_rank, gradient, stage_input)
        if receive is not None:
            pack.stage_input = stage_input.requires_grad_()

    def next(self, send: int | None, receive: int | None) -> None:
        output = gradient = None
        if send is not None:
            pack = self.packs[send]
            self._check_output(pack)
            output, pack.stage_output = pack.stage_output, None
        if receive is not None:
            gradient = self._empty(*self.packs[receive].output_like)
        self._exchange(self.layout.next_rank, output, gradient)
        if receive is not None:
            self.packs[receive].received.append(gradient)

    def _start(self, position: int) -> _Pack:
        self.packs[position] = _Pack(self.calls[position].forward_kwargs())
        return self.packs[position]

    def forward(self, position: int) -> None:
        if self.layout.stage == 0:
            pack = self._start(position)
            outputs = self.engine(**pack.kwargs)
        else:
            pack = self.packs[position]
            outputs = self.engine(**pack.kwargs, stage_input=pack.stage_input)
        if self.is_last:
            with phase_timer.phase("loss"):
                pack.loss = self.calls[position].loss(outputs)
            return
        output = outputs["stage_output"] if isinstance(outputs, dict) else outputs.stage_output
        pack.stage_output, pack.output_like = output, (output.shape, output.dtype)
        pack.loss = _ReturnGradient.apply(output, pack.received)

    def backward(self, position: int) -> None:
        pack = self.packs[position]
        # DeepSpeed clears this at every forward. Here a backward can follow another pack's backward directly.
        clear = getattr(self.engine.optimizer, "clear_backward_seen_flag", None)
        if clear is not None:
            clear()
        self.engine.set_gradient_accumulation_boundary(self.calls[position].boundary)
        # The loss is already scaled: DeepSpeed must not divide by the accumulation steps.
        self.engine.backward(pack.loss, scale_wrt_gas=False)
        pack.kwargs = pack.loss = None
        if self.calls[position].completed is not None:
            self.calls[position].completed()
        if self.layout.stage == 0:
            del self.packs[position]

    @phase_timer.aborts_call
    def run(self) -> None:
        """With phase timers on, a line covers one forward and the backward that follows it, of an older pack."""
        previous_kind = None
        step: tuple = ("start",)
        try:
            for step in stage_steps(self.layout.num_stages, self.layout.stage, len(self.calls)):
                kind, *arguments = step
                if kind == "forward" or (kind, previous_kind) == ("backward", "backward"):
                    phase_timer.begin_call(self.engine)
                if kind in ("forward", "backward"):
                    previous_kind = kind
                with phase_timer.phase({"forward": "fwd", "backward": "bwd"}.get(kind, "transfer")):
                    getattr(self, kind)(*arguments)
            phase_timer.end_call()
        except Exception as error:
            raise RuntimeError(self._report(step, error)) from error

    def _report(self, step: tuple, error: Exception) -> str:
        """Describe the failure, and publish it unless it came from another rank."""
        kind, *positions = step
        names = " and ".join(str(self.calls[position].index) for position in positions if position is not None)
        what = kind if kind in ("forward", "backward", "start") else f"exchange with the {kind} stage"
        where = f"{what} of call {names}, stage {self.layout.stage}, rank {self.rank}"
        if isinstance(error, _PeerFailed):
            return f"stage schedule stopped in {where}, because another rank failed: {error}"
        message = f"stage schedule failed in {where}: {type(error).__name__}: {error}"
        if self.store is not None and not self.store.check([self.failure_key]):
            self.store.set(self.failure_key, message)
        return message


def run_stage_schedule(engine, calls: list[StageCall], layout: StageLayout) -> None:
    """Forward and backward of all ``calls`` through the stages. Every rank calls this with the same calls.

    Returns after this rank's last backward and the send of its gradient, without another collective: a caller that
    accumulates gradients over the request drains them next.

    An error is raised here, so a caller cleans up around this call. It is also published, and ranks waiting for a
    neighbour stage raise it too. Ranks blocked inside a collective of their own stage are not reached; the
    collective's timeout ends those. Transfers may be left half done by an error, so later schedules are refused.
    """
    global _runs, _failure
    if _failure is not None:
        raise RuntimeError(f"an earlier stage schedule failed, and its transfers cannot be resumed: {_failure}")
    _refuse_unsupported(engine)
    _runs += 1
    try:
        _Runner(engine, calls, layout, _runs).run()
    except Exception as error:
        if layout.num_stages > 1:
            _failure = str(error)
        raise
