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
"""Full-weight export of a model whose layers are split over the stages of a pipeline (``parallel/stages.py``).

The first rank of each stage of pipeline 0 is that stage's master. It gathers and converts the stage's layers as rank 0
does for a whole model, then sends them to rank 0, which yields the whole model's stream: the tensors outside the layers
in stage order, then the layers ascending. One export unit (those tensors of one stage, or one layer) is in flight at a
time. Every rank of the job walks the same units, and reads each unit's header from its master before any payload moves,
so a failure the masters can see raises on every rank instead of leaving some in a collective.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator

import torch
import torch.distributed as dist
import torch.nn as nn


_PIECE_BYTES = 64 * 1024 * 1024
Named = list[tuple[str, torch.Tensor]]


def stage_layout():
    """This rank's ``StageLayout``, or None when the model is not split into stages."""
    from arctic_platform.model.parallel.stages import current_layout

    return current_layout()


def export_master_rank() -> int:
    """The global rank that gathers and converts this rank's layers: 0, or the master of this rank's stage."""
    layout = stage_layout()
    return 0 if layout is None else layout.stage * layout.sp_size


def _agree_on_units(model: nn.Module, layout, by_layer: dict[int, Named]) -> list[tuple[int, int]]:
    """``(layer index, stage)`` of every export unit in stream order (-1: a stage's tensors outside the layers).
    Raises on every rank unless each stage holds exactly its part of the model, listed alike on all its ranks."""
    from arctic_platform.model.weight_export import CollectiveWeightExportError

    rank, master = dist.get_rank(), export_master_rank()
    held = {index: [name for name, _ in tensors] for index, tensors in by_layer.items()}
    problems, stages = [], []
    for stage in range(layout.num_stages):
        inventory = [(held, layout.layers)]
        dist.broadcast_object_list(inventory, src=stage * layout.sp_size)
        names, layers = inventory[0]
        stages.append(names)
        if stray := sorted(index for index in names if index >= 0 and index not in layers):
            problems.append(f"stage {stage} holds layers {stray} outside its cut")
        ends = {name for name, owner in model._stage_of_end_tensor.items() if owner == stage}
        if lacking := sorted(ends.difference(names.get(-1, ()))):
            problems.append(f"stage {stage} lacks {lacking}")
        if stray := sorted(set(names.get(-1, ())) - ends):
            problems.append(f"stage {stage} holds {stray} outside its cut")
    units = sorted((index, stage) for stage, names in enumerate(stages) for index in names)
    missing = sorted(set(range(model.config.text_config.num_hidden_layers)) - {index for index, _ in units})
    if missing:
        problems.append(f"no stage holds layers {missing}")
    # The gathers match tensors by position, so the ranks of a stage must list the same names in the same order.
    differs: list[str | None] = [None] * dist.get_world_size()
    same = held == stages[layout.stage]
    dist.all_gather_object(differs, None if same else f"rank {rank} lists other tensors than rank {master}")
    problems.extend(filter(None, differs))
    if problems:
        raise CollectiveWeightExportError("staged weight export: " + "; ".join(problems))
    return units


def _wire_device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else torch.device("cpu")


def _pieces(tensor: torch.Tensor) -> tuple[torch.Tensor, ...]:
    # As bytes: NCCL has no type for some export dtypes.
    return tensor.reshape(-1).view(torch.uint8).split(_PIECE_BYTES) if tensor.numel() else ()


def _send(tensor: torch.Tensor) -> None:
    from arctic_platform.model.weight_export import wait_for_export_collective

    device = _wire_device()
    for piece in _pieces(tensor.detach().contiguous()):
        piece = piece.to(device)
        dist.send(piece, dst=0)
        wait_for_export_collective(piece)


def _receive(shape: tuple[int, ...], dtype: torch.dtype, device_type: str, src: int) -> torch.Tensor:
    wire = _wire_device()
    tensor = torch.empty(shape, dtype=dtype, device=device_type)
    for piece in _pieces(tensor):
        buffer = piece if piece.device == wire else torch.empty_like(piece, device=wire)
        dist.recv(buffer, src=src)
        if buffer is not piece:
            piece.copy_(buffer)
    return tensor


def iter_staged_export(
    model: nn.Module, layout, by_layer: dict[int, Named], export_layer: Callable[[int, Named], Iterator]
) -> Iterator[tuple[str, torch.Tensor]]:
    """The whole model's stream on rank 0, nothing elsewhere; every rank of the job drains it. ``export_layer`` yields
    one unit's converted tensors on ``export_master_rank()`` and joins its gathers on the other ranks."""
    from arctic_platform.model.weight_export import CollectiveWeightExportError
    from arctic_platform.model.weight_export import materialized_parameters

    rank = dist.get_rank()
    seen: set[str] = set()
    for index, stage in _agree_on_units(model, layout, by_layer):
        master = stage * layout.sp_size
        tensors = by_layer[index] if stage == layout.stage else []
        with materialized_parameters(model, [tensor for _, tensor in tensors]):
            state: dict[str, torch.Tensor] = {}
            cause = None
            try:
                if stage == layout.stage:
                    state.update(export_layer(index, tensors))
            except Exception as exc:
                if rank != master:
                    raise
                cause = exc
            entries = [(name, tuple(tensor.shape), tensor.dtype, tensor.device.type) for name, tensor in state.items()]
            header = [(entries, cause and f"{type(cause).__name__}: {cause}")]
            dist.broadcast_object_list(header, src=master)
            entries, failure = header[0]
            repeated = sorted(seen.intersection(name for name, *_ in entries))
            if failure or repeated:
                failure = failure or f"exported twice: {repeated}"
                raise CollectiveWeightExportError(
                    f"staged weight export: stage {stage}, layer {index}: {failure}"
                ) from cause
            seen.update(name for name, *_ in entries)
            if rank == master != 0:
                while state:
                    _send(state.pop(next(iter(state))))
            elif rank == 0:
                for name, *spec in entries:
                    yield name, state.pop(name) if master == 0 else _receive(*spec, src=master)
