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

import os
from collections import Counter
from collections.abc import Callable
from collections.abc import Iterator

import torch
import torch.distributed as dist
import torch.nn as nn

from .expert_placement import _SLOT_ATTR

_PIECE_BYTES = 64 * 1024 * 1024
_STAGES_MODULE = "arctic_platform.model.parallel.stages"
Named = list[tuple[str, torch.Tensor]]


def stage_layout():
    """This rank's ``StageLayout``, or None when the model is not split into stages."""
    try:
        from arctic_platform.model.parallel.stages import current_layout
    except ModuleNotFoundError as exc:
        if exc.name != _STAGES_MODULE:
            raise
        return None
    layout = current_layout()
    return layout if layout is not None and layout.num_stages > 1 else None


def export_master_rank() -> int:
    """The global rank that gathers and converts this rank's layers: 0, or the master of this rank's stage."""
    layout = stage_layout()
    return 0 if layout is None else layout.stage * layout.sp_size


def _tag_virtual_owner_order(by_layer: dict[int, Named]) -> None:
    """Give expert tensors the slot order of the virtual owners: EP rank ``g`` of ``ep`` holds the experts of ranks
    ``g, g + ep, ...`` of the larger expert group it stands for. A slot here is one such rank's block of rows."""
    import deepspeed.utils.groups as ds_groups

    owners = int(os.environ.get("ARCTIC_STAGE_VIRTUAL_OWNERS", "").strip() or 32)
    for name, tensor in (item for tensors in by_layer.values() for item in tensors):
        if getattr(tensor, "allreduce", True) is not False or ".experts." not in name or hasattr(tensor, _SLOT_ATTR):
            continue
        ep = dist.get_world_size(group=ds_groups._get_expert_parallel_group(tensor.group_name))
        hosts = owners // ep
        if owners % ep or tensor.shape[0] % hosts:
            raise ValueError(f"{name}: {tensor.shape[0]} rows on each of {ep} ranks do not split over {owners} owners")
        if hosts > 1:
            setattr(tensor, _SLOT_ATTR, torch.tensor([o % ep * hosts + o // ep for o in range(owners)]))


def _agree_on_units(model: nn.Module, layout, by_layer: dict[int, Named]) -> list[tuple[int, int]]:
    """``(layer index, stage)`` of every export unit in stream order (-1: a stage's tensors outside the layers).
    Raises on every rank when a layer or an end of the model is missing, or a name is held twice."""
    from arctic_platform.model.weight_export import CollectiveWeightExportError

    problem = None
    try:
        _tag_virtual_owner_order(by_layer)
    except ValueError as exc:
        problem = str(exc)
    config = getattr(model, "config", None)
    num_layers = getattr(getattr(config, "text_config", config), "num_hidden_layers", 0)
    held = {index: [name for name, _ in tensors] for index, tensors in by_layer.items()}
    problems, stages = [], []
    for stage in range(layout.num_stages):
        inventory = [(held, max(num_layers, layout.layers.stop), problem)]
        dist.broadcast_object_list(inventory, src=stage * layout.sp_size)
        stages.append(inventory[0])
        if inventory[0][2]:
            problems.append(inventory[0][2])
    units = sorted((index, stage) for stage, (names, _, _) in enumerate(stages) for index in names)
    missing = sorted(set(range(max(count for _, count, _ in stages))) - {index for index, _ in units})
    if missing:
        problems.append(f"no stage holds layers {missing}")
    for end, stage in (("first", 0), ("last", layout.num_stages - 1)):
        if (-1, stage) not in units:
            problems.append(f"the {end} stage holds no tensor outside the layers")
    counts = Counter(name for names, _, _ in stages for tensors in names.values() for name in tensors)
    repeated = sorted(name for name, count in counts.items() if count > 1)
    if repeated:
        problems.append(f"held by more than one stage: {repeated}")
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
