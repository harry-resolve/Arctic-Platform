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

"""Digests of the gradient ZeRO has accumulated, logged after a forward-backward call.

With DeepSpeed ZeRO stage 1 or 2, each backward adds its reduced gradients into this rank's partition of every
optimizer parameter group, and the partition keeps the running sum until the optimizer step. :func:`log_digest` hashes
that sum per group, so two jobs given the same requests can be compared exactly from their logs: equal digests on
every rank and group mean bit-identical accumulated gradients. It only reads: no step, no write to any tensor.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os

import torch

# "1": rank 0 logs one "grad digest" line after every forward-backward call ("all": every rank logs its own).
DIGEST_ENV = "ARCTIC_GRAD_DIGEST"
# Bytes of a partition on the host at a time.
_CHUNK_BYTES = 64 << 20

logger = logging.getLogger(__name__)
# Lines this process has logged: the next line's ``call``.
_CALLS = 0


def _rank() -> int:
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def accumulated_gradient(optimizer, group: int) -> tuple[str | None, list[torch.Tensor]]:
    """Where ZeRO holds this rank's accumulated gradient of a parameter group, and its tensors in partition order.

    ``partition``: the flat buffer each reduction adds into (accumulation dtype other than the parameters').
    ``list``: the tensors staged for the optimizer step at an accumulation boundary, in whatever dtype they have.
    ``host``: the host gradient of the group's master partition, where an offloaded optimizer keeps the sum.
    ``None``: nothing is held (no backward since the last step, or a list-form group before its boundary).
    """
    held = optimizer.averaged_gradients.get(group)
    if held is not None:
        flat = getattr(held, "flat_partition", None)
        return ("partition", [flat]) if flat is not None else ("list", list(held))
    if getattr(optimizer, "cpu_offload", False):
        host = optimizer.single_partition_of_fp32_groups[group].grad
        if host is not None:
            return "host", [host]
    return None, []


def digest(tensors: list[torch.Tensor]) -> dict:
    """SHA-256 of the tensors' raw bytes in order, with their element count, dtype, and L2 norm and largest magnitude
    in float64. Each tensor reaches the host one chunk at a time."""
    sha = hashlib.sha256()
    squares, peak, numel = 0.0, 0.0, 0
    for tensor in tensors:
        flat = tensor.detach().reshape(-1)
        step = max(1, _CHUNK_BYTES // flat.element_size())
        for start in range(0, flat.numel(), step):
            chunk = flat[start : start + step].cpu().contiguous()
            sha.update(chunk.view(torch.uint8).numpy())
            wide = chunk.double()
            squares += float(wide.square().sum())
            peak = max(peak, float(wide.abs().max()))
        numel += flat.numel()
    dtypes = sorted({str(tensor.dtype).removeprefix("torch.") for tensor in tensors})
    return dict(dtype="+".join(dtypes), numel=numel, sha256=sha.hexdigest(), l2=math.sqrt(squares), max_abs=peak)


def log_digest(engine) -> None:
    """Logs one line of per-group digests of the accumulated gradient when :data:`DIGEST_ENV` selects this rank; call
    it after a forward-backward call's backward. ``sha256`` is ``None`` for a group that holds nothing."""
    global _CALLS
    mode = os.environ.get(DIGEST_ENV)
    if mode != "all" and (mode != "1" or _rank() != 0):
        return
    optimizer = engine.optimizer
    # Reductions may add into the partition on another stream, and host copies may be in flight.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    groups = []
    for index, group in enumerate(optimizer.optimizer.param_groups):
        source, tensors = accumulated_gradient(optimizer, index)
        described = dict(group=index, name=group.get("name"), moe=bool(group.get("moe")), source=source)
        groups.append({**described, **(digest(tensors) if source else dict(sha256=None))})
    line = dict(call=_CALLS, rank=_rank(), groups=groups)
    _CALLS += 1
    logger.info("grad digest: %s", json.dumps(line, separators=(",", ":")))
