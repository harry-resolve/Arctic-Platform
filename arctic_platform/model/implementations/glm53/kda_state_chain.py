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

"""Opt-in sequence parallelism for GLM-5.3 linear attention (KDA) that moves the recurrent state, not the tokens.

The default exchanges Q, K, V, decay and output so that each GPU runs a few heads over the whole packed line. With
``ARCTIC_GLM53_KDA_STATE_CHAIN=1`` every GPU runs all heads over its own slice. A row that crosses a slice edge hands
its FP32 state ``[1, heads, K, V]`` to the next GPU, and the backward hands the state's FP32 gradient back.

* The kernel works in 64-token chunks counted from a row's first token. A GPU therefore also runs the up to 63 tokens
  behind its slice that complete its last chunk, and returns their outputs.
* Only the state recurrence waits for another GPU. The work inside chunks runs on every GPU at once.
* A row that starts inside a slice runs before that GPU waits for the row that enters it.
* A checkpoint recompute reuses the state its forward received, so it does not repeat the chain.
* Every GPU builds the same autograd nodes for every row layout.

Not bit-identical to the default: ``conv1d``'s weight and bias gradients. Each GPU sums its own tokens and rounds to the
parameter's dtype, as for every other dense weight; by default one GPU sums a head's whole line.
"""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.distributed as dist

from arctic_platform.model.implementations.gpu.sp.gated_delta_net import _fallback_depthwise_causal_convolution

STATE_CHAIN_ENV = "ARCTIC_GLM53_KDA_STATE_CHAIN"
CHUNK = 64
_HALO = 3  # previous inputs one output of the width-4 convolution reads


def state_chain_enabled() -> bool:
    value = os.environ.get(STATE_CHAIN_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{STATE_CHAIN_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


@functools.cache
def _kernels() -> SimpleNamespace:
    """The stages of ``fla.ops.kda.chunk_kda``, which offers no hook between its state recurrence and the rest."""
    from fla.modules.l2norm import l2norm_bwd
    from fla.modules.l2norm import l2norm_fwd
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
    from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd_dAv
    from fla.ops.kda.chunk_bwd import chunk_kda_bwd_wy_dqkg_fused
    from fla.ops.kda.chunk_intra import chunk_kda_bwd_intra
    from fla.ops.kda.chunk_intra import chunk_kda_fwd_intra
    from fla.ops.kda.wy_fast import recompute_w_u_fwd
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2
    from fla.ops.utils.index import prepare_chunk_indices

    return SimpleNamespace(
        l2norm_bwd=l2norm_bwd,
        l2norm_fwd=l2norm_fwd,
        chunk_gated_delta_rule_bwd_dhu=chunk_gated_delta_rule_bwd_dhu,
        chunk_gated_delta_rule_fwd_h=chunk_gated_delta_rule_fwd_h,
        chunk_gla_fwd_o_gk=chunk_gla_fwd_o_gk,
        chunk_kda_bwd_dAv=chunk_kda_bwd_dAv,
        chunk_kda_bwd_wy_dqkg_fused=chunk_kda_bwd_wy_dqkg_fused,
        chunk_kda_bwd_intra=chunk_kda_bwd_intra,
        chunk_kda_fwd_intra=chunk_kda_fwd_intra,
        recompute_w_u_fwd=recompute_w_u_fwd,
        chunk_local_cumsum=chunk_local_cumsum,
        RCP_LN2=RCP_LN2,
        prepare_chunk_indices=prepare_chunk_indices,
    )


@dataclass(frozen=True)
class _Part:
    """Consecutive rows one state kernel call runs: ``tokens`` and ``chunks`` of the GPU's range."""

    tokens: slice
    chunks: slice
    boundaries: torch.Tensor
    enters: bool  # the first row's state comes from the previous GPU
    leaves: bool  # the last row's state goes to the next GPU


@dataclass(frozen=True)
class Slice:
    """What one GPU runs of a packed line: its slice without the first ``lead`` tokens, plus ``borrowed`` tokens."""

    group: object
    rank: int
    world: int
    lead: int
    borrowed: int
    boundaries: torch.Tensor
    parts: tuple[_Part, ...]  # in token order: the entering row alone when other rows follow it
    convolution: torch.Tensor  # row boundaries of the slice with its halo
    edge_convolution: torch.Tensor  # row boundaries of the 9 tokens around the slice's end

    @property
    def halo(self) -> int:
        return _HALO if self.rank else 0

    def peer(self, offset: int) -> int | None:
        other = self.rank + offset
        return dist.get_global_rank(self.group, other) if 0 <= other < self.world else None


def plan_slice(boundaries: torch.Tensor, local_length: int, group) -> Slice | None:
    """This GPU's part of a line whose rows start at ``boundaries``; ``None`` when slices are shorter than a chunk."""
    if local_length < CHUNK:
        return None
    device, starts = boundaries.device, boundaries.long().cpu()
    rank, world = dist.get_rank(group), dist.get_world_size(group)

    def borrowed_at(edge: int) -> int:
        """Tokens behind ``edge`` that complete the chunk the edge cuts, at most to the end of their row."""
        if edge in (0, local_length * world):
            return 0
        row = int(torch.searchsorted(starts, edge, right=True)) - 1
        return min((int(starts[row]) - edge) % CHUNK, int(starts[row + 1]) - edge)

    def rows(first: int, last: int) -> torch.Tensor:
        inner = starts[(starts > first) & (starts < last)]
        return torch.cat([torch.tensor([first]), inner, torch.tensor([last])]) - first

    begin, end = rank * local_length, (rank + 1) * local_length
    lead, borrowed = borrowed_at(begin), borrowed_at(end)
    first, last = begin + lead, end + borrowed
    local = rows(first, last)
    enters, leaves = bool((starts != first).all()), bool((starts != last).all())
    chunks = torch.cat([torch.zeros(1, dtype=torch.long), (-(-local.diff() // CHUNK)).cumsum(0)]).tolist()

    def part(a: int, b: int) -> _Part:
        return _Part(
            tokens=slice(int(local[a]), int(local[b])),
            chunks=slice(chunks[a], chunks[b]),
            boundaries=(local[a : b + 1] - local[a]).to(device, torch.int32),
            enters=enters and a == 0,
            leaves=leaves and b == len(local) - 1,
        )

    count = len(local) - 1
    parts = (part(0, 1), part(1, count)) if enters and count > 1 else (part(0, count),)
    halo = _HALO if rank else 0
    return Slice(
        group=group,
        rank=rank,
        world=world,
        lead=lead,
        borrowed=borrowed,
        boundaries=local.to(device, torch.int32),
        parts=parts,
        convolution=rows(begin - halo, end).to(device, torch.int32),
        edge_convolution=rows(end - 2 * _HALO, min(end + _HALO, local_length * world)).to(device, torch.int32),
    )


class _Messages:
    """Point-to-point transfers of one stage. Bytes, because gloo sends no bf16.

    A stage sends in one direction only, and both ends of a pair post its transfers in the same order: NCCL runs a
    pair's transfers one after another, so any other order can deadlock.
    """

    def __init__(self, line: Slice) -> None:
        self.line = line
        self.sends: list[tuple[dist.Work, torch.Tensor]] = []

    def send(self, tensors: list[torch.Tensor], offset: int) -> None:
        packed = torch.cat([t.contiguous().flatten().view(torch.uint8) for t in tensors])
        self.sends.append((dist.isend(packed, self.line.peer(offset), group=self.line.group), packed))

    def receive(self, like: list[tuple[torch.Size, torch.dtype]], offset: int, device) -> list[torch.Tensor]:
        sizes = [torch.Size(shape).numel() * dtype.itemsize for shape, dtype in like]
        packed = torch.empty(sum(sizes), dtype=torch.uint8, device=device)
        dist.irecv(packed, self.line.peer(offset), group=self.line.group).wait()
        # clone: a view as a wider dtype needs an aligned start
        return [
            piece.clone().view(dtype).view(shape)
            for piece, (shape, dtype) in zip(packed.split(sizes), like, strict=True)
        ]

    def finish(self) -> None:
        for work, _packed in self.sends:
            work.wait()
        self.sends.clear()


def _shape(tensor: torch.Tensor, tokens: int) -> tuple[torch.Size, torch.dtype]:
    return torch.Size((tensor.shape[0], tokens, *tensor.shape[2:])), tensor.dtype


def _to_chunk_grid(line: Slice, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """From the GPU's slice to the tokens it runs."""
    messages, extra = _Messages(line), None
    if line.lead:
        messages.send([t[:, : line.lead] for t in tensors], -1)
    if line.borrowed:
        extra = messages.receive([_shape(t, line.borrowed) for t in tensors], 1, tensors[0].device)
    messages.finish()
    kept = [t[:, line.lead :] for t in tensors]
    return [torch.cat(pair, 1) for pair in zip(kept, extra, strict=True)] if extra else [t.contiguous() for t in kept]


def _from_chunk_grid(line: Slice, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """The reverse of ``_to_chunk_grid``."""
    messages, own = _Messages(line), tensors[0].shape[1] - line.borrowed
    if line.borrowed:
        messages.send([t[:, own:] for t in tensors], 1)
    kept = [t[:, :own] for t in tensors]
    if line.lead:
        first = messages.receive([_shape(t, line.lead) for t in tensors], -1, tensors[0].device)
        kept = [torch.cat(pair, 1) for pair in zip(first, kept, strict=True)]
    messages.finish()
    return kept


def _run_states(line: Slice, k, w, u, gk, entry: torch.Tensor | None, *, chain: bool):
    """States at every chunk, the values the recurrence reads, and the entering state. ``chain`` receives and sends
    states; without it ``entry`` is the state an earlier pass received."""
    messages, done = _Messages(line), {}
    for index in reversed(range(len(line.parts))):  # rows that start here do not wait for the entering row
        part = line.parts[index]
        if part.enters and chain:
            shape = torch.Size((1, u.shape[2], k.shape[-1], u.shape[-1]))
            entry = messages.receive([(shape, torch.float32)], -1, k.device)[0]
        h, v_new, final = _kernels().chunk_gated_delta_rule_fwd_h(
            k=k[:, part.tokens],
            w=w[:, part.tokens],
            u=u[:, part.tokens],
            gk=gk[:, part.tokens],
            initial_state=entry if part.enters else None,
            output_final_state=part.leaves and chain,
            cu_seqlens=part.boundaries,
            chunk_size=CHUNK,
        )
        if part.leaves and chain:
            messages.send([final[-1:]], 1)
        done[index] = (h, v_new)
    messages.finish()
    h, v_new = (
        parts[0] if len(parts) == 1 else torch.cat(parts, 1) for parts in zip(*(done[i] for i in sorted(done)))
    )
    return h, v_new, entry


def _run_state_gradients(line: Slice, q, k, w, gk, entry: torch.Tensor | None, do, dv):
    messages, done = _Messages(line), []
    for part in line.parts:  # the entering row first: the previous GPU waits for its gradient
        dht = None
        if part.leaves:
            count = len(part.boundaries) - 1
            dht = k.new_zeros(count, dv.shape[2], k.shape[-1], dv.shape[-1], dtype=torch.float32)
            dht[-1:] = messages.receive([(dht[-1:].shape, torch.float32)], 1, k.device)[0]
        dh, dh0, dv_new = _kernels().chunk_gated_delta_rule_bwd_dhu(
            q=q[:, part.tokens],
            k=k[:, part.tokens],
            w=w[:, part.tokens],
            gk=gk[:, part.tokens],
            h0=entry if part.enters else None,
            dht=dht,
            do=do[:, part.tokens],
            dv=dv[:, part.tokens],
            scale=k.shape[-1] ** -0.5,
            cu_seqlens=part.boundaries,
            chunk_size=CHUNK,
        )
        if part.enters:
            messages.send([dh0], -1)
        done.append((dh, dv_new))
    messages.finish()
    return (parts[0] if len(parts) == 1 else torch.cat(parts, 1) for parts in zip(*done))


class _ChainedKDA(torch.autograd.Function):
    """``fla``'s ``ChunkKDAFunction`` for equal query and value heads, with its state recurrence chained over GPUs."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, line: Slice, states: list, normalize: bool):
        fla, scale = _kernels(), k.shape[-1] ** -0.5
        ctx.line, ctx.normalize, ctx.input_dtypes = line, normalize, [t.dtype for t in (q, k, v, g, beta)]
        q, k, v, g, beta = _to_chunk_grid(line, [q, k, v, g, beta])
        q_rstd = k_rstd = None
        if normalize:
            (q, q_rstd), (k, k_rstd) = fla.l2norm_fwd(q), fla.l2norm_fwd(k)
        where = dict(
            cu_seqlens=line.boundaries,
            chunk_size=CHUNK,
            chunk_indices=fla.prepare_chunk_indices(line.boundaries, CHUNK),
        )
        gk = fla.chunk_local_cumsum(g=g, scale=fla.RCP_LN2, **where)
        w, u, _qg, kg, a_qk, a_kk = fla.chunk_kda_fwd_intra(q=q, k=k, v=v, gk=gk, beta=beta, scale=scale, **where)
        # ``states`` holds the entering state when an earlier pass received it, and otherwise returns it.
        h, v_new, entry = _run_states(line, kg, w, u, gk, states[0] if states else None, chain=not states)
        states[:] = [entry]
        o = fla.chunk_gla_fwd_o_gk(q=q, v=v_new, g=gk, A=a_qk, h=h, scale=scale, **where).type_as(q)
        ctx.save_for_backward(q, q_rstd, k, k_rstd, v, gk, beta, a_qk, a_kk, entry, where["chunk_indices"])
        return _from_chunk_grid(line, [o])[0]

    @staticmethod
    def backward(ctx, do):
        q, q_rstd, k, k_rstd, v, gk, beta, a_qk, a_kk, entry, chunk_indices = ctx.saved_tensors
        fla, line, scale = _kernels(), ctx.line, k.shape[-1] ** -0.5
        where = dict(cu_seqlens=line.boundaries, chunk_size=CHUNK, chunk_indices=chunk_indices)
        do = _to_chunk_grid(line, [do])[0]
        w, u, qg, kg = fla.recompute_w_u_fwd(
            q=q, k=k, v=v, beta=beta, A=a_kk, gk=gk, cu_seqlens=line.boundaries, chunk_indices=chunk_indices
        )
        h, v_new, _entry = _run_states(line, kg, w, u, gk, entry, chain=False)
        da_qk, dv = fla.chunk_kda_bwd_dAv(q=q, k=k, v=v_new, do=do, A=a_qk, scale=scale, **where)
        dh, dv = _run_state_gradients(line, qg, kg, w, gk, entry, do, dv)
        dq, dk, dv, db, dg, da_kk = fla.chunk_kda_bwd_wy_dqkg_fused(
            q=q, k=k, v=v, v_new=v_new, g=gk, beta=beta, A=a_kk, h=h, do=do, dh=dh, dv=dv, scale=scale, **where
        )
        dq, dk, db, dg = fla.chunk_kda_bwd_intra(
            q=q, k=k, g=gk, beta=beta, dAqk=da_qk, dAkk=da_kk, dq=dq, dk=dk, db=db, dg=dg, **where
        )
        dg = fla.chunk_local_cumsum(dg, reverse=True, **where)
        if ctx.normalize:
            dq, dk = fla.l2norm_bwd(q, q_rstd, dq), fla.l2norm_bwd(k, k_rstd, dk)
        gradients = [t.to(dtype) for t, dtype in zip((dq, dk, dv, dg, db), ctx.input_dtypes, strict=True)]
        return (*_from_chunk_grid(line, gradients), None, None, None)


def _convolve(x, weight, bias, activation, boundaries):
    try:
        from causal_conv1d import causal_conv1d_fn
    except ImportError as error:
        from .context_parallel import _report_convolution_fallback

        _report_convolution_fallback(str(error))
        return _fallback_depthwise_causal_convolution(
            x, weight=weight, bias=bias, activation=activation, global_cu_seqlens=boundaries
        )
    rows = torch.arange(len(boundaries) - 1, dtype=torch.int32, device=x.device)
    row_of_token = torch.repeat_interleave(rows, boundaries.diff()).unsqueeze(0)
    return causal_conv1d_fn(x, weight=weight, bias=bias, activation=activation, seq_idx=row_of_token)


def _swap_edges(line: Slice, x: torch.Tensor, *, forward: bool) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The next GPU's first 3 tokens of ``x`` ``[batch, channels, tokens]`` and, with ``forward``, the previous GPU's
    last 3. One batch: neighbours that each send first and then receive would wait for each other under NCCL."""
    operations, received = [], []
    for offset, sends, receives in ((-1, x[..., :_HALO], forward), (1, x[..., -_HALO:] if forward else None, True)):
        peer = line.peer(offset)
        buffer = torch.empty((*x.shape[:2], _HALO), dtype=x.dtype, device=x.device)
        if peer is not None and sends is not None:
            data = sends.contiguous().view(torch.uint8)
            operations.append(dist.P2POp(dist.isend, data, peer, group=line.group))
        if peer is not None and receives:
            operations.append(dist.P2POp(dist.irecv, buffer.view(torch.uint8), peer, group=line.group))
        received.append(buffer if peer is not None and receives else None)
    for work in dist.batch_isend_irecv(operations):
        work.wait()
    ahead, behind = received
    return behind, ahead


class _AddHalo(torch.autograd.Function):
    """Puts the previous GPU's last 3 inputs before ``x``.

    An input's gradient sums the gradients of 4 outputs, which for the last 3 inputs are partly on the next GPU. The
    backward gets those outputs' gradients (``_DropHalo`` leaves them in ``edge``) and convolves the 9 tokens around
    the edge again, so the kernel sums all 4 terms before it rounds. Adding two rounded partial sums would differ.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, activation, line: Slice, edge: dict):
        behind, ahead = _swap_edges(line, x, forward=True)
        around = x[..., -2 * _HALO :].clone() if behind is None else torch.cat([x[..., -2 * _HALO :], behind], -1)
        ctx.save_for_backward(around, weight, bias)
        ctx.activation, ctx.line, ctx.edge = activation, line, edge
        return x.clone() if ahead is None else torch.cat([ahead, x], -1)

    @staticmethod
    def backward(ctx, grad):
        around, weight, bias = ctx.saved_tensors
        line, output_grad = ctx.line, ctx.edge.pop("gradient")
        dx = grad[..., line.halo :].clone()
        if line.peer(1) is not None:
            with torch.enable_grad():
                around = around.detach().requires_grad_()
                bias = None if bias is None else bias.detach()
                y = _convolve(around, weight.detach(), bias, ctx.activation, line.edge_convolution)
            cotangent = torch.cat([torch.zeros_like(output_grad[..., :_HALO]), output_grad], -1)
            dx[..., -_HALO:] = torch.autograd.grad(y, around, cotangent)[0][..., _HALO : 2 * _HALO]
        return dx, None, None, None, None, None


class _DropHalo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, line: Slice, edge: dict):
        ctx.line, ctx.edge = line, edge
        return y[..., line.halo :].clone()

    @staticmethod
    def backward(ctx, dy):
        behind, _ahead = _swap_edges(ctx.line, dy, forward=False)
        ctx.edge["gradient"] = (
            dy[..., -_HALO:].clone() if behind is None else torch.cat([dy[..., -_HALO:], behind], -1)
        )
        return torch.cat([dy.new_zeros(*dy.shape[:2], ctx.line.halo), dy], -1), None, None


def chained_kda(self, hidden_states: torch.Tensor, line: Slice) -> torch.Tensor:
    """The layer's recurrence over all heads for this GPU's slice, before the output gate and norm."""
    from .context_parallel import _kda_beta

    states: list[torch.Tensor | None] = []
    mode = self._kda_state_replay.mode()  # not inside the Function, which runs with gradients off
    if mode == "replay":  # with its own forward's slice: another forward may have replaced ``line``
        line, *states = self._kda_state_replay.take()
    shape = (*hidden_states.shape[:2], self.num_heads, self.head_dim)
    # The default's order: autograd adds the projections' bf16 gradients to the layer's input in the reverse of it.
    projected = [project(hidden_states) for project in (self.q_proj, self.k_proj, self.v_proj)]
    decay, beta = self.forget_gate(hidden_states), _kda_beta(self, hidden_states)
    mixed = torch.cat(projected, dim=-1).transpose(1, 2)
    weight, bias = self.conv1d.weight.squeeze(1), self.conv1d.bias
    edge: dict[str, torch.Tensor] = {}
    extended = _AddHalo.apply(mixed, weight, bias, self.activation, line, edge)
    mixed = _DropHalo.apply(_convolve(extended, weight, bias, self.activation, line.convolution), line, edge)
    query, key, value = (t.reshape(shape) for t in mixed.transpose(1, 2).chunk(3, dim=-1))
    dtype = value.dtype
    if self._fp32_kda:
        query, key = (x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6) for x in (query.float(), key.float()))
        value = value.float()
    output = _ChainedKDA.apply(query, key, value, decay, beta, line, states, not self._fp32_kda)
    if mode == "keep":
        self._kda_state_replay.keep((line, states[0]))
    return output.to(dtype)
