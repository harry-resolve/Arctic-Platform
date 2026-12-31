import contextlib
import dataclasses
import itertools
import logging
import pickle
import random
import weakref
from collections import Counter
from collections import defaultdict
from collections import deque
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch

from arctic_platform.inference.server.router_replay import (
    RouterReplayCacheRX,
    RouterReplayCacheTX,
    RouterReplayMissingError,
)
from arctic_platform.inference.server.router_replay import all2all
from arctic_platform.inference.server.router_replay.all2all import (
    RouterReplayGroup,
    _compute_plan,
    _missing_is_tolerated,
    _PerRankManifest,
    _plan_rounds,
)


def _sender(rank, held, shape=(4, 2, 2), supports_allow_missing=True, staging_bytes=None):
    return _PerRankManifest(
        role="sender", rank=rank, held=list(held), shapes={sid: list(shape) for sid in held},
        supports_allow_missing=supports_allow_missing,
        staging_bytes=staging_bytes, supports_staged_rounds=True, supports_receiver_staging=True,
        supports_token_ranges=True,
    )


def _receiver(rank, needed, allow_missing=False, supports_allow_missing=True, token_ranges=None):
    return _PerRankManifest(
        role="receiver", rank=rank, needed=list(needed), allow_missing=allow_missing,
        supports_allow_missing=supports_allow_missing, supports_staged_rounds=True, supports_receiver_staging=True,
        token_ranges=token_ranges, supports_token_ranges=True,
    )


_PRE_ROUNDS_FIELDS = ("staging_bytes", "supports_staged_rounds", "supports_receiver_staging")


def _legacy(
    manifest,
    fields=("allow_missing", "supports_allow_missing", "token_ranges", "supports_token_ranges", *_PRE_ROUNDS_FIELDS),
):
    """The manifest as a rank on an older planner sends it: by default the pre-``allow_missing`` one."""
    manifest.__dict__.pop("stagger_rounds", None)  # newer than every planner simulated here
    for name in fields:
        del manifest.__dict__[name]
    return pickle.loads(pickle.dumps(manifest))


def _pre_rounds(manifest):
    """The manifest as a rank whose planner predates staged rounds sends it."""
    return _legacy(manifest, fields=_PRE_ROUNDS_FIELDS)


class _FakePG:
    """``all_gather_obj`` over a fixed peer list, with the caller's manifest swapped in at its rank."""

    def __init__(self, peers):
        self._peers = list(peers)
        self.store = SimpleNamespace(timeout=timedelta(seconds=300), check=lambda keys: False)

    def all_gather_obj(self, mine):
        return [mine if m.rank == mine.rank else m for m in self._peers]


class _FakeNCCL:
    """Loopback NCCL: ``recv`` fills from ``recv_values`` in call order; ``send`` records destinations."""

    def __init__(self, recv_values=()):
        self._recv_values = list(recv_values)
        self.sent = []
        self.fuses = 0
        self.ops_per_fuse = []

    def group_start(self):
        self.fuses += 1
        self.ops_per_fuse.append([])

    def group_end(self):
        pass

    def send(self, tensor, dst, stream=None):
        self.sent.append((dst, tensor.clone()))
        self.ops_per_fuse[-1].append(("send", dst, tensor.numel()))

    def recv(self, tensor, src):
        tensor.copy_(self._recv_values.pop(0))
        self.ops_per_fuse[-1].append(("recv", src, tensor.numel()))


def _group(role, rank, peers, nccl=None, device="cpu", staging_bytes=None):
    return RouterReplayGroup(
        role=role,
        rank=rank,
        world_size=len(peers),
        pg=_FakePG(peers),
        nccl=nccl or _FakeNCCL(),
        device=torch.device(device),
        staging_bytes=staging_bytes,
    )


@pytest.fixture(autouse=True)
def _switch_off(monkeypatch):
    monkeypatch.delenv(all2all.STAGGER_ROUNDS_ENV, raising=False)


@pytest.fixture(autouse=True)
def _cpu_stream(monkeypatch):
    # The recv path synchronizes the CUDA stream after the fuse; on CPU there is nothing to wait for.
    class _Stream:
        def synchronize(self):
            pass

    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: _Stream())


def test_planner_tolerates_missing_only_when_every_needing_receiver_allows():
    senders = [_sender(2, ["rr1:a"])]
    allowing = [_receiver(0, ["rr1:a", "rr1:b"], allow_missing=True), _receiver(1, ["rr1:a"])]

    plan, missing = _compute_plan(senders + allowing)

    assert missing == {"rr1:b"}
    assert [(op.recv_rank, op.sample_id) for op in plan] == [(0, "rr1:a"), (1, "rr1:a")]
    # Rank 1 is strict but needs nothing missing, so it does not veto.
    assert _missing_is_tolerated(senders + allowing, missing) is True

    mixed = [_receiver(0, ["rr1:b"], allow_missing=True), _receiver(1, ["rr1:b"])]
    _, missing = _compute_plan(senders + mixed)
    assert _missing_is_tolerated(senders + mixed, missing) is False


def test_strict_recv_raises_missing_error_unchanged():
    peers = [_receiver(0, ["rr1:b", "rr1:a"]), _sender(1, ["rr1:a"])]
    group = _group("receiver", 0, peers)
    cache = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)

    with pytest.raises(RouterReplayMissingError) as exc_info:
        group.recv(cache, needed_sample_ids=["rr1:b", "rr1:a"])

    assert exc_info.value.missing_sample_ids == ["rr1:b"]
    assert str(exc_info.value) == "router-replay missing for 1 sample_id(s): ['rr1:b']"
    assert group.stats()["n_missing_raises"] == 1
    assert group.nccl.fuses == 0  # data collective skipped


def test_allow_missing_recv_drops_missing_and_receives_rest(caplog):
    caplog.set_level(logging.INFO, logger="arctic_platform.inference.server.router_replay.all2all")
    present = torch.arange(16, dtype=torch.uint8).reshape(4, 2, 2)
    needed = ["rr1:gone-1", "rr1:a", "rr1:gone-0"]
    peers = [_receiver(0, needed, allow_missing=True), _sender(1, ["rr1:a"])]
    group = _group("receiver", 0, peers, _FakeNCCL([present]))
    cache = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)

    result = group.recv(cache, needed_sample_ids=needed, allow_missing=True)

    assert result == {"tensors_recv": 1, "dropped_sample_ids": ["rr1:gone-1", "rr1:gone-0"]}
    assert torch.equal(cache.pop("rr1:a"), present)
    assert "rr1:gone-1" not in cache
    assert "dropped 2 of 3 needed sample_id(s)" in caplog.text


@pytest.mark.parametrize("held", [[], ["rr1:a", "rr1:b"]])
def test_allow_missing_recv_handles_all_missing_and_none_missing(held):
    needed = ["rr1:a", "rr1:b"]
    peers = [_receiver(0, needed, allow_missing=True), _sender(1, held)]
    values = [torch.full((4, 2, 2), i, dtype=torch.uint8) for i in range(len(held))]
    group = _group("receiver", 0, peers, _FakeNCCL(values))
    cache = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)

    result = group.recv(cache, needed_sample_ids=needed, allow_missing=True)

    expected_dropped = [] if held else needed
    assert result == {"tensors_recv": len(held), "dropped_sample_ids": expected_dropped}
    assert len(cache) == len(held)


def test_mixed_mode_receivers_raise_identically_on_every_rank():
    """A strict receiver needing a missing id vetoes tolerance on every rank, senders included."""
    peers = [
        _receiver(0, ["rr1:a", "rr1:gone"], allow_missing=True),
        _receiver(1, ["rr1:gone"]),
        _sender(2, ["rr1:a"]),
    ]
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    tx.put("rr1:a", torch.zeros(4, 2, 2, dtype=torch.uint8))
    rx = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)
    errors = []
    for rank, call in (
        (0, lambda g: g.recv(rx, needed_sample_ids=["rr1:a", "rr1:gone"], allow_missing=True)),
        (1, lambda g: g.recv(rx, needed_sample_ids=["rr1:gone"])),
        (2, lambda g: g.send(tx)),
    ):
        group = _group(peers[rank].role, rank, peers)
        with pytest.raises(RouterReplayMissingError) as exc_info:
            call(group)
        errors.append(str(exc_info.value))
        assert group.nccl.fuses == 0

    assert errors == [errors[0]] * 3
    assert "rr1:a" in tx  # the raise keeps the sender's entry for a retry


def test_sender_proceeds_when_missing_is_tolerated_and_discards_sent():
    peers = [
        _receiver(0, ["rr1:a", "rr1:gone"], allow_missing=True),
        _sender(1, ["rr1:a"]),
    ]
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    tx.put("rr1:a", torch.ones(4, 2, 2, dtype=torch.uint8))
    group = _group("sender", 1, peers)

    assert group.send(tx) == {"tensors_sent": 1}

    assert [dst for dst, _ in group.nccl.sent] == [0]
    assert "rr1:a" not in tx


def test_legacy_manifest_unpickles_without_the_handshake():
    legacy = _legacy(_sender(1, ["rr1:a"]))

    assert legacy.supports_allow_missing is False
    assert legacy.allow_missing is False


def test_legacy_sender_vetoes_tolerance_so_every_rank_raises(caplog):
    """An older sender raises on any missing sid; new receivers must raise too, not enter the data fuse."""
    caplog.set_level(logging.INFO, logger="arctic_platform.inference.server.router_replay.all2all")
    peers = [
        _receiver(0, ["rr1:a", "rr1:gone"], allow_missing=True),
        _legacy(_sender(1, ["rr1:a"])),
    ]
    _, missing = _compute_plan(peers)
    assert _missing_is_tolerated(peers, missing) is False

    group = _group("receiver", 0, peers)
    rx = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)
    with pytest.raises(RouterReplayMissingError) as exc_info:
        group.recv(rx, needed_sample_ids=["rr1:a", "rr1:gone"], allow_missing=True)

    assert exc_info.value.missing_sample_ids == ["rr1:gone"]
    assert group.nccl.fuses == 0
    assert "allow_missing refused; ranks [1]" in caplog.text


def test_legacy_sender_does_not_matter_when_nothing_is_missing():
    peers = [_receiver(0, ["rr1:a"], allow_missing=True), _legacy(_sender(1, ["rr1:a"]))]
    group = _group("receiver", 0, peers, _FakeNCCL([torch.zeros(4, 2, 2, dtype=torch.uint8)]))
    rx = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)

    assert group.recv(rx, needed_sample_ids=["rr1:a"], allow_missing=True) == {
        "tensors_recv": 1, "dropped_sample_ids": [],
    }


def test_uint16_ids_cross_as_bytes_and_land_exact():
    """vLLM captures uint16 ids above 256 experts; NCCL has no 16-bit integer type."""
    ids = torch.tensor([255, 256, 287, 511], dtype=torch.uint16).reshape(4, 1, 1)
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    tx.put("rr1:a", ids)
    sender = _group("sender", 1, [_receiver(0, ["rr1:a"]), _sender(1, [])])
    peers = [_receiver(0, ["rr1:a"]), sender._build_send_manifest(tx.snapshot())]
    sender.send(tx)
    [(dst, wire)] = sender.nccl.sent
    rx = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)

    _group("receiver", 0, peers, _FakeNCCL([wire])).recv(rx, needed_sample_ids=["rr1:a"])

    assert (dst, wire.dtype) == (0, torch.uint8)
    out = rx.pop("rr1:a")
    assert out.dtype == torch.uint16 and torch.equal(out, ids)


def _ops(rounds):
    return [[(op.sender_rank, op.recv_rank, op.sample_id) for op in ops] for ops in rounds]


def test_staged_rounds_cap_each_senders_bytes_and_keep_plan_order():
    # 16-byte captures and a 40-byte budget: two of a sender's captures per round.
    manifests = [
        _receiver(0, ["rr1:a", "rr1:b", "rr1:c"]),
        _receiver(1, ["rr1:d", "rr1:e"]),
        _sender(2, ["rr1:a", "rr1:b", "rr1:c", "rr1:e"], staging_bytes=40),
        _sender(3, ["rr1:d"]),
    ]
    plan, _ = _compute_plan(manifests)

    assert _ops(_plan_rounds(manifests, plan)) == [
        [(2, 0, "rr1:a"), (2, 0, "rr1:b"), (3, 1, "rr1:d")],
        [(2, 0, "rr1:c"), (2, 1, "rr1:e")],
    ]


def test_staged_rounds_use_the_smallest_budget_and_send_an_oversized_capture_alone():
    manifests = [
        _receiver(0, ["rr1:a", "rr1:b"]),
        _sender(1, ["rr1:a", "rr1:b"], staging_bytes=1 << 20),
        _sender(2, [], staging_bytes=8),
    ]
    plan, _ = _compute_plan(manifests)

    assert _ops(_plan_rounds(manifests, plan)) == [[(1, 0, "rr1:a")], [(1, 0, "rr1:b")]]


@pytest.mark.parametrize("staging_bytes,pre_rounds_rank", [(None, None), (8, 0), (8, 2)])
def test_plan_is_one_round_without_a_budget_or_with_a_peer_that_predates_rounds(
    staging_bytes, pre_rounds_rank,
):
    manifests = [
        _receiver(0, ["rr1:a", "rr1:b"]),
        _sender(1, ["rr1:a"], staging_bytes=staging_bytes),
        _sender(2, ["rr1:b"]),
    ]
    if pre_rounds_rank is not None:
        manifests[pre_rounds_rank] = _pre_rounds(manifests[pre_rounds_rank])
    plan, _ = _compute_plan(manifests)

    assert _plan_rounds(manifests, plan) == [plan]


def test_sender_advertises_staging_only_for_a_cache_off_the_nccl_device(monkeypatch):
    monkeypatch.setattr(all2all, "_device_free_bytes", lambda device: 5678)
    group = _group("sender", 1, [], device="cuda:0", staging_bytes=1234)
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)

    host = group._build_send_manifest(tx.snapshot(), cache_device=tx.device)
    on_device = group._build_send_manifest(tx.snapshot(), cache_device=torch.device("cuda:0"))

    assert (host.staging_bytes, on_device.staging_bytes) == (1234, None)
    assert (host.free_bytes, on_device.free_bytes) == (5678, None)
    assert host.supports_staged_rounds and on_device.supports_staged_rounds


def test_staged_exchange_runs_one_fuse_per_round_on_both_sides_and_lands_exact(caplog):
    caplog.set_level(logging.INFO, logger="arctic_platform.inference.server.router_replay.all2all")
    captures = {f"rr1:{i}": torch.full((4, 2, 2), i, dtype=torch.uint8) for i in range(5)}
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    for sid, capture in captures.items():
        tx.put(sid, capture)
    needed = list(captures)
    # A host-memory peer's 40-byte budget sets the rounds for every rank: two 16-byte captures each.
    budget_peer = _sender(2, [], staging_bytes=40)
    sender = _group("sender", 1, [_receiver(0, needed), _sender(1, []), budget_peer])
    sender_manifest = sender._build_send_manifest(tx.snapshot(), cache_device=tx.device)

    assert sender.send(tx) == {"tensors_sent": 5}
    assert "sent 5 tensor(s) in 3 staged round(s)" in caplog.text

    receiver = _group(
        "receiver", 0, [_receiver(0, needed), sender_manifest, budget_peer],
        _FakeNCCL([wire for _, wire in sender.nccl.sent]),
    )
    rx = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)
    assert receiver.recv(rx, needed_sample_ids=needed) == {"tensors_recv": 5, "dropped_sample_ids": []}

    sent = [[(dst, n) for _, dst, n in ops] for ops in sender.nccl.ops_per_fuse]
    received = [[(src, n) for _, src, n in ops] for ops in receiver.nccl.ops_per_fuse]
    assert sent == [[(0, 16), (0, 16)], [(0, 16), (0, 16)], [(0, 16)]]
    assert received == [[(1, 16), (1, 16)], [(1, 16), (1, 16)], [(1, 16)]]
    assert sender.stats()["n_rounds"] == receiver.stats()["n_rounds"] == 3
    for sid, capture in captures.items():
        assert torch.equal(rx.pop(sid), capture)
    assert len(tx) == 0


def test_staging_budget_reads_the_environment_and_must_be_positive(monkeypatch):
    monkeypatch.setenv("ARCTIC_ROUTER_REPLAY_STAGING_BYTES", "4096")
    assert _group("sender", 1, []).staging_bytes == 4096

    with pytest.raises(ValueError, match="must be positive"):
        _group("sender", 1, [], staging_bytes=0)


def test_staged_rounds_count_each_slice_not_the_whole_capture():
    # 16-byte captures, but each receiver asks for half of each (8 bytes): a 16-byte budget fits two slices.
    halves = {"rr1:a": (0, 2), "rr1:b": (2, 4)}
    manifests = [
        _receiver(0, ["rr1:a", "rr1:b"], token_ranges=halves),
        _sender(1, ["rr1:a", "rr1:b"], staging_bytes=16),
    ]
    plan, _ = _compute_plan(manifests)

    assert [op.nbytes for op in plan] == [8, 8]
    assert _ops(_plan_rounds(manifests, plan)) == [[(1, 0, "rr1:a"), (1, 0, "rr1:b")]]


def test_token_ranges_move_only_each_receivers_slice():
    capture = torch.arange(24, dtype=torch.uint8).reshape(6, 2, 2)
    other = capture + 100
    peers = [
        _receiver(0, ["rr1:a", "rr1:b"], token_ranges={"rr1:a": (0, 4)}),
        _receiver(1, ["rr1:a", "rr1:b"], token_ranges={"rr1:a": (4, 9), "rr1:b": (6, 6)}),
        _sender(2, ["rr1:a", "rr1:b"], shape=(6, 2, 2)),
    ]
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    tx.put("rr1:a", capture)
    tx.put("rr1:b", other)
    sender = _group("sender", 2, peers)
    sender.send(tx)
    # A range past the capture is clipped to it; an empty one moves nothing.
    assert [(dst, sent.tolist()) for dst, sent in sender.nccl.sent] == [
        (0, capture[:4].tolist()), (0, other.tolist()), (1, capture[4:].tolist()),
    ]

    receiver = _group("receiver", 1, peers, _FakeNCCL([capture[4:]]))
    cache = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)
    result = receiver.recv(
        cache, needed_sample_ids=["rr1:a", "rr1:b"], token_ranges={"rr1:a": (4, 9), "rr1:b": (6, 6)},
    )
    assert result["capture_slices"] == {"rr1:a": (4, 6), "rr1:b": (6, 6)}  # (start, whole capture length)
    assert torch.equal(cache.pop("rr1:a"), capture[4:])
    assert cache.pop("rr1:b").shape == (0, 2, 2)


def test_a_peer_without_token_ranges_sends_whole_captures_to_every_rank():
    capture = torch.arange(24, dtype=torch.uint8).reshape(6, 2, 2)
    older_sender = _legacy(_sender(1, ["rr1:a"], shape=(6, 2, 2)), fields=("token_ranges", "supports_token_ranges"))
    peers = [_receiver(0, ["rr1:a"], token_ranges={"rr1:a": (2, 4)}), older_sender]
    receiver = _group("receiver", 0, peers, _FakeNCCL([capture]))
    cache = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20)

    result = receiver.recv(cache, needed_sample_ids=["rr1:a"], token_ranges={"rr1:a": (2, 4)})

    assert result["capture_slices"] == {}
    assert torch.equal(cache.pop("rr1:a"), capture)


@pytest.mark.parametrize("legacy_role", ["sender", "receiver"])
def test_empty_whole_capture_keeps_legacy_nccl_schedule(legacy_role):
    capture = torch.empty((0, 2, 2), dtype=torch.uint8)
    peers = [_receiver(0, ["rr1:a"], token_ranges={"rr1:a": (0, 0)}), _sender(1, ["rr1:a"], shape=capture.shape)]
    legacy_rank = 1 if legacy_role == "sender" else 0
    peers[legacy_rank] = _legacy(peers[legacy_rank], fields=("token_ranges", "supports_token_ranges"))
    # The old planner enqueues even zero-byte whole captures. The new peer
    # must retain that operation when slicing is disabled by the handshake.
    if legacy_role == "receiver":
        tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1)
        tx.put("rr1:a", capture)
        sender = _group("sender", 1, peers)
        sender.send(tx)
        assert len(sender.nccl.sent) == 1
    else:
        nccl = _FakeNCCL([capture])
        receiver = _group("receiver", 0, peers, nccl)
        rx = RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1)
        result = receiver.recv(rx, needed_sample_ids=["rr1:a"], token_ranges={"rr1:a": (0, 0)})
        assert result["capture_slices"] == {}
        assert nccl._recv_values == []


def _rounds_by_sender(plan, budget):
    """The rounds a planner without receiver staging derives: each sender's ops fill rounds of at most ``budget``."""
    rounds, position = [], {}
    for op in plan:
        index, used = position.get(op.sender_rank, (0, 0))
        if used > 0 and used + op.nbytes > budget:
            index, used = index + 1, 0
        position[op.sender_rank] = (index, used + op.nbytes)
        rounds += [[] for _ in range(index + 1 - len(rounds))]
        rounds[index].append(op)
    return rounds


class _Gathered(Exception):
    pass


class _RecordingPG:
    """Keeps the manifest a rank publishes, then stops its exchange."""

    def all_gather_obj(self, mine):
        self.manifest = mine
        raise _Gathered


class _PairNCCL(_FakeNCCL):
    """Per-pair FIFOs shared by every rank, as NCCL pairs a sender's and a receiver's ops in the order each posts them.

    ``matched`` holds, for each message received, the fuse it was sent in and the fuse it was received in.
    """

    def __init__(self, rank, wires):
        super().__init__()
        self.rank, self.wires, self.matched = rank, wires, []

    def send(self, tensor, dst):
        self.wires[self.rank, dst].append((self.fuses, tensor.clone()))

    def recv(self, tensor, src):
        fuse, wire = self.wires[src, self.rank].popleft()
        self.matched.append((fuse, self.fuses))
        tensor.copy_(wire)


@pytest.fixture
def device_buffers(monkeypatch):
    """Tensors allocated on ``cuda`` are held on the host here; ``peak`` is the most bytes of them alive at once."""
    empty, live = torch.empty, weakref.WeakSet()
    state = SimpleNamespace(peak=0, allocations=0, live_bytes=lambda: sum(t.nbytes for t in live))

    def on_device(*args, device=None, **kwargs):
        if device is None or torch.device(device).type != "cuda":
            return empty(*args, device=device, **kwargs)
        buf = empty(*args, **kwargs)
        live.add(buf)
        state.allocations += 1
        state.peak = max(state.peak, sum(t.nbytes for t in live))
        return buf

    monkeypatch.setattr(torch, "empty", on_device)
    return state


def _many_to_many(rx_device, budget, discard=True):
    """Receivers 0-3 (host RX caches, NCCL device ``rx_device``) and senders 4-7 (sending in place), each manifest
    as its own rank's group publishes it.

    Each receiver needs a seeded half of 32 captures of 1 to 8 positions (4 bytes each) in a seeded order, half of
    them as a token slice; receiver 0 also needs one capture larger than ``budget``.
    """
    rng = random.Random(0)
    lengths = [rng.randint(1, 8) for _ in range(32)]
    captures = {
        f"rr1:{i}": (torch.arange(n * 4) + 7 * i).to(torch.uint8).reshape(n, 2, 2) for i, n in enumerate(lengths)
    }
    needed, ranges = {}, {}
    for rank in range(4):
        needed[rank] = rng.sample(sorted(captures), 16)
        ranges[rank] = {}
        for sid in needed[rank][::2]:
            start = rng.randint(0, captures[sid].shape[0])
            ranges[rank][sid] = (start, rng.randint(start, captures[sid].shape[0]))
    captures["rr1:big"] = torch.zeros(budget // 4 + 1, 2, 2, dtype=torch.uint8)
    needed[0].insert(5, "rr1:big")
    txs = {rank: RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20) for rank in range(4, 8)}
    for k, (sid, capture) in enumerate(captures.items()):
        txs[4 + k % 4].put(sid, capture)
    rxs = {rank: RouterReplayCacheRX(device=torch.device("cpu"), max_bytes=1 << 20) for rank in range(4)}
    wires, peers = defaultdict(deque), [None] * 8
    groups = {
        rank: _group("receiver", rank, peers, _PairNCCL(rank, wires), device=rx_device, staging_bytes=budget)
        for rank in range(4)
    }
    groups.update({rank: _group("sender", rank, peers, _PairNCCL(rank, wires)) for rank in range(4, 8)})
    calls = {rank: (lambda r=rank: groups[r].send(txs[r])) for rank in range(4, 8)}
    calls.update({
        rank: (lambda r=rank: groups[r].recv(
            rxs[r], needed_sample_ids=needed[r], discard=discard, token_ranges=ranges[r]))
        for rank in range(4)
    })
    manifests = []
    for rank in range(8):
        groups[rank].pg = _RecordingPG()
        with pytest.raises(Exception):  # the exchange stops once the manifest is published
            calls[rank]()
        manifests.append(groups[rank].pg.manifest)
    plan, _ = _compute_plan(manifests)
    return SimpleNamespace(
        captures=captures, needed=needed, ranges=ranges, rxs=rxs, groups=groups, calls=calls, manifests=manifests,
        plan=plan,
    )


@pytest.mark.parametrize("stagger", [False, True])
def test_receiver_staging_keeps_each_rank_within_budget_per_round_and_holds_one_round(
    monkeypatch, device_buffers, stagger,
):
    budget = 40
    monkeypatch.setenv(all2all.STAGGER_ROUNDS_ENV, "1" if stagger else "0")
    monkeypatch.setattr(all2all, "_device_free_bytes", lambda device: 1 << 30)
    # These senders send in place and report nothing free; the memory rule has its own tests.
    monkeypatch.setattr(all2all, "_fits_free_memory", lambda *a: True)
    ex = _many_to_many("cuda:0", budget, discard=not stagger)
    rounds = _plan_rounds(ex.manifests, ex.plan)
    assert (rounds == all2all._fill_rounds(ex.plan, budget, receivers=True)) is not stagger
    for group in ex.groups.values():
        group.pg = _FakePG(ex.manifests)
    peaks = {}
    for rank in (4, 5, 6, 7, 0, 1, 2, 3):  # senders first: a fake send never blocks
        device_buffers.peak = 0
        ex.calls[rank]()
        peaks[rank] = device_buffers.peak

    # Per round, each sender's and each receiver's bytes are within the budget, or are one larger op's.
    for ops in rounds:
        for side in ("sender_rank", "recv_rank"):
            sizes = defaultdict(list)
            for op in ops:
                sizes[getattr(op, side)].append(op.nbytes)
            assert {rank: s for rank, s in sizes.items() if sum(s) > max(budget, max(s))} == {}
    # Every op runs once, and each sender/receiver pair's ops keep plan order across rounds.
    flat = [op for ops in rounds for op in ops]
    assert Counter(flat) == Counter(ex.plan)
    for pair in {(op.sender_rank, op.recv_rank) for op in ex.plan}:
        assert [op for op in flat if (op.sender_rank, op.recv_rank) == pair] == [
            op for op in ex.plan if (op.sender_rank, op.recv_rank) == pair
        ]
    # Every rank ran these rounds: one fuse each, each message in the same fuse on both sides, landing exact.
    assert {group.nccl.fuses for group in ex.groups.values()} == {len(rounds)}
    for rank, rx in ex.rxs.items():
        assert all(sent == received for sent, received in ex.groups[rank].nccl.matched)
        for sid in ex.needed[rank]:
            start, end = ex.ranges[rank].get(sid, (0, ex.captures[sid].shape[0]))
            assert torch.equal(rx.pop(sid), ex.captures[sid][start:end])
        # One round's buffers at a time on the NCCL device.
        assert peaks[rank] == max(sum(op.nbytes for op in ops if op.recv_rank == rank) for ops in rounds)
    assert max(peaks.values()) == ex.captures["rr1:big"].nbytes  # the capture larger than the budget, alone


def test_receiver_staging_does_not_serialize_the_receivers():
    # Every receiver needs one 16-byte capture from every sender, receiver by receiver; 16 bytes is one op per round.
    senders, receivers = range(4, 8), range(4)
    manifests = [
        dataclasses.replace(_receiver(r, [f"rr1:{r}-{s}" for s in senders]), staging_bytes=16) for r in receivers
    ] + [_sender(s, [f"rr1:{r}-{s}" for r in receivers]) for s in senders]
    plan, _ = _compute_plan(manifests)

    assert len(_plan_rounds(manifests, plan)) == 4  # each rank's own minimum, not one receiver after another


def test_without_a_receiver_budget_the_rounds_are_the_senders_rule():
    ex = _many_to_many("cpu", 40)  # each RX cache on its NCCL device: no receiver advertises a budget
    assert [m.staging_bytes for m in ex.manifests] == [None] * 8
    # As a sender whose TX cache is in host memory advertises its budget.
    manifests = [dataclasses.replace(m, staging_bytes=40) if m.rank == 4 else m for m in ex.manifests]

    rounds = _plan_rounds(manifests, ex.plan)

    assert rounds == _rounds_by_sender(ex.plan, 40) and len(rounds) > 1


@pytest.mark.parametrize("older_rank", [4, 0], ids=["sender", "receiver"])
def test_a_peer_that_predates_receiver_staging_keeps_every_rank_on_the_senders_rule(older_rank):
    ex = _many_to_many("cuda:0", 40)
    rounds = _plan_rounds(ex.manifests, ex.plan)
    # That peer's manifest as it unpickles here: no handshake and, as a receiver, no budget.
    manifests = [
        _legacy(dataclasses.replace(m), fields=("staging_bytes", "supports_receiver_staging"))
        if m.rank == older_rank else m
        for m in ex.manifests
    ]

    # Its planner budgets senders only, at the smallest budget any rank advertised, so every rank does.
    assert _plan_rounds(manifests, ex.plan) == _rounds_by_sender(ex.plan, 40) != rounds


@pytest.mark.parametrize("staging_bytes", [None, 1234])
def test_a_receiver_advertises_the_senders_budget_only_for_a_cache_off_the_nccl_device(monkeypatch, staging_bytes):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (4096, 1 << 30))  # the default round budget reads it
    monkeypatch.setattr(all2all, "_device_free_bytes", lambda device: 5678)
    group = _group("receiver", 0, [], device="cuda:0", staging_bytes=staging_bytes)
    host, nccl_device = torch.device("cpu"), torch.device("cuda:0")
    budget = group._build_send_manifest({}, cache_device=host).staging_bytes

    assert budget is not None
    assert group._build_recv_manifest(["rr1:a"], cache_device=host).staging_bytes == budget
    assert group._build_recv_manifest(["rr1:a"], cache_device=nccl_device).staging_bytes is None


class _SendStream:
    """A send stream whose NCCL sends read their buffer only when the stream gets past them.

    A send is queued; synchronizing an event recorded on this stream reads every send queued before it, so a buffer
    overwritten before its round's event is synchronized goes out with the overwritten bytes.
    """

    def __init__(self):
        self.queued, self.read = [], 0
        self.wire = []

    def synchronize(self):
        self.read_to(len(self.queued))

    def wait_event(self, event):
        pass

    def read_to(self, n):
        for i in range(self.read, n):
            dst, tensor = self.queued[i]
            self.wire.append((dst, tensor.clone()))
            self.queued[i] = None  # a finished send no longer holds its buffer
        self.read = max(self.read, n)


class _StreamNCCL(_FakeNCCL):
    def send(self, tensor, dst, stream=None):
        stream.queued.append((dst, tensor))
        self.ops_per_fuse[-1].append(("send", dst, tensor.numel()))


@pytest.fixture
def host_staging(monkeypatch, device_buffers):
    """A staged send's CUDA streams, events and pinned chunks, run on the host.

    The copy stream runs at once; the send stream is a ``_SendStream``.
    """

    class _CopyStream:
        def synchronize(self):
            pass

    class _Event:
        def record(self, stream=None):
            self.stream, self.at = stream, len(stream.queued) if isinstance(stream, _SendStream) else 0

        def synchronize(self):
            if isinstance(self.stream, _SendStream):
                self.stream.read_to(self.at)

    send_stream = _SendStream()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a, **_k: send_stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *_a, **_k: _CopyStream())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (1 << 30, 1 << 31))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a: 0)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, _s: None, raising=False)
    monkeypatch.setattr(all2all, "_pinned_host_buffer", lambda nbytes: torch.zeros(nbytes, dtype=torch.uint8))
    monkeypatch.setattr(all2all, "_PINNED_CHUNK_BYTES", 8)  # several chunk flushes per round
    device_buffers.send_stream = send_stream
    return device_buffers


def _staged_send(staging, lengths, budget):
    """Send captures of ``lengths`` positions (4 bytes each) from a host TX cache through a sender whose NCCL device
    is ``cuda:0``; returns the captures in send order and what left on the wire, in order."""
    captures = {
        f"rr1:{i}": (torch.arange(n * 4) + 11 * i).to(torch.uint8).reshape(n, 2, 2) for i, n in enumerate(lengths)
    }
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    for sid, capture in captures.items():
        tx.put(sid, capture)
    peers = [_receiver(0, list(captures)), _sender(1, [])]
    sender = _group("sender", 1, peers, _StreamNCCL(), device="cuda:0", staging_bytes=budget)
    assert sender.send(tx) == {"tensors_sent": len(captures)}
    wire = [tensor.reshape(-1).tolist() for _, tensor in staging.send_stream.wire]
    return [capture.reshape(-1).tolist() for capture in captures.values()], wire, sender


def test_a_staged_send_reuses_two_device_buffers_however_many_rounds_it_sends(host_staging):
    captures, wire, sender = _staged_send(host_staging, [4] * 8, budget=32)

    assert sender.stats()["n_rounds"] == 4  # two 16-byte captures per round
    assert host_staging.allocations == 2  # one buffer per pipeline slot, not one per round
    assert host_staging.live_bytes() == 0  # and the send hands both back
    assert wire == captures  # no round's buffer was overwritten before its send was read


def _per_round_peak(sender, budget):
    """The device bytes the per-round allocation held at most: two adjacent rounds while they fit twice the budget,
    else each round alone (the send waits for the first)."""
    sizes = [sum(n for _, _, n in ops) for ops in sender.nccl.ops_per_fuse]
    pairs = [a + b if a + b <= 2 * budget else max(a, b) for a, b in itertools.pairwise(sizes)]
    return max(pairs or sizes)


@pytest.mark.parametrize(
    ("lengths", "budget"),
    [
        ([1, 4, 2, 4, 1, 3, 4, 2, 1], 24),  # rounds shrink and grow: buffers are sliced and regrown
        ([16, 16, 24], 96),  # rounds of 64, 64, 96 bytes: the 96-byte round replaces a 64-byte buffer
        ([24, 24], 64),  # two captures over the budget: each is sent alone
        ([24, 10, 16, 24], 80),  # a slot keeps 96 bytes while it stages 64: the next pair must not overlap it
    ],
)
def test_staged_rounds_leave_exact_and_never_hold_more_than_per_round_buffers_did(host_staging, lengths, budget):
    captures, wire, sender = _staged_send(host_staging, lengths, budget)

    assert wire == captures
    assert host_staging.peak <= _per_round_peak(sender, budget)


def _staggered(manifests, free_bytes=1 << 30):
    return [dataclasses.replace(m, stagger_rounds=True, free_bytes=free_bytes, discard=False) for m in manifests]


def _random_exchange(seed, senders, receivers, budget, receiver_budget=True):
    """Lumpy traffic: 0 to 12 captures per receiver from random senders, some empty, some larger than ``budget``,
    some shared by all receivers and asked for as slices."""
    rng = random.Random(seed)
    held = defaultdict(dict)
    needed = {rank: [] for rank in range(receivers)}
    ranges = {rank: {} for rank in range(receivers)}
    for i in range(6):
        held[rng.randrange(senders)][f"rr1:shared{i}"] = n = rng.randint(1, 12)
        for rank in range(receivers):
            needed[rank].append(f"rr1:shared{i}")
            start = rng.randint(0, n)
            ranges[rank][f"rr1:shared{i}"] = (start, rng.randint(start, n))
    for rank in range(receivers):
        for i in range(rng.randint(0, 12)):
            held[rng.randrange(senders)][f"rr1:{rank}-{i}"] = rng.choice([0, 1, 2, 3, 5, 8, budget // 4 + 1])
            needed[rank].append(f"rr1:{rank}-{i}")
        rng.shuffle(needed[rank])
    return [
        dataclasses.replace(
            _receiver(rank, needed[rank], token_ranges=ranges[rank]), staging_bytes=budget if receiver_budget else None,
        )
        for rank in range(receivers)
    ] + [
        dataclasses.replace(
            _sender(receivers + s, held[s], staging_bytes=budget), shapes={sid: [n, 2, 2] for sid, n in held[s].items()},
        )
        for s in range(senders)
    ]


def _side_loads(rounds, side):
    """Per round, the op sizes of each rank on ``side``."""
    loads = []
    for ops in rounds:
        loads.append(defaultdict(list))
        for op in ops:
            if op.nbytes:
                loads[-1][getattr(op, side)].append(op.nbytes)
    return loads


@pytest.mark.parametrize("receiver_budget", [True, False], ids=["both sides", "senders only"])
@pytest.mark.parametrize(("senders", "receivers"), [(1, 1), (1, 7), (6, 1), (3, 2), (5, 8), (8, 12)])
def test_staggered_rounds_move_the_same_ops_within_the_same_budgets(senders, receivers, receiver_budget):
    budget = 40
    moved = 0
    for seed in range(40):
        manifests = _random_exchange(seed, senders, receivers, budget, receiver_budget)
        plan, _ = _compute_plan(manifests)
        off = _plan_rounds(manifests, plan)
        on = _plan_rounds(_staggered(manifests), plan)
        moved += on != off

        flat = [op for ops in on for op in ops]
        assert Counter(flat) == Counter(plan)
        by_pair, plan_by_pair = defaultdict(list), defaultdict(list)
        for ops, pairs in ((flat, by_pair), (plan, plan_by_pair)):
            for op in ops:
                pairs[op.sender_rank, op.recv_rank].append(op)
        assert by_pair == plan_by_pair  # NCCL matches a pair's sends and receives by order
        for side in ("sender_rank", "recv_rank") if receiver_budget else ("sender_rank",):
            for loads in _side_loads(on, side):
                assert all(sum(sizes) <= budget or len(sizes) == 1 for sizes in loads.values())
        assert len(on) <= len(off)
    assert moved > 0 or receivers == 1


def _busiest(rounds, block):
    """Most 16-byte captures any ``block`` consecutive receivers take in one round."""
    return max(Counter((i, op.recv_rank // block) for i, ops in enumerate(rounds) for op in ops).values())


@pytest.mark.parametrize(
    ("senders", "each", "expected_off", "expected_on"),
    [
        # A round moves 32 captures: spread evenly, 1 per receiver and 8 per block of 8 receivers.
        (8, 1, (4, 32), (1, 8)),
        # A round moves 8 captures, 2 per block. A pair's two captures leave in different visits.
        (2, 2, (4, 8), (1, 2)),
    ],
)
def test_staggered_rounds_spread_each_round_over_the_receivers(senders, each, expected_off, expected_on):
    # Every sender holds ``each`` captures for every one of 32 receivers; the budget is four captures.
    ids = {(r, s): [f"rr1:{r}-{s}-{i}" for i in range(each)] for r in range(32) for s in range(senders)}
    manifests = [
        dataclasses.replace(_receiver(r, [sid for s in range(senders) for sid in ids[r, s]]), staging_bytes=64)
        for r in range(32)
    ] + [_sender(32 + s, [sid for r in range(32) for sid in ids[r, s]], staging_bytes=64) for s in range(senders)]
    plan, _ = _compute_plan(manifests)

    off, on = _plan_rounds(manifests, plan), _plan_rounds(_staggered(manifests), plan)

    assert len(on) == len(off) == 8 * each
    assert (_busiest(off, 1), _busiest(off, 8)) == expected_off
    assert (_busiest(on, 1), _busiest(on, 8)) == expected_on


def test_staggered_rounds_never_take_more_rounds():
    fallbacks = 0
    for seed in range(200):
        manifests = _random_exchange(seed, 5, 8, 40)
        plan, _ = _compute_plan(manifests)
        off = _plan_rounds(manifests, plan)
        alone = all2all._fill_rounds(all2all._stagger(manifests, plan), 40, receivers=True)
        assert _plan_rounds(_staggered(manifests), plan) == (alone if len(alone) <= len(off) else off)
        fallbacks += len(alone) > len(off)
    assert fallbacks > 0  # the case is covered


@pytest.mark.parametrize("older", [False, True], ids=["switch off", "older planner"])
@pytest.mark.parametrize("rank", [0, 4], ids=["receiver", "sender"])
def test_one_rank_without_the_switch_keeps_every_rank_on_the_plan_order(rank, older):
    manifests = _random_exchange(0, 3, 4, 40)
    plan, _ = _compute_plan(manifests)
    mixed = _staggered(manifests)
    mixed[rank] = dataclasses.replace(mixed[rank], stagger_rounds=False)
    if older:
        mixed[rank] = _legacy(mixed[rank], fields=())
        assert mixed[rank].stagger_rounds is False

    assert _plan_rounds(mixed, plan) == _plan_rounds(manifests, plan) != _plan_rounds(_staggered(manifests), plan)


@pytest.mark.parametrize(("value", "expected"), [(None, False), ("0", False), ("", False), ("true", False), ("1", True)])
def test_every_rank_advertises_the_stagger_switch(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(all2all.STAGGER_ROUNDS_ENV, raising=False)
    else:
        monkeypatch.setenv(all2all.STAGGER_ROUNDS_ENV, value)

    assert _group("sender", 1, [])._build_send_manifest({}).stagger_rounds is expected
    assert _group("receiver", 0, [])._build_recv_manifest([]).stagger_rounds is expected


@pytest.mark.parametrize("generating", [False, True])
def test_a_sender_that_keeps_generating_does_not_advertise_the_stagger_switch(monkeypatch, generating):
    # New captures can then evict what a retry needs, and the order decides how long a failed exchange holds a retry up.
    monkeypatch.setenv(all2all.STAGGER_ROUNDS_ENV, "1")
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20, send_while_generating=generating)
    group = _group("sender", 1, [])
    group.pg = _RecordingPG()

    with pytest.raises(Exception):  # the exchange stops once the manifest is published
        group.send(tx)

    assert group.pg.manifest.stagger_rounds is not generating


def test_a_receivers_manifest_keeps_the_ranges_as_they_were_asked():
    bounds = torch.tensor([0, 3])
    manifest = _group("receiver", 0, [])._build_recv_manifest(["rr1:a"], token_ranges={"rr1:a": tuple(bounds)})
    bounds[1] = 2

    assert manifest.token_ranges == {"rr1:a": (0, 3)}


def test_a_staged_send_puts_the_same_bytes_on_the_wire_to_each_receiver_when_staggered(monkeypatch, host_staging):
    captures = {f"rr1:{i}": (torch.arange(16) + 16 * i).to(torch.uint8).reshape(4, 2, 2) for i in range(12)}
    needed = {rank: sorted(captures)[rank::4] for rank in range(4)}
    to_receiver = {}
    for value in ("0", "1"):
        monkeypatch.setenv(all2all.STAGGER_ROUNDS_ENV, value)
        host_staging.send_stream.wire.clear()
        tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
        for sid, capture in captures.items():
            tx.put(sid, capture)
        peers = [dataclasses.replace(_receiver(r, needed[r]), stagger_rounds=value == "1", discard=False) for r in range(4)]
        sender = _group("sender", 4, [*peers, _sender(4, [])], _StreamNCCL(), device="cuda:0", staging_bytes=32)

        assert sender.send(tx) == {"tensors_sent": 12}
        assert len(tx) == 12

        assert sender.stats()["n_rounds"] == 6
        wire = [(dst, tensor.reshape(-1).tolist()) for dst, tensor in host_staging.send_stream.wire]
        to_receiver[value] = {r: [data for dst, data in wire if dst == r] for r in range(4)}
        assert to_receiver[value] == {r: [captures[sid].reshape(-1).tolist() for sid in needed[r]] for r in range(4)}
        # The switch changed the order: receiver after receiver without it, one capture per receiver in turn with it.
        assert len({dst for dst, _ in wire[:4]}) == (4 if value == "1" else 2)


def _exchange(needs, sizes, budget, free_bytes, receiver_budget=True, stagger=True):
    """Manifests with receivers 0.. asking for ``needs[rank]`` in order; ``sizes`` maps each sender to its captures'
    sizes in 4-byte positions and ``free_bytes`` each staging rank to what it reports free."""
    return [
        dataclasses.replace(
            _receiver(rank, sids), staging_bytes=budget if receiver_budget else None, free_bytes=free_bytes.get(rank),
            stagger_rounds=stagger, discard=False,
        )
        for rank, sids in enumerate(needs)
    ] + [
        dataclasses.replace(
            _sender(rank, held, staging_bytes=budget), shapes={sid: [n, 2, 2] for sid, n in held.items()},
            free_bytes=free_bytes.get(rank), stagger_rounds=stagger,
        )
        for rank, held in sizes.items()
    ]


def _sent_per_round(rounds, rank):
    return [sum(op.nbytes for op in ops if op.sender_rank == rank) for ops in rounds]


def test_staggering_never_makes_a_sender_unfit_that_fits_in_plan_order():
    needs = [["rr1:a", "rr1:b", "rr1:c"], ["rr1:d", "rr1:e", "rr1:f"]]
    sizes = {2: {"rr1:c": 5, "rr1:e": 4, "rr1:f": 3}, 3: {"rr1:a": 6, "rr1:b": 6, "rr1:d": 4}}

    def rounds(free_of_sender_2):
        manifests = _exchange(needs, sizes, 40, {0: 400, 1: 400, 2: free_of_sender_2, 3: 400})
        plan, _ = _compute_plan(manifests)
        return manifests, _plan_rounds(manifests, plan)

    manifests, tight = rounds(32)
    assert _sent_per_round(tight, 2) == [16, 12, 20]  # the plan order
    assert all2all._unfit_senders(manifests, tight) == []
    assert _sent_per_round(rounds(400)[1], 2) == [36, 12, 0]


@pytest.mark.parametrize(("free_bytes", "staggers"), [(64, False), (79, False), (80, True), (None, False)])
def test_staggering_never_needs_more_for_two_adjacent_rounds_than_a_sender_has(caplog, free_bytes, staggers):
    caplog.set_level(logging.INFO, logger=all2all.__name__)
    # Plan order: rounds of 20, 40 and 20 bytes, 60 at once. Staggered: 40 and 40, 80 at once.
    needs, sizes = [["rr1:a"], ["rr1:b"], ["rr1:c"]], {3: {"rr1:a": 5, "rr1:b": 10, "rr1:c": 5}}
    manifests = _exchange(needs, sizes, 40, {3: free_bytes}, receiver_budget=False)
    plan, _ = _compute_plan(manifests)

    assert _sent_per_round(_plan_rounds(manifests, plan), 3) == ([40, 40] if staggers else [20, 40, 20])
    assert ("plan order kept" in caplog.text) is not staggers


@pytest.mark.parametrize("free_factor", [None, 1, 1.5, 2])
def test_staggering_raises_no_ranks_memory_past_what_it_reported_free(free_factor):
    budget, used = 40, 0
    free = None if free_factor is None else int(free_factor * budget)
    for seed in range(150):
        manifests = _random_exchange(seed, 4, 6, budget)
        plan, _ = _compute_plan(manifests)
        off, on = _plan_rounds(manifests, plan), _plan_rounds(_staggered(manifests, free), plan)
        used += on != off
        for rank in range(10):
            loads = [
                [sum(op.nbytes for op in ops if rank in (op.sender_rank, op.recv_rank)) for ops in rounds]
                for rounds in (off, on)
            ]
            for need in (max, lambda sizes: max(a + b for a, b in zip(sizes, [*sizes[1:], 0]))):
                before, after = map(need, loads)
                assert after <= before or (free is not None and after <= free)
    if free_factor == 2:
        assert used > 0


def test_a_receiver_that_keeps_its_captures_on_the_device_does_not_block_staggering():
    # Without a receiver budget the order does not change what a receiver holds; it reports nothing free.
    manifests = _staggered(_random_exchange(0, 3, 4, 40, receiver_budget=False))
    for m in manifests[:4]:
        m.free_bytes = None
    plan, _ = _compute_plan(manifests)

    assert _plan_rounds(manifests, plan) == all2all._fill_rounds(all2all._stagger(manifests, plan), 40, receivers=False)


@pytest.mark.parametrize(
    ("needs", "sizes", "budget", "free_bytes"),
    [
        # Free memory below twice the budget: by the plan 68 bytes are held at once, and the staggered order does hold them.
        ([["rr1:a", "rr1:b"], ["rr1:c", "rr1:d"]], {"rr1:a": 6, "rr1:b": 6, "rr1:c": 11, "rr1:d": 10}, 40, 56),
        # The plan order's first round is refused before any transfer; no staggered round alone would be.
        ([["rr1:a", "rr1:b"], ["rr1:c"]], {"rr1:a": 1, "rr1:b": 3, "rr1:c": 2}, 16, 12),
    ],
)
def test_staggering_stays_off_when_its_rounds_do_not_fit_the_free_memory(needs, sizes, budget, free_bytes):
    manifests = _exchange(needs, {2: sizes}, budget, {0: 1 << 30, 1: 1 << 30, 2: free_bytes})
    plan, _ = _compute_plan(manifests)
    in_plan_order = all2all._fill_rounds(plan, budget, receivers=True)

    assert _plan_rounds(manifests, plan) == in_plan_order
    manifests[-1].free_bytes = 1 << 30
    assert _plan_rounds(manifests, plan) != in_plan_order


def test_a_sender_that_keeps_its_captures_on_the_device_keeps_the_plan_order(caplog):
    # It joins a chunked capture on the device before sending it, so two such captures in one round need more there.
    caplog.set_level(logging.INFO, logger=all2all.__name__)
    manifests = _staggered(_random_exchange(0, 3, 4, 40))
    plan, _ = _compute_plan(manifests)
    in_plan_order = all2all._fill_rounds(plan, 40, receivers=True)
    assert _plan_rounds(manifests, plan) != in_plan_order

    manifests[-1].staging_bytes = None
    assert _plan_rounds(manifests, plan) == in_plan_order
    assert "plan order kept" in caplog.text


@pytest.mark.parametrize("seed", range(20))
def test_the_planned_pipeline_peak_is_what_a_staged_send_holds(host_staging, seed):
    # One capture per round: each is at least half the budget. Every third exchange has captures over the budget.
    rng = random.Random(seed)
    lengths = [rng.randint(6, 25 if seed % 3 == 0 else 10) for _ in range(rng.randint(1, 9))]
    _, _, sender = _staged_send(host_staging, lengths, budget=40)
    sizes = [sum(n for _, _, n in ops) for ops in sender.nccl.ops_per_fuse]

    assert all2all._pipeline_peak(sizes, 40) == host_staging.peak


def test_reused_buffers_that_outlive_their_round_count_towards_the_peak():
    assert all2all._pipeline_peak([4, 40, 8, 4, 40], 40) == 80  # no two adjacent rounds exceed 48


def test_a_switched_off_manifest_is_pickled_without_the_new_fields():
    for manifest in (_sender(1, ["rr1:a"]), _receiver(0, ["rr1:a"])):
        assert b"stagger_rounds" not in pickle.dumps(manifest)
        assert b"check_content" not in pickle.dumps(manifest)
        assert pickle.loads(pickle.dumps(dataclasses.replace(manifest, check_content=True))).check_content is True
        assert pickle.loads(pickle.dumps(manifest)) == manifest
        switched = dataclasses.replace(manifest, stagger_rounds=True)
        assert pickle.loads(pickle.dumps(switched)).stagger_rounds is True


@pytest.mark.parametrize("value", ["0", "1"])
def test_a_staging_receiver_reports_its_free_memory_only_with_the_switch(monkeypatch, value):
    monkeypatch.setenv(all2all.STAGGER_ROUNDS_ENV, value)
    monkeypatch.setattr(all2all, "_device_free_bytes", lambda device: 5678)
    group = _group("receiver", 0, [], device="cuda:0", staging_bytes=1234)

    host = group._build_recv_manifest([], cache_device=torch.device("cpu"))
    on_device = group._build_recv_manifest([], cache_device=torch.device("cuda:0"))

    assert (host.free_bytes, on_device.free_bytes) == (5678 if value == "1" else None, None)


def _fill_rounds_by_scan(plan, budget, receivers):
    """The placement rule, trying every round from the pair's latest on."""
    rounds, load, latest = [], Counter(), {}
    for op in plan:
        ranks = (op.sender_rank, op.recv_rank) if receivers else (op.sender_rank,)
        index = latest.get(ranks, 0)
        while any(0 < load[index, rank] and load[index, rank] + op.nbytes > budget for rank in ranks):
            index += 1
        latest[ranks] = index
        for rank in ranks:
            load[index, rank] += op.nbytes
        rounds += [[] for _ in range(index + 1 - len(rounds))]
        rounds[index].append(op)
    return rounds


@pytest.mark.parametrize("receivers", [True, False])
def test_skipping_full_rounds_places_every_op_where_a_full_scan_does(receivers):
    for seed in range(100):
        manifests = _random_exchange(seed, 5, 8, 40)
        plan, _ = _compute_plan(manifests)
        for ops in (plan, all2all._stagger(manifests, plan)):
            for budget in (4, 20, 40, 100):
                assert all2all._fill_rounds(ops, budget, receivers) == _fill_rounds_by_scan(ops, budget, receivers)
