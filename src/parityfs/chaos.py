"""Deterministic chaos fault-injection suite for ParityFS."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import random
import tempfile
from collections import Counter
from collections.abc import Collection, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from parityfs.chunking.fastcdc import chunk_data
from parityfs.cluster._shard_io import hrw_rank_nodes
from parityfs.cluster.coordinator import ClusterCoordinator
from parityfs.cluster.node import ShardNodeServer
from parityfs.crypto.envelope import KeyRing
from parityfs.exceptions import ChaosError, InsufficientShardsError, ParityFSError
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import (
    ChunkDescriptor,
    ChunkingConfig,
    ErasureConfig,
    HexDigest,
    NodeStatus,
    Sha256Hex,
    ShardPlacement,
    ShardStatus,
    UtcDatetime,
    utc_now,
)
from parityfs.scrubber import BitRotScrubber

CorruptMode = Literal["disk_bitflip", "silent_bitflip", "wire_bitflip"]
DiskCorruptMode = Literal["disk_bitflip", "silent_bitflip"]


class FaultKind(StrEnum):
    """Fault event types emitted during chaos fault injection."""

    NODE_KILL_PUT = "node_kill_put"
    NODE_KILL_GET = "node_kill_get"
    DISK_BITFLIP = "disk_bitflip"
    SILENT_BITFLIP = "silent_bitflip"
    WIRE_BITFLIP = "wire_bitflip"


class KillTrigger(BaseModel):
    """Schedule killing a storage server after N matching shard requests."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    method: Literal["PUT", "GET"]
    after_requests: int = Field(default=0, ge=0)


class WireBitFlipRule(BaseModel):
    """Schedule corrupting HTTP GET response bytes for a specific shard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: HexDigest
    shard_index: int = Field(ge=0, lt=255)
    flip_count: int = Field(default=4, ge=1)
    once: bool = True


class FaultEvent(BaseModel):
    """Recorded fault-injection action observed during a chaos test."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq: int = Field(ge=0)
    kind: FaultKind
    phase: Literal["put", "at_rest", "get", "scrub"]
    node_id: str = Field(min_length=1, max_length=128)
    chunk_id: str | None = None
    shard_index: int | None = None
    flipped_offsets: tuple[int, ...] = ()
    detail: str | None = None


class ByteFlipResult(BaseModel):
    """Outcome of flipping deterministic byte offsets in a shard payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: HexDigest
    shard_index: int = Field(ge=0, lt=255)
    node_id: str = Field(min_length=1, max_length=128)
    mode: CorruptMode
    flipped_offsets: tuple[int, ...]
    original_sha256: Sha256Hex
    corrupted_sha256: Sha256Hex


class ChaosConfig(BaseModel):
    """Deterministic chaos scenario configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 0
    max_killed_nodes: int = Field(default=2, ge=0)
    bitflip_shards_per_chunk: int = Field(default=1, ge=0)
    flips_per_shard: int = Field(default=4, ge=1)
    corrupt_modes: tuple[CorruptMode, ...] = ("disk_bitflip", "silent_bitflip")
    kill_during_put: bool = True
    kill_during_get: bool = True
    verify_scrub_heal: bool = True
    allow_over_budget: bool = False

    @model_validator(mode="after")
    def _validate_modes(self) -> ChaosConfig:
        if self.bitflip_shards_per_chunk > 0 and not self.corrupt_modes:
            raise ValueError("corrupt_modes must be non-empty when bitflip_shards_per_chunk > 0")
        return self


class ChaosRunReport(BaseModel):
    """Summary of one deterministic chaos scenario execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    started_at: UtcDatetime
    finished_at: UtcDatetime
    object_key: str
    payload_bytes: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    data_shards: int = Field(ge=1)
    parity_shards: int = Field(ge=0)
    nodes_killed_put: tuple[str, ...] = ()
    nodes_killed_get: tuple[str, ...] = ()
    shards_corrupted: int = Field(ge=0)
    bytes_flipped: int = Field(ge=0)
    put_succeeded: bool
    get_succeeded: bool
    data_verified: bool
    read_repair_shards: int = Field(default=0, ge=0)
    scrub_repaired_shards: int = Field(default=0, ge=0)
    events: tuple[FaultEvent, ...] = ()
    error: str | None = None


class ChaosCampaignReport(BaseModel):
    """Aggregate summary across multiple deterministic chaos runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    runs: tuple[ChaosRunReport, ...]
    total_runs: int = Field(ge=0)
    all_verified: bool
    total_nodes_killed: int = Field(ge=0)
    total_shards_corrupted: int = Field(ge=0)
    total_bytes_flipped: int = Field(ge=0)


def derive_rng(seed: int, *parts: str | int) -> random.Random:
    """Derive a deterministic per-target PRNG independent of async task order."""
    tag = ":".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    digest = hashlib.blake2b(tag, digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def flip_bytes(
    data: bytes,
    *,
    rng: random.Random,
    flip_count: int = 1,
) -> tuple[bytes, tuple[int, ...]]:
    """Flip ``min(flip_count, len(data))`` distinct byte offsets deterministically."""
    if isinstance(flip_count, bool) or not isinstance(flip_count, int) or flip_count < 1:
        raise ChaosError(f"flip_count must be an integer >= 1, got {flip_count!r}")
    if not data:
        raise ChaosError("cannot flip bytes in an empty payload")

    count = min(flip_count, len(data))
    offsets = sorted(rng.sample(range(len(data)), count))
    buf = bytearray(data)
    for offset in offsets:
        mask = rng.randrange(1, 256)
        buf[offset] ^= mask
    return bytes(buf), tuple(offsets)


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
        os.replace(tmp_path, target)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def flip_shard_bytes(
    server: ShardNodeServer,
    chunk_id: str,
    shard_index: int,
    *,
    rng: random.Random,
    flip_count: int = 4,
    mode: DiskCorruptMode = "disk_bitflip",
) -> ByteFlipResult:
    """Flip random bytes in an on-disk shard on ``server`` using ``rng``."""
    if mode not in ("disk_bitflip", "silent_bitflip"):
        raise ChaosError(f"unsupported disk corruption mode {mode!r}")

    shard_path = server.store.shard_path(chunk_id, shard_index)
    if not shard_path.is_file():
        raise ChaosError(f"shard ({chunk_id}, {shard_index}) not present on {server.node_id!r}")

    raw = shard_path.read_bytes()
    if not raw:
        raise ChaosError(f"shard ({chunk_id}, {shard_index}) on {server.node_id!r} is empty")

    original_sha = hashlib.sha256(raw).hexdigest()
    corrupted, offsets = flip_bytes(raw, rng=rng, flip_count=flip_count)
    corrupted_sha = hashlib.sha256(corrupted).hexdigest()

    if mode == "disk_bitflip":
        _atomic_write_bytes(shard_path, corrupted)
    else:
        server.store.put_shard(chunk_id, shard_index, corrupted)

    return ByteFlipResult(
        chunk_id=chunk_id,
        shard_index=shard_index,
        node_id=server.node_id,
        mode=mode,
        flipped_offsets=offsets,
        original_sha256=original_sha,
        corrupted_sha256=corrupted_sha,
    )


def _select_chunk_corruption_plan(
    desc: ChunkDescriptor,
    *,
    seed: int,
    requested_count: int,
    modes: Sequence[CorruptMode],
    dead_node_ids: Collection[str] = (),
    exclude_node_ids: Collection[str] = (),
    max_total_faults: int | None = None,
) -> list[tuple[ShardPlacement, CorruptMode]]:
    """Deterministically pick up to ``requested_count`` healthy shards and modes for one chunk."""
    if requested_count <= 0:
        return []

    dead = set(dead_node_ids)
    excluded = set(exclude_node_ids)
    already_faulted = sum(
        1 for p in desc.shards if p.node_id in dead or p.status != ShardStatus.HEALTHY
    )
    if max_total_faults is not None:
        target_count = min(requested_count, max(0, max_total_faults - already_faulted))
    else:
        target_count = requested_count

    if target_count <= 0:
        return []

    eligible = sorted(
        (
            p
            for p in desc.shards
            if p.node_id not in excluded
            and p.node_id not in dead
            and p.status == ShardStatus.HEALTHY
            and p.size_bytes > 0
        ),
        key=lambda p: (1 if p.is_parity else 0, p.shard_index),
    )
    if not eligible:
        return []

    chunk_rng = derive_rng(seed, "corrupt", desc.chunk_id)
    chosen = _pick_placements(eligible, min(target_count, len(eligible)), chunk_rng)
    return [(placement, chunk_rng.choice(list(modes))) for placement in chosen]


def corrupt_object_shards(
    catalog: MetadataCatalog,
    servers: Sequence[ShardNodeServer],
    object_key: str,
    *,
    seed: int = 0,
    shards_per_chunk: int = 1,
    flips_per_shard: int = 4,
    modes: Sequence[DiskCorruptMode] = ("disk_bitflip", "silent_bitflip"),
    exclude_node_ids: Collection[str] = (),
    dead_node_ids: Collection[str] = (),
    max_total_faults_per_chunk: int | None = None,
) -> list[ByteFlipResult]:
    """Deterministically corrupt up to ``shards_per_chunk`` shards for each chunk of an object."""
    if shards_per_chunk < 0:
        raise ChaosError("shards_per_chunk must be >= 0")
    if not modes and shards_per_chunk > 0:
        raise ChaosError("modes must not be empty when shards_per_chunk > 0")
    if shards_per_chunk == 0:
        return []

    server_map = {s.node_id: s for s in servers}
    known_nodes = set(server_map)
    inspection = catalog.inspect_manifest(object_key)
    extra_excluded = set(exclude_node_ids) | {
        p.node_id
        for desc in inspection.chunks.values()
        for p in desc.shards
        if p.node_id not in known_nodes
    }
    results: list[ByteFlipResult] = []

    for chunk_id in sorted(inspection.chunks):
        plan = _select_chunk_corruption_plan(
            inspection.chunks[chunk_id],
            seed=seed,
            requested_count=shards_per_chunk,
            modes=modes,
            dead_node_ids=dead_node_ids,
            exclude_node_ids=extra_excluded,
            max_total_faults=max_total_faults_per_chunk,
        )
        for placement, mode in plan:
            if mode not in ("disk_bitflip", "silent_bitflip"):
                raise ChaosError(f"unsupported disk corruption mode {mode!r}")
            shard_rng = derive_rng(seed, "flip", chunk_id, placement.shard_index)
            results.append(
                flip_shard_bytes(
                    server_map[placement.node_id],
                    chunk_id,
                    placement.shard_index,
                    rng=shard_rng,
                    flip_count=flips_per_shard,
                    mode=mode,
                )
            )

    return results


def _pick_placements(
    eligible: Sequence[ShardPlacement],
    count: int,
    rng: random.Random,
) -> list[ShardPlacement]:
    data_pool = [p for p in eligible if not p.is_parity]
    parity_pool = [p for p in eligible if p.is_parity]
    picked: list[ShardPlacement] = []
    if data_pool:
        take_data = min(count, len(data_pool))
        picked.extend(rng.sample(data_pool, take_data))
    remaining = count - len(picked)
    if remaining > 0 and parity_pool:
        picked.extend(rng.sample(parity_pool, min(remaining, len(parity_pool))))
    return sorted(picked, key=lambda p: p.shard_index)


def _parse_shard_path(path: str) -> tuple[str, int] | None:
    parts = path.strip("/").split("/")
    if len(parts) != 3 or parts[0] != "shards":
        return None
    try:
        return parts[1], int(parts[2])
    except ValueError:
        return None


class ChaosHttpTransport(httpx.AsyncBaseTransport):
    """Async httpx transport injecting deterministic server kills and wire bit-flips."""

    def __init__(
        self,
        servers: Sequence[ShardNodeServer],
        *,
        seed: int = 0,
        inner: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not servers:
            raise ChaosError("ChaosHttpTransport requires at least one ShardNodeServer")
        servers_by_id: dict[str, ShardNodeServer] = {}
        for server in servers:
            if server.node_id in servers_by_id:
                raise ChaosError(f"duplicate server node_id {server.node_id!r}")
            servers_by_id[server.node_id] = server
        self._servers_by_id = servers_by_id
        self._seed = seed
        self._inner = inner if inner is not None else httpx.AsyncHTTPTransport()
        self._owns_inner = inner is None

        self._kill_triggers: dict[tuple[str, str], KillTrigger] = {}
        self._wire_flips: dict[tuple[str, int], WireBitFlipRule] = {}
        self._request_counts: dict[tuple[str, str], int] = {}
        self._in_flight: dict[str, int] = {s.node_id: 0 for s in servers}
        self._in_flight_idle: dict[str, asyncio.Event] = {}
        self._node_locks: dict[str, asyncio.Lock] = {}
        self._stop_tasks: dict[str, asyncio.Task[None]] = {}
        self._killed_nodes: set[str] = set()
        self._events: list[FaultEvent] = []
        self._seq = 0
        self._seq_lock = asyncio.Lock()

        for node_id in self._servers_by_id:
            ev = asyncio.Event()
            ev.set()
            self._in_flight_idle[node_id] = ev
            self._node_locks[node_id] = asyncio.Lock()

    @property
    def events(self) -> tuple[FaultEvent, ...]:
        """Recorded fault events in trigger order."""
        return tuple(self._events)

    @property
    def killed_nodes(self) -> tuple[str, ...]:
        """Sorted node IDs stopped by this transport."""
        return tuple(sorted(self._killed_nodes))

    def arm_kills(self, triggers: Sequence[KillTrigger]) -> None:
        """Register deterministic mid-transfer kill triggers."""
        for trigger in triggers:
            if trigger.node_id not in self._servers_by_id:
                raise ChaosError(f"unknown node_id {trigger.node_id!r} in KillTrigger")
            self._kill_triggers[(trigger.node_id, trigger.method)] = trigger

    def arm_wire_flips(self, rules: Sequence[WireBitFlipRule]) -> None:
        """Register deterministic wire byte-flip rules on shard GET responses."""
        for rule in rules:
            self._wire_flips[(rule.chunk_id.lower(), rule.shard_index)] = rule

    def clear(self) -> None:
        """Reset armed triggers and per-node request/kill state while keeping history if needed."""
        self._kill_triggers.clear()
        self._wire_flips.clear()
        self._request_counts.clear()
        self._stop_tasks.clear()
        self._killed_nodes.clear()
        for node_id in self._servers_by_id:
            self._in_flight[node_id] = 0
            self._in_flight_idle[node_id].set()

    def clear_events(self) -> None:
        """Clear accumulated FaultEvent records."""
        self._events.clear()
        self._seq = 0

    def _resolve_node_id(self, request: httpx.Request) -> str | None:
        req_host = (request.url.host or "").strip("[]")
        req_port = request.url.port
        for server in self._servers_by_id.values():
            srv_host = server.config.host.strip("[]")
            if srv_host == req_host and server.port == req_port and server.port > 0:
                return server.node_id
        return None

    async def _append_event(
        self,
        *,
        kind: FaultKind,
        phase: Literal["put", "at_rest", "get", "scrub"],
        node_id: str,
        chunk_id: str | None = None,
        shard_index: int | None = None,
        flipped_offsets: tuple[int, ...] = (),
        detail: str | None = None,
    ) -> None:
        async with self._seq_lock:
            seq = self._seq
            self._seq += 1
            self._events.append(
                FaultEvent(
                    seq=seq,
                    kind=kind,
                    phase=phase,
                    node_id=node_id,
                    chunk_id=chunk_id,
                    shard_index=shard_index,
                    flipped_offsets=flipped_offsets,
                    detail=detail,
                )
            )

    async def _stop_node_after_inflight(
        self,
        node_id: str,
        trigger: KillTrigger,
        chunk_id: str,
        shard_index: int,
    ) -> None:
        idle_event = self._in_flight_idle[node_id]
        await idle_event.wait()
        server = self._servers_by_id[node_id]
        if server.is_running:
            await server.stop()
        kind = FaultKind.NODE_KILL_PUT if trigger.method == "PUT" else FaultKind.NODE_KILL_GET
        phase: Literal["put", "get"] = "put" if trigger.method == "PUT" else "get"
        await self._append_event(
            kind=kind,
            phase=phase,
            node_id=node_id,
            chunk_id=chunk_id,
            shard_index=shard_index,
            detail=f"stopped after {trigger.after_requests} {trigger.method} shard request(s)",
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Intercept shard HTTP transfers to inject server kills and wire bit-flips."""
        node_id = self._resolve_node_id(request)
        parsed = _parse_shard_path(request.url.path)
        if node_id is None or parsed is None:
            return await self._inner.handle_async_request(request)

        chunk_id, shard_index = parsed
        method = request.method.upper()
        node_lock = self._node_locks[node_id]
        stop_task: asyncio.Task[None] | None = None

        async with node_lock:
            if node_id in self._stop_tasks:
                stop_task = self._stop_tasks[node_id]
            elif method in ("PUT", "GET"):
                trigger = self._kill_triggers.get((node_id, method))
                if trigger is not None:
                    seen = self._request_counts.get((node_id, method), 0)
                    if seen >= trigger.after_requests:
                        self._killed_nodes.add(node_id)
                        stop_task = asyncio.create_task(
                            self._stop_node_after_inflight(node_id, trigger, chunk_id, shard_index)
                        )
                        self._stop_tasks[node_id] = stop_task
                    else:
                        self._request_counts[(node_id, method)] = seen + 1

            if stop_task is None:
                self._in_flight[node_id] += 1
                self._in_flight_idle[node_id].clear()

        if stop_task is not None:
            await stop_task
            raise httpx.ConnectError(
                f"chaos killed node {node_id!r} mid-{method} transfer",
                request=request,
            )

        try:
            response = await self._inner.handle_async_request(request)
        finally:
            async with node_lock:
                remaining = max(0, self._in_flight[node_id] - 1)
                self._in_flight[node_id] = remaining
                if remaining == 0:
                    self._in_flight_idle[node_id].set()

        if method == "GET" and response.status_code == 200:
            key = (chunk_id.lower(), shard_index)
            rule = self._wire_flips.get(key)
            if rule is not None:
                raw_body = await response.aread()
                await response.aclose()
                if len(raw_body) > 0:
                    if rule.once:
                        self._wire_flips.pop(key, None)
                    wire_rng = derive_rng(self._seed, "wire", key[0], shard_index)
                    corrupted, offsets = flip_bytes(
                        raw_body,
                        rng=wire_rng,
                        flip_count=rule.flip_count,
                    )
                    await self._append_event(
                        kind=FaultKind.WIRE_BITFLIP,
                        phase="get",
                        node_id=node_id,
                        chunk_id=chunk_id,
                        shard_index=shard_index,
                        flipped_offsets=offsets,
                        detail="flipped response bytes in transit",
                    )
                    return httpx.Response(
                        status_code=response.status_code,
                        headers=response.headers,
                        content=corrupted,
                        request=request,
                    )
                return httpx.Response(
                    status_code=response.status_code,
                    headers=response.headers,
                    content=raw_body,
                    request=request,
                )

        return response

    async def aclose(self) -> None:
        """Wait for any pending node stops and close the inner transport."""
        pending = list(self._stop_tasks.values())
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if self._owns_inner:
            await self._inner.aclose()


class ChaosSuite:
    """Deterministic chaos runner exercising server kills, byte flips, recovery, and scrubbing."""

    def __init__(
        self,
        catalog: MetadataCatalog,
        servers: Sequence[ShardNodeServer],
        keyring: KeyRing,
        *,
        erasure: ErasureConfig | None = None,
        chunking: ChunkingConfig | None = None,
        seed: int = 0,
    ) -> None:
        if not servers:
            raise ChaosError("ChaosSuite requires at least one ShardNodeServer")
        self._catalog = catalog
        self._servers = list(servers)
        self._servers_by_id = {s.node_id: s for s in self._servers}
        self._keyring = keyring
        self._erasure = erasure or ErasureConfig()
        self._chunking = chunking or ChunkingConfig()
        self._seed = seed

    async def _ensure_all_online(self) -> None:
        await asyncio.gather(*(s.start() for s in self._servers if not s.is_running))
        for server in self._servers:
            self._catalog.register_node(server.to_node_record(NodeStatus.ONLINE))

    def _plan_put_triggers(
        self,
        payload: bytes,
        *,
        cfg: ChaosConfig,
        rng: random.Random,
        allow_degraded_writes: bool,
    ) -> list[KillTrigger]:
        if not cfg.kill_during_put or not payload or cfg.max_killed_nodes == 0:
            return []

        n = len(self._servers)
        k = self._erasure.data_shards
        m = self._erasure.parity_shards
        if cfg.allow_over_budget:
            budget = min(cfg.max_killed_nodes, n)
        elif allow_degraded_writes:
            budget = min(cfg.max_killed_nodes, m, max(0, n - k))
        else:
            budget = min(cfg.max_killed_nodes, m, max(0, n - (k + m)))

        if budget <= 0:
            return []

        online_nodes = self._catalog.list_nodes(NodeStatus.ONLINE)
        chunks = chunk_data(payload, self._chunking)
        unique_cids = sorted({self._keyring.compute_address(c.data) for c in chunks})
        put_counts: Counter[str] = Counter()
        for cid in unique_cids:
            for node in hrw_rank_nodes(cid, online_nodes)[: k + m]:
                put_counts[node.node_id] += 1

        eligible_nodes = sorted(put_counts)
        chosen = rng.sample(eligible_nodes, min(budget, len(eligible_nodes)))
        triggers: list[KillTrigger] = []
        for nid in sorted(chosen):
            count = put_counts[nid]
            after = rng.randrange(0, count) if count > 1 else 0
            triggers.append(KillTrigger(node_id=nid, method="PUT", after_requests=after))
        return triggers

    def _plan_get_faults(
        self,
        descriptors: Sequence[ChunkDescriptor],
        *,
        cfg: ChaosConfig,
        rng: random.Random,
        already_dead_nodes: set[str],
    ) -> tuple[list[KillTrigger], dict[str, list[tuple[ShardPlacement, CorruptMode]]]]:
        m = self._erasure.parity_shards
        node_chunk_hits: Counter[str] = Counter()
        node_data_hits: Counter[str] = Counter()

        for desc in descriptors:
            for placement in desc.shards:
                if placement.node_id in already_dead_nodes:
                    continue
                if placement.status != ShardStatus.HEALTHY:
                    continue
                node_chunk_hits[placement.node_id] += 1
                if not placement.is_parity:
                    node_data_hits[placement.node_id] += 1

        kill_nodes: list[str] = []
        if cfg.kill_during_get and cfg.max_killed_nodes > 0:
            if cfg.allow_over_budget:
                get_kill_budget = min(cfg.max_killed_nodes, len(node_chunk_hits))
            elif m == 0:
                get_kill_budget = 0
            elif cfg.bitflip_shards_per_chunk > 0 and m >= 2:
                get_kill_budget = min(cfg.max_killed_nodes, max(1, m - cfg.bitflip_shards_per_chunk))
            elif cfg.bitflip_shards_per_chunk > 0:
                get_kill_budget = min(cfg.max_killed_nodes, m)
            else:
                get_kill_budget = min(cfg.max_killed_nodes, m)

            candidates = sorted(node_data_hits) if node_data_hits else sorted(node_chunk_hits)
            if get_kill_budget > 0 and candidates:
                kill_nodes = sorted(rng.sample(candidates, min(get_kill_budget, len(candidates))))

        kill_set = set(kill_nodes)
        kill_triggers: list[KillTrigger] = []
        for nid in kill_nodes:
            hits = node_data_hits.get(nid, 0) or node_chunk_hits.get(nid, 1)
            after = rng.randrange(0, hits) if hits > 1 else 0
            kill_triggers.append(KillTrigger(node_id=nid, method="GET", after_requests=after))

        corrupt_plan: dict[str, list[tuple[ShardPlacement, CorruptMode]]] = {}
        if cfg.bitflip_shards_per_chunk > 0:
            max_faults = None if cfg.allow_over_budget else m
            for desc in sorted(descriptors, key=lambda d: d.chunk_id):
                plan = _select_chunk_corruption_plan(
                    desc,
                    seed=cfg.seed,
                    requested_count=cfg.bitflip_shards_per_chunk,
                    modes=cfg.corrupt_modes,
                    dead_node_ids=already_dead_nodes | kill_set,
                    max_total_faults=max_faults,
                )
                if plan:
                    corrupt_plan[desc.chunk_id] = plan

        return kill_triggers, corrupt_plan

    def _inject_at_rest_corruptions(
        self,
        corrupt_plan: dict[str, list[tuple[ShardPlacement, CorruptMode]]],
        *,
        cfg: ChaosConfig,
        seq_start: int,
    ) -> tuple[list[WireBitFlipRule], list[FaultEvent], int, int]:
        wire_rules: list[WireBitFlipRule] = []
        disk_events: list[FaultEvent] = []
        shards_corrupted = 0
        bytes_flipped = 0
        seq = seq_start

        for chunk_id, targets in corrupt_plan.items():
            for placement, mode in targets:
                if mode == "wire_bitflip":
                    wire_rules.append(
                        WireBitFlipRule(
                            chunk_id=chunk_id,
                            shard_index=placement.shard_index,
                            flip_count=cfg.flips_per_shard,
                            once=True,
                        )
                    )
                    continue

                shard_rng = derive_rng(cfg.seed, "flip", chunk_id, placement.shard_index)
                flip_res = flip_shard_bytes(
                    self._servers_by_id[placement.node_id],
                    chunk_id,
                    placement.shard_index,
                    rng=shard_rng,
                    flip_count=cfg.flips_per_shard,
                    mode=mode,
                )
                shards_corrupted += 1
                bytes_flipped += len(flip_res.flipped_offsets)
                disk_events.append(
                    FaultEvent(
                        seq=seq,
                        kind=(
                            FaultKind.DISK_BITFLIP
                            if mode == "disk_bitflip"
                            else FaultKind.SILENT_BITFLIP
                        ),
                        phase="at_rest",
                        node_id=placement.node_id,
                        chunk_id=chunk_id,
                        shard_index=placement.shard_index,
                        flipped_offsets=flip_res.flipped_offsets,
                        detail=f"at-rest {mode}",
                    )
                )
                seq += 1

        return wire_rules, disk_events, shards_corrupted, bytes_flipped

    async def _verify_scrub_heal(
        self,
        coord: ClusterCoordinator,
        http_client: httpx.AsyncClient,
        object_key: str,
        payload: bytes,
    ) -> tuple[int, bool, str | None]:
        await self._ensure_all_online()
        await coord.health_check()
        async with BitRotScrubber(
            self._catalog,
            keyring=self._keyring,
            http_client=http_client,
        ) as scrubber:
            scrub_report = await scrubber.run_once()
            repaired = scrub_report.shards_repaired + scrub_report.shards_relocated
            if scrub_report.repair_failures > 0 or scrub_report.chunks_unrecoverable > 0:
                return (
                    repaired,
                    False,
                    f"scrubber failures={scrub_report.repair_failures}, "
                    f"unrecoverable={scrub_report.chunks_unrecoverable}",
                )
        if await coord.get_object(object_key) != payload:
            return repaired, False, "post-scrub verification mismatch"
        return repaired, True, None

    async def run_scenario(
        self,
        object_key: str,
        payload: bytes,
        *,
        config: ChaosConfig | None = None,
        allow_degraded_writes: bool = False,
        auto_read_repair: bool = True,
        overwrite: bool = True,
    ) -> ChaosRunReport:
        """Execute a deterministic PUT/at-rest/GET/scrub fault-injection run."""
        cfg = config or ChaosConfig(seed=self._seed)
        started_at = utc_now()
        rng = derive_rng(cfg.seed, "scenario", object_key)

        await self._ensure_all_online()

        transport = ChaosHttpTransport(self._servers, seed=cfg.seed)
        events: list[FaultEvent] = []
        seq_offset = 0
        nodes_killed_put: tuple[str, ...] = ()
        nodes_killed_get: tuple[str, ...] = ()
        shards_corrupted = 0
        bytes_flipped = 0
        chunk_count = 0
        put_succeeded = False
        get_succeeded = False
        data_verified = False
        read_repair_shards = 0
        scrub_repaired_shards = 0
        error_msg: str | None = None

        try:
            put_triggers = self._plan_put_triggers(
                payload,
                cfg=cfg,
                rng=rng,
                allow_degraded_writes=allow_degraded_writes,
            )
            transport.arm_kills(put_triggers)

            async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
                async with ClusterCoordinator(
                    self._catalog,
                    self._keyring,
                    erasure=self._erasure,
                    chunking=self._chunking,
                    http_client=client,
                    allow_degraded_writes=allow_degraded_writes,
                    auto_read_repair=auto_read_repair,
                ) as coord:
                    try:
                        await coord.put_object(
                            object_key,
                            payload,
                            overwrite=overwrite,
                        )
                        put_succeeded = True
                    except ParityFSError as exc:
                        error_msg = str(exc)

                    nodes_killed_put = transport.killed_nodes
                    for ev in transport.events:
                        events.append(ev.model_copy(update={"seq": seq_offset}))
                        seq_offset += 1
                    transport.clear()
                    transport.clear_events()

                    if not put_succeeded:
                        return ChaosRunReport(
                            seed=cfg.seed,
                            started_at=started_at,
                            finished_at=utc_now(),
                            object_key=object_key,
                            payload_bytes=len(payload),
                            chunk_count=0,
                            data_shards=self._erasure.data_shards,
                            parity_shards=self._erasure.parity_shards,
                            nodes_killed_put=nodes_killed_put,
                            nodes_killed_get=(),
                            shards_corrupted=0,
                            bytes_flipped=0,
                            put_succeeded=False,
                            get_succeeded=False,
                            data_verified=False,
                            events=tuple(events),
                            error=error_msg,
                        )

                    inspection = self._catalog.inspect_manifest(object_key)
                    descriptors = sorted(inspection.chunks.values(), key=lambda d: d.chunk_id)
                    chunk_count = len(descriptors)

                    # Restart PUT-killed nodes before GET when all shards were placed on spares
                    if cfg.kill_during_get and nodes_killed_put:
                        all_healthy = all(
                            p.status == ShardStatus.HEALTHY
                            for desc in descriptors
                            for p in desc.shards
                        )
                        if all_healthy:
                            await asyncio.gather(
                                *(
                                    self._servers_by_id[nid].start()
                                    for nid in nodes_killed_put
                                    if not self._servers_by_id[nid].is_running
                                )
                            )
                            await coord.health_check()

                    already_dead = {
                        s.node_id for s in self._servers if not s.is_running
                    }
                    get_triggers, corrupt_plan = self._plan_get_faults(
                        descriptors,
                        cfg=cfg,
                        rng=rng,
                        already_dead_nodes=already_dead,
                    )

                    wire_rules, disk_events, shards_corrupted, bytes_flipped = (
                        self._inject_at_rest_corruptions(
                            corrupt_plan,
                            cfg=cfg,
                            seq_start=seq_offset,
                        )
                    )
                    events.extend(disk_events)
                    seq_offset += len(disk_events)

                    transport.arm_kills(get_triggers)
                    transport.arm_wire_flips(wire_rules)

                    try:
                        recovered, rr_report = await coord.get_object_with_report(object_key)
                        get_succeeded = True
                        data_verified = recovered == payload
                        read_repair_shards = rr_report.shards_repaired + rr_report.shards_relocated
                        if not data_verified:
                            error_msg = "recovered payload mismatch"
                    except ParityFSError as exc:
                        error_msg = str(exc)

                    nodes_killed_get = transport.killed_nodes
                    for ev in transport.events:
                        if ev.kind == FaultKind.WIRE_BITFLIP:
                            shards_corrupted += 1
                            bytes_flipped += len(ev.flipped_offsets)
                        events.append(ev.model_copy(update={"seq": seq_offset}))
                        seq_offset += 1
                    transport.clear()
                    transport.clear_events()

                    if cfg.verify_scrub_heal and get_succeeded and data_verified:
                        scrub_repaired_shards, data_verified, scrub_err = (
                            await self._verify_scrub_heal(coord, client, object_key, payload)
                        )
                        if scrub_err is not None:
                            error_msg = scrub_err
        finally:
            await transport.aclose()
            await self._ensure_all_online()

        return ChaosRunReport(
            seed=cfg.seed,
            started_at=started_at,
            finished_at=utc_now(),
            object_key=object_key,
            payload_bytes=len(payload),
            chunk_count=chunk_count,
            data_shards=self._erasure.data_shards,
            parity_shards=self._erasure.parity_shards,
            nodes_killed_put=nodes_killed_put,
            nodes_killed_get=nodes_killed_get,
            shards_corrupted=shards_corrupted,
            bytes_flipped=bytes_flipped,
            put_succeeded=put_succeeded,
            get_succeeded=get_succeeded,
            data_verified=data_verified,
            read_repair_shards=read_repair_shards,
            scrub_repaired_shards=scrub_repaired_shards,
            events=tuple(events),
            error=error_msg,
        )

    async def run_campaign(
        self,
        objects: dict[str, bytes],
        *,
        seeds: Sequence[int] = (1, 2, 3),
        base_config: ChaosConfig | None = None,
        allow_degraded_writes: bool = False,
    ) -> ChaosCampaignReport:
        """Execute deterministic chaos runs across multiple objects and PRNG seeds."""
        if not objects:
            raise ChaosError("objects mapping must not be empty")
        if not seeds:
            raise ChaosError("seeds sequence must not be empty")

        template = base_config or ChaosConfig(seed=self._seed)
        runs: list[ChaosRunReport] = []
        for seed in seeds:
            for key in sorted(objects):
                run_cfg = template.model_copy(update={"seed": seed})
                report = await self.run_scenario(
                    key,
                    objects[key],
                    config=run_cfg,
                    allow_degraded_writes=allow_degraded_writes,
                    overwrite=True,
                )
                runs.append(report)

        return ChaosCampaignReport(
            runs=tuple(runs),
            total_runs=len(runs),
            all_verified=all(r.put_succeeded and r.get_succeeded and r.data_verified for r in runs),
            total_nodes_killed=sum(len(r.nodes_killed_put) + len(r.nodes_killed_get) for r in runs),
            total_shards_corrupted=sum(r.shards_corrupted for r in runs),
            total_bytes_flipped=sum(r.bytes_flipped for r in runs),
        )
