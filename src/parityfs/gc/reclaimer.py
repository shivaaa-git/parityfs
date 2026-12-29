"""Two-phase crash-safe mark-and-sweep garbage collector with tombstone grace epochs."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

import httpx
from pydantic import BaseModel, ConfigDict, Field

from parityfs.cluster._shard_io import delete_remote_shard
from parityfs.cluster.node import ShardMetadata
from parityfs.exceptions import GCError
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import (
    GCCandidateRecord,
    GCCandidateShard,
    GCCandidateState,
    GCRunPhase,
    NodeRecord,
    NodeStatus,
    utc_now,
)


class MarkResult(BaseModel):
    """Output of Phase 1 (Mark): expired tombstone purge and candidate checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    phase: GCRunPhase
    current_epoch: int = Field(ge=1)
    cutoff_epoch: int = Field(ge=1)
    grace_epochs: int = Field(ge=0)
    tombstones_purged: int = Field(default=0, ge=0)
    chunks_marked: int = Field(default=0, ge=0)
    marked_chunk_ids: tuple[str, ...] = ()


class SweepResult(BaseModel):
    """Output of Phase 2 (Sweep): physical shard deletion and catalog finalization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    runs_processed: int = Field(default=0, ge=0)
    runs_completed: int = Field(default=0, ge=0)
    chunks_swept: int = Field(default=0, ge=0)
    chunks_superseded: int = Field(default=0, ge=0)
    chunks_deferred: int = Field(default=0, ge=0)
    shards_deleted: int = Field(default=0, ge=0)
    bytes_reclaimed: int = Field(default=0, ge=0)
    errors: tuple[str, ...] = ()


class OrphanSweepResult(BaseModel):
    """Summary of orphaned shard cleanup across storage nodes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    nodes_scanned: int = Field(default=0, ge=0)
    shards_scanned: int = Field(default=0, ge=0)
    orphans_deleted: int = Field(default=0, ge=0)
    bytes_reclaimed: int = Field(default=0, ge=0)
    errors: tuple[str, ...] = ()


class GCReport(BaseModel):
    """Combined report from a full mark-and-sweep garbage collection cycle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    resumed_sweep: SweepResult | None = None
    mark: MarkResult
    sweep: SweepResult
    orphan_sweep: OrphanSweepResult | None = None

    @property
    def tombstones_purged(self) -> int:
        """Number of expired tombstones purged during the mark phase."""
        return self.mark.tombstones_purged

    @property
    def chunks_swept(self) -> int:
        """Total chunks reclaimed across resumed and current sweep phases."""
        resumed = self.resumed_sweep.chunks_swept if self.resumed_sweep else 0
        return resumed + self.sweep.chunks_swept

    @property
    def shards_deleted(self) -> int:
        """Total physical shards removed across sweeps and optional orphan cleanup."""
        resumed = self.resumed_sweep.shards_deleted if self.resumed_sweep else 0
        orphans = self.orphan_sweep.orphans_deleted if self.orphan_sweep else 0
        return resumed + self.sweep.shards_deleted + orphans

    @property
    def bytes_reclaimed(self) -> int:
        """Total shard payload bytes reclaimed across sweeps and orphan cleanup."""
        resumed = self.resumed_sweep.bytes_reclaimed if self.resumed_sweep else 0
        orphans = self.orphan_sweep.bytes_reclaimed if self.orphan_sweep else 0
        return resumed + self.sweep.bytes_reclaimed + orphans


@dataclass(frozen=True, slots=True)
class _CandidateSweepOutcome:
    swept: int = 0
    superseded: int = 0
    deferred: int = 0
    shards_deleted: int = 0
    bytes_reclaimed: int = 0
    errors: tuple[str, ...] = ()


class MarkSweepReclaimer:
    """Two-phase crash-safe garbage collector respecting tombstone grace epochs."""

    def __init__(
        self,
        catalog: MetadataCatalog,
        *,
        grace_epochs: int = 1,
        http_client: httpx.AsyncClient | None = None,
        request_timeout: float = 10.0,
        max_concurrency: int = 16,
        ignore_unreachable_nodes: bool = False,
        batch_size: int = 500,
    ) -> None:
        if grace_epochs < 0:
            raise GCError("grace_epochs must be >= 0")
        if request_timeout <= 0:
            raise GCError("request_timeout must be > 0")
        if max_concurrency < 1:
            raise GCError("max_concurrency must be >= 1")
        if batch_size < 1:
            raise GCError("batch_size must be >= 1")

        self._catalog = catalog
        self._grace_epochs = grace_epochs
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(timeout=request_timeout)
        )
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._ignore_unreachable_nodes = ignore_unreachable_nodes
        self._batch_size = batch_size
        self._closed = False

    async def __aenter__(self) -> MarkSweepReclaimer:
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the reclaimer's owned httpx.AsyncClient if created internally."""
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def mark(
        self,
        *,
        before_epoch: int | None = None,
        grace_epochs: int | None = None,
        max_chunks: int | None = None,
        reconcile_ref_counts: bool = True,
    ) -> MarkResult:
        """Phase 1: purge expired tombstones, reconcile reachability, and persist candidates."""
        self._ensure_open()
        effective_grace = self._grace_epochs if grace_epochs is None else grace_epochs
        if effective_grace < 0:
            raise GCError("grace_epochs must be >= 0")
        if before_epoch is not None and before_epoch < 1:
            raise GCError("before_epoch must be >= 1")
        if max_chunks is not None and max_chunks < 1:
            raise GCError("max_chunks must be >= 1")

        current_epoch = self._catalog.current_epoch()
        run_rec, marked_ids = self._catalog.begin_gc_mark(
            grace_epochs=effective_grace,
            before_epoch=before_epoch,
            max_chunks=max_chunks,
            reconcile_ref_counts=reconcile_ref_counts,
        )
        return MarkResult(
            run_id=run_rec.run_id,
            phase=run_rec.phase,
            current_epoch=current_epoch,
            cutoff_epoch=run_rec.cutoff_epoch,
            grace_epochs=run_rec.grace_epochs,
            tombstones_purged=run_rec.tombstones_purged,
            chunks_marked=run_rec.chunks_marked,
            marked_chunk_ids=marked_ids,
        )

    async def sweep(
        self,
        *,
        run_id: str | None = None,
        ignore_unreachable_nodes: bool | None = None,
    ) -> SweepResult:
        """Phase 2: idempotently delete physical shards and finalize swept chunks."""
        self._ensure_open()
        effective_ignore = (
            self._ignore_unreachable_nodes
            if ignore_unreachable_nodes is None
            else ignore_unreachable_nodes
        )

        if run_id is not None:
            single = self._catalog.get_gc_run(run_id)
            if single is None:
                raise GCError(f"GC run {run_id!r} not found")
            target_runs = [single] if single.phase != GCRunPhase.COMPLETED else []
        else:
            target_runs = self._catalog.list_gc_runs(phase=GCRunPhase.SWEEPING)

        if not target_runs:
            return SweepResult()

        nodes_by_id = {node.node_id: node for node in self._catalog.list_nodes()}
        runs_completed = 0
        chunks_swept = 0
        chunks_superseded = 0
        chunks_deferred = 0
        shards_deleted = 0
        bytes_reclaimed = 0
        errors: list[str] = []

        for run in target_runs:
            candidates = self._catalog.list_gc_candidates(
                run.run_id,
                states=(GCCandidateState.MARKED, GCCandidateState.SHARDS_DELETED),
            )
            for start in range(0, len(candidates), self._batch_size):
                batch = candidates[start : start + self._batch_size]
                outcomes = await asyncio.gather(
                    *(
                        self._sweep_candidate(
                            run.run_id,
                            cand,
                            nodes_by_id,
                            ignore_unreachable_nodes=effective_ignore,
                        )
                        for cand in batch
                    )
                )
                for item in outcomes:
                    chunks_swept += item.swept
                    chunks_superseded += item.superseded
                    chunks_deferred += item.deferred
                    shards_deleted += item.shards_deleted
                    bytes_reclaimed += item.bytes_reclaimed
                    errors.extend(item.errors)

            updated = self._catalog.complete_gc_run_if_done(run.run_id)
            if updated.phase == GCRunPhase.COMPLETED:
                runs_completed += 1

        return SweepResult(
            runs_processed=len(target_runs),
            runs_completed=runs_completed,
            chunks_swept=chunks_swept,
            chunks_superseded=chunks_superseded,
            chunks_deferred=chunks_deferred,
            shards_deleted=shards_deleted,
            bytes_reclaimed=bytes_reclaimed,
            errors=tuple(errors),
        )

    async def sweep_orphan_shards(self, *, min_age_seconds: float = 5.0) -> OrphanSweepResult:
        """Delete physical shards on online nodes absent from catalog placements."""
        self._ensure_open()
        if min_age_seconds < 0:
            raise GCError("min_age_seconds must be >= 0")

        nodes = [
            node
            for node in self._catalog.list_nodes()
            if node.status != NodeStatus.OFFLINE
        ]
        if not nodes:
            return OrphanSweepResult()

        cutoff = utc_now() - timedelta(seconds=min_age_seconds)
        results = await asyncio.gather(
            *(self._sweep_node_orphans(node, cutoff) for node in nodes)
        )

        nodes_scanned = sum(r[0] for r in results)
        shards_scanned = sum(r[1] for r in results)
        orphans_deleted = sum(r[2] for r in results)
        bytes_reclaimed = sum(r[3] for r in results)
        errors = [err for r in results for err in r[4]]

        return OrphanSweepResult(
            nodes_scanned=nodes_scanned,
            shards_scanned=shards_scanned,
            orphans_deleted=orphans_deleted,
            bytes_reclaimed=bytes_reclaimed,
            errors=tuple(errors),
        )

    async def collect(
        self,
        *,
        before_epoch: int | None = None,
        grace_epochs: int | None = None,
        max_chunks: int | None = None,
        sweep_orphans: bool = False,
        orphan_min_age_seconds: float = 5.0,
        ignore_unreachable_nodes: bool | None = None,
    ) -> GCReport:
        """Recover any interrupted sweep runs, then run a full mark-and-sweep cycle."""
        self._ensure_open()
        resumed_sweep: SweepResult | None = None
        if self._catalog.list_gc_runs(phase=GCRunPhase.SWEEPING):
            resumed_sweep = await self.sweep(
                ignore_unreachable_nodes=ignore_unreachable_nodes
            )

        mark_res = await self.mark(
            before_epoch=before_epoch,
            grace_epochs=grace_epochs,
            max_chunks=max_chunks,
        )
        if mark_res.chunks_marked > 0:
            sweep_res = await self.sweep(
                run_id=mark_res.run_id,
                ignore_unreachable_nodes=ignore_unreachable_nodes,
            )
        else:
            sweep_res = SweepResult()

        orphan_res: OrphanSweepResult | None = None
        if sweep_orphans:
            orphan_res = await self.sweep_orphan_shards(
                min_age_seconds=orphan_min_age_seconds
            )

        return GCReport(
            resumed_sweep=resumed_sweep,
            mark=mark_res,
            sweep=sweep_res,
            orphan_sweep=orphan_res,
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise GCError("MarkSweepReclaimer is closed")

    async def _sweep_candidate(
        self,
        run_id: str,
        cand: GCCandidateRecord,
        nodes_by_id: Mapping[str, NodeRecord],
        *,
        ignore_unreachable_nodes: bool,
    ) -> _CandidateSweepOutcome:
        if not self._catalog.is_chunk_owned_by_gc_run(run_id, cand.chunk_id):
            state = self._catalog.finalize_swept_chunk(run_id, cand.chunk_id)
            return _CandidateSweepOutcome(
                swept=1 if state == GCCandidateState.RECLAIMED else 0,
                superseded=1 if state == GCCandidateState.SUPERSEDED else 0,
            )

        if cand.state == GCCandidateState.SHARDS_DELETED:
            state = self._catalog.finalize_swept_chunk(run_id, cand.chunk_id)
            return _CandidateSweepOutcome(
                swept=1 if state == GCCandidateState.RECLAIMED else 0,
                superseded=1 if state == GCCandidateState.SUPERSEDED else 0,
            )

        outcomes = await asyncio.gather(
            *(
                delete_remote_shard(
                    self._client,
                    self._semaphore,
                    nodes_by_id.get(shard.node_id),
                    chunk_id=cand.chunk_id,
                    shard_index=shard.shard_index,
                    expected_sha256=shard.shard_hash,
                )
                for shard in cand.pending_shards
            )
        )

        remaining: list[GCCandidateShard] = []
        deleted_delta = 0
        reclaimed_delta = 0
        errors: list[str] = []

        for shard, outcome in zip(cand.pending_shards, outcomes, strict=True):
            if outcome == "deleted":
                deleted_delta += 1
                reclaimed_delta += shard.size_bytes
            elif outcome in ("not_found", "conflict"):
                # 404 means already deleted before crash; 409 means revived with new hash.
                continue
            elif ignore_unreachable_nodes:
                continue
            else:
                remaining.append(shard)
                errors.append(
                    f"chunk {cand.chunk_id} shard {shard.shard_index} on {shard.node_id} unreachable"
                )

        self._catalog.record_gc_candidate_progress(
            run_id,
            cand.chunk_id,
            pending_shards=remaining,
            shards_deleted_delta=deleted_delta,
            bytes_reclaimed_delta=reclaimed_delta,
        )

        if remaining:
            return _CandidateSweepOutcome(
                deferred=1,
                shards_deleted=deleted_delta,
                bytes_reclaimed=reclaimed_delta,
                errors=tuple(errors),
            )

        state = self._catalog.finalize_swept_chunk(run_id, cand.chunk_id)
        return _CandidateSweepOutcome(
            swept=1 if state == GCCandidateState.RECLAIMED else 0,
            superseded=1 if state == GCCandidateState.SUPERSEDED else 0,
            shards_deleted=deleted_delta,
            bytes_reclaimed=reclaimed_delta,
            errors=tuple(errors),
        )

    async def _sweep_node_orphans(
        self,
        node: NodeRecord,
        cutoff: datetime,
    ) -> tuple[int, int, int, int, list[str]]:
        url = f"{node.endpoint.rstrip('/')}/shards"
        try:
            async with self._semaphore:
                resp = await self._client.get(url)
            if resp.status_code != 200:
                return 0, 0, 0, 0, [f"node {node.node_id} returned HTTP {resp.status_code}"]
            remote_shards = [ShardMetadata.model_validate(item) for item in resp.json()]
        except (httpx.HTTPError, ValueError) as exc:
            return 0, 0, 0, 0, [f"node {node.node_id} scan failed: {exc}"]

        # Query catalog placements after listing remote shards to avoid racing concurrent PUTs.
        placed = self._catalog.list_node_placed_shards(node.node_id)
        orphans = [
            meta
            for meta in remote_shards
            if (meta.chunk_id, meta.shard_index) not in placed and meta.stored_at <= cutoff
        ]
        if not orphans:
            return 1, len(remote_shards), 0, 0, []

        outcomes = await asyncio.gather(
            *(
                delete_remote_shard(
                    self._client,
                    self._semaphore,
                    node,
                    chunk_id=meta.chunk_id,
                    shard_index=meta.shard_index,
                    expected_sha256=meta.shard_hash,
                )
                for meta in orphans
            )
        )

        deleted = 0
        bytes_freed = 0
        errors: list[str] = []
        for meta, outcome in zip(orphans, outcomes, strict=True):
            if outcome == "deleted":
                deleted += 1
                bytes_freed += meta.size_bytes
            elif outcome == "unreachable":
                errors.append(
                    f"orphan ({meta.chunk_id}, {meta.shard_index}) on {node.node_id} unreachable"
                )

        return 1, len(remote_shards), deleted, bytes_freed, errors
