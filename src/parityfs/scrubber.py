"""Silent bit-rot scrubber and background shard healer for ParityFS."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from parityfs.cluster._shard_io import (
    ShardFetchOutcome,
    ShardRepairRecord,
    fetch_verified_shard,
    reconstruct_and_verify_shards,
    repair_chunk_shards,
)
from parityfs.crypto.envelope import KeyRing
from parityfs.exceptions import (
    AuthenticationError,
    CatalogError,
    ErasureError,
    ScrubberError,
    ShardCorruptError,
)
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import (
    ChunkDescriptor,
    NodeRecord,
    ShardPlacement,
    ShardStatus,
    UtcDatetime,
    utc_now,
)


class ScrubStatus(StrEnum):
    """Aggregate health verdict for a scrubbed chunk."""

    HEALTHY = "healthy"
    REPAIRED = "repaired"
    DEGRADED = "degraded"
    UNRECOVERABLE = "unrecoverable"
    SKIPPED = "skipped"


class ShardCheckResult(BaseModel):
    """Verification and optional repair outcome for a single shard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shard_index: int = Field(ge=0, lt=255)
    node_id: str = Field(min_length=1, max_length=128)
    outcome: Literal[
        "healthy",
        "corrupt",
        "missing",
        "unreachable",
        "repaired",
        "relocated",
        "repair_failed",
    ]
    repaired_to_node_id: str | None = None
    detail: str | None = None


class ChunkScrubResult(BaseModel):
    """Scrub and repair summary for one deduplicated chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    status: ScrubStatus
    shards_checked: int = Field(default=0, ge=0)
    corrupt_detected: int = Field(default=0, ge=0)
    missing_detected: int = Field(default=0, ge=0)
    unreachable_shards: int = Field(default=0, ge=0)
    shards_repaired: int = Field(default=0, ge=0)
    shards_relocated: int = Field(default=0, ge=0)
    repair_failures: int = Field(default=0, ge=0)
    shard_results: tuple[ShardCheckResult, ...] = ()
    error: str | None = None


class ScrubReport(BaseModel):
    """Summary report produced by a scrub pass across chunks or an object."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    started_at: UtcDatetime
    finished_at: UtcDatetime
    chunks_scanned: int = Field(default=0, ge=0)
    chunks_healthy: int = Field(default=0, ge=0)
    chunks_repaired: int = Field(default=0, ge=0)
    chunks_degraded: int = Field(default=0, ge=0)
    chunks_unrecoverable: int = Field(default=0, ge=0)
    chunks_skipped: int = Field(default=0, ge=0)
    shards_verified: int = Field(default=0, ge=0)
    corrupt_shards_found: int = Field(default=0, ge=0)
    missing_shards_found: int = Field(default=0, ge=0)
    unreachable_shards_found: int = Field(default=0, ge=0)
    shards_repaired: int = Field(default=0, ge=0)
    shards_relocated: int = Field(default=0, ge=0)
    repair_failures: int = Field(default=0, ge=0)
    results: tuple[ChunkScrubResult, ...] = ()


class BitRotScrubber:
    """Deep bit-rot scrubber verifying shard checksums and repairing degraded stripes."""

    def __init__(
        self,
        catalog: MetadataCatalog,
        *,
        keyring: KeyRing | None = None,
        http_client: httpx.AsyncClient | None = None,
        request_timeout: float = 10.0,
        max_concurrency: int = 16,
        auto_repair: bool = True,
        relocate_on_failure: bool = True,
        verify_aead: bool = True,
        batch_size: int = 256,
    ) -> None:
        if request_timeout <= 0:
            raise ScrubberError("request_timeout must be > 0")
        if max_concurrency < 1:
            raise ScrubberError("max_concurrency must be >= 1")
        if batch_size < 1:
            raise ScrubberError("batch_size must be >= 1")

        self._catalog = catalog
        self._keyring = keyring
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(timeout=request_timeout)
        )
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._auto_repair = auto_repair
        self._relocate_on_failure = relocate_on_failure
        self._verify_aead = verify_aead
        self._batch_size = batch_size
        self._last_report: ScrubReport | None = None
        self._stop_event: asyncio.Event | None = None
        self._bg_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def last_report(self) -> ScrubReport | None:
        """Most recent ScrubReport produced by run_once or scrub_object."""
        return self._last_report

    @property
    def is_running(self) -> bool:
        """True while the background scrub loop is active."""
        return self._bg_task is not None and not self._bg_task.done()

    async def __aenter__(self) -> BitRotScrubber:
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Stop any background scrub task and close owned HTTP resources."""
        await self.stop_background()
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    def start_background(
        self,
        interval_seconds: float = 60.0,
        *,
        stale_after: timedelta | None = None,
        limit: int | None = None,
        repair: bool | None = None,
        relocate: bool | None = None,
    ) -> None:
        """Start a periodic background scrub task."""
        self._ensure_open()
        if interval_seconds <= 0:
            raise ScrubberError("interval_seconds must be > 0")
        if self.is_running:
            raise ScrubberError("background scrubber is already running")

        stop_event = asyncio.Event()
        self._stop_event = stop_event

        async def _loop() -> None:
            while not stop_event.is_set():
                await self.run_once(
                    stale_after=stale_after,
                    limit=limit,
                    repair=repair,
                    relocate=relocate,
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
                except asyncio.TimeoutError:
                    continue

        self._bg_task = asyncio.create_task(_loop())

    async def stop_background(self) -> None:
        """Stop the periodic background scrub task if running."""
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._bg_task
        self._bg_task = None
        self._stop_event = None
        if task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def scrub_chunk(
        self,
        chunk_id: str,
        *,
        repair: bool | None = None,
        relocate: bool | None = None,
    ) -> ChunkScrubResult:
        """Verify all shards of a single chunk and repair/relocate any corrupt or missing ones."""
        self._ensure_open()
        nodes_by_id = {node.node_id: node for node in self._catalog.list_nodes()}
        return await self._scrub_chunk_with_nodes(
            chunk_id,
            nodes_by_id,
            repair=self._auto_repair if repair is None else repair,
            relocate=self._relocate_on_failure if relocate is None else relocate,
        )

    async def scrub_object(
        self,
        object_key: str,
        *,
        version_id: int | None = None,
        include_tombstoned: bool = False,
        repair: bool | None = None,
        relocate: bool | None = None,
    ) -> ScrubReport:
        """Scrub all unique chunks referenced by an object manifest."""
        self._ensure_open()
        started_at = utc_now()
        inspection = self._catalog.inspect_manifest(
            object_key,
            version_id=version_id,
            include_tombstoned=include_tombstoned,
        )
        nodes_by_id = {node.node_id: node for node in self._catalog.list_nodes()}
        effective_repair = self._auto_repair if repair is None else repair
        effective_relocate = self._relocate_on_failure if relocate is None else relocate

        results = await asyncio.gather(
            *(
                self._scrub_chunk_with_nodes(
                    chunk_id,
                    nodes_by_id,
                    repair=effective_repair,
                    relocate=effective_relocate,
                )
                for chunk_id in inspection.chunks
            )
        )
        report = self._build_report(started_at, utc_now(), results)
        self._last_report = report
        return report

    async def run_once(
        self,
        *,
        stale_after: timedelta | None = None,
        limit: int | None = None,
        repair: bool | None = None,
        relocate: bool | None = None,
        include_unhealthy: bool = True,
    ) -> ScrubReport:
        """Scan eligible chunks in batches, verify every shard, and repair anomalies."""
        self._ensure_open()
        if limit is not None and limit < 0:
            raise ScrubberError("limit must be non-negative")
        if stale_after is not None and stale_after.total_seconds() < 0:
            raise ScrubberError("stale_after must be non-negative")

        started_at = utc_now()
        if limit == 0:
            report = self._build_report(started_at, utc_now(), ())
            self._last_report = report
            return report

        stale_before = (started_at - stale_after) if stale_after is not None else None
        effective_repair = self._auto_repair if repair is None else repair
        effective_relocate = self._relocate_on_failure if relocate is None else relocate
        nodes_by_id = {node.node_id: node for node in self._catalog.list_nodes()}

        target_ids: list[str] = []
        cursor: str | None = None
        while True:
            remaining = (limit - len(target_ids)) if limit is not None else self._batch_size
            if remaining <= 0:
                break
            batch_limit = min(self._batch_size, remaining)
            batch = self._catalog.list_chunks(
                limit=batch_limit,
                after_chunk_id=cursor,
                stale_before=stale_before,
                include_unhealthy=include_unhealthy,
                include_unreferenced=False,
            )
            if not batch:
                break
            target_ids.extend(desc.chunk_id for desc in batch)
            cursor = batch[-1].chunk_id
            if len(batch) < batch_limit:
                break

        all_results: list[ChunkScrubResult] = []
        for start in range(0, len(target_ids), self._batch_size):
            slice_ids = target_ids[start : start + self._batch_size]
            batch_results = await asyncio.gather(
                *(
                    self._scrub_chunk_with_nodes(
                        cid,
                        nodes_by_id,
                        repair=effective_repair,
                        relocate=effective_relocate,
                    )
                    for cid in slice_ids
                )
            )
            all_results.extend(batch_results)

        report = self._build_report(started_at, utc_now(), all_results)
        self._last_report = report
        return report

    def _ensure_open(self) -> None:
        if self._closed:
            raise ScrubberError("BitRotScrubber is closed")

    async def _scrub_chunk_with_nodes(
        self,
        chunk_id: str,
        nodes_by_id: Mapping[str, NodeRecord],
        *,
        repair: bool,
        relocate: bool,
    ) -> ChunkScrubResult:
        desc = self._catalog.get_chunk(chunk_id)
        if desc is None:
            return ChunkScrubResult(chunk_id=chunk_id.lower(), status=ScrubStatus.SKIPPED)
        if not desc.shards:
            return ChunkScrubResult(
                chunk_id=desc.chunk_id,
                status=ScrubStatus.UNRECOVERABLE,
                error="chunk has no recorded shard placements",
            )

        outcomes = await asyncio.gather(
            *(
                fetch_verified_shard(
                    self._client,
                    self._semaphore,
                    nodes_by_id.get(placement.node_id),
                    desc.chunk_id,
                    placement,
                )
                for placement in desc.shards
            )
        )
        outcomes_by_index = {outcome.shard_index: outcome for outcome in outcomes}
        if not self._persist_initial_observations(desc, outcomes):
            return ChunkScrubResult(chunk_id=desc.chunk_id, status=ScrubStatus.SKIPPED)

        valid_slots: list[bytes | None] = [None] * desc.erasure.total_shards
        valid_count = 0
        for outcome in outcomes:
            if outcome.outcome == "healthy" and outcome.payload is not None:
                valid_slots[outcome.shard_index] = outcome.payload
                valid_count += 1

        corrupt_count = sum(1 for o in outcomes if o.outcome == "corrupt")
        missing_count = sum(1 for o in outcomes if o.outcome == "missing")
        unreachable_count = sum(1 for o in outcomes if o.outcome == "unreachable")

        if corrupt_count == 0 and missing_count == 0 and unreachable_count == 0:
            if self._verify_aead and self._keyring is not None:
                try:
                    reconstruct_and_verify_shards(
                        desc,
                        valid_slots,
                        keyring=self._keyring,
                        verify_aead=True,
                        ignore_missing_or_revoked_key=True,
                    )
                except (AuthenticationError, ErasureError, ShardCorruptError) as exc:
                    return ChunkScrubResult(
                        chunk_id=desc.chunk_id,
                        status=ScrubStatus.UNRECOVERABLE,
                        shards_checked=len(outcomes),
                        shard_results=self._to_check_results(outcomes, {}),
                        error=str(exc),
                    )
            self._catalog.mark_chunk_scrubbed(desc.chunk_id, scrubbed_at=utc_now())
            return ChunkScrubResult(
                chunk_id=desc.chunk_id,
                status=ScrubStatus.HEALTHY,
                shards_checked=len(outcomes),
                shard_results=self._to_check_results(outcomes, {}),
            )

        if valid_count < desc.erasure.data_shards:
            return ChunkScrubResult(
                chunk_id=desc.chunk_id,
                status=ScrubStatus.UNRECOVERABLE,
                shards_checked=len(outcomes),
                corrupt_detected=corrupt_count,
                missing_detected=missing_count,
                unreachable_shards=unreachable_count,
                shard_results=self._to_check_results(outcomes, {}),
                error=f"only {valid_count}/{desc.erasure.data_shards} valid shards remain",
            )

        targets = self._select_repair_targets(
            desc,
            outcomes_by_index,
            repair=repair,
            relocate=relocate,
        )
        if not targets:
            return ChunkScrubResult(
                chunk_id=desc.chunk_id,
                status=ScrubStatus.DEGRADED,
                shards_checked=len(outcomes),
                corrupt_detected=corrupt_count,
                missing_detected=missing_count,
                unreachable_shards=unreachable_count,
                shard_results=self._to_check_results(outcomes, {}),
            )

        try:
            reconstructed = reconstruct_and_verify_shards(
                desc,
                valid_slots,
                keyring=self._keyring,
                verify_aead=self._verify_aead,
                ignore_missing_or_revoked_key=True,
            )
        except (AuthenticationError, ErasureError, ShardCorruptError) as exc:
            return ChunkScrubResult(
                chunk_id=desc.chunk_id,
                status=ScrubStatus.UNRECOVERABLE,
                shards_checked=len(outcomes),
                corrupt_detected=corrupt_count,
                missing_detected=missing_count,
                unreachable_shards=unreachable_count,
                shard_results=self._to_check_results(outcomes, {}),
                error=str(exc),
            )

        repair_records = await repair_chunk_shards(
            self._catalog,
            self._client,
            self._semaphore,
            desc,
            reconstructed,
            targets,
            nodes_by_id,
            relocate_on_failure=relocate,
        )
        repair_by_index = {rec.shard_index: rec for rec in repair_records}
        repaired_count = sum(1 for r in repair_records if r.outcome == "repaired")
        relocated_count = sum(1 for r in repair_records if r.outcome == "relocated")
        failure_count = sum(1 for r in repair_records if r.outcome == "repair_failed")
        unresolved_unreachable = sum(
            1
            for o in outcomes
            if o.outcome == "unreachable"
            and (
                o.shard_index not in repair_by_index
                or repair_by_index[o.shard_index].outcome == "repair_failed"
            )
        )

        if failure_count == 0 and unresolved_unreachable == 0:
            self._catalog.mark_chunk_scrubbed(desc.chunk_id, scrubbed_at=utc_now())
            status = ScrubStatus.REPAIRED
        else:
            status = ScrubStatus.DEGRADED

        return ChunkScrubResult(
            chunk_id=desc.chunk_id,
            status=status,
            shards_checked=len(outcomes),
            corrupt_detected=corrupt_count,
            missing_detected=missing_count,
            unreachable_shards=unreachable_count,
            shards_repaired=repaired_count,
            shards_relocated=relocated_count,
            repair_failures=failure_count,
            shard_results=self._to_check_results(outcomes, repair_by_index),
        )

    def _persist_initial_observations(
        self,
        desc: ChunkDescriptor,
        outcomes: Sequence[ShardFetchOutcome],
    ) -> bool:
        now = utc_now()
        try:
            for outcome in outcomes:
                if outcome.outcome == "healthy":
                    self._catalog.update_shard_status(
                        desc.chunk_id,
                        outcome.shard_index,
                        ShardStatus.HEALTHY,
                        verified_at=now,
                    )
                elif outcome.outcome == "corrupt":
                    self._catalog.update_shard_status(
                        desc.chunk_id,
                        outcome.shard_index,
                        ShardStatus.CORRUPT,
                        verified_at=now,
                    )
                elif outcome.outcome == "missing":
                    self._catalog.update_shard_status(
                        desc.chunk_id,
                        outcome.shard_index,
                        ShardStatus.MISSING,
                        verified_at=now,
                    )
        except CatalogError:
            return False
        return True

    @staticmethod
    def _select_repair_targets(
        desc: ChunkDescriptor,
        outcomes_by_index: Mapping[int, ShardFetchOutcome],
        *,
        repair: bool,
        relocate: bool,
    ) -> list[tuple[ShardPlacement, Literal["corrupt", "missing", "unreachable", "degraded"]]]:
        if not repair:
            return []
        targets: list[tuple[ShardPlacement, Literal["corrupt", "missing", "unreachable", "degraded"]]] = []
        for placement in desc.shards:
            outcome = outcomes_by_index.get(placement.shard_index)
            if outcome is None:
                continue
            if outcome.outcome == "corrupt":
                targets.append((placement, "corrupt"))
            elif outcome.outcome == "missing":
                targets.append((placement, "missing"))
            elif outcome.outcome == "unreachable" and relocate:
                targets.append((placement, "unreachable"))
        return targets

    @staticmethod
    def _to_check_results(
        outcomes: Sequence[ShardFetchOutcome],
        repair_by_index: Mapping[int, ShardRepairRecord],
    ) -> tuple[ShardCheckResult, ...]:
        items: list[ShardCheckResult] = []
        for outcome in outcomes:
            rep = repair_by_index.get(outcome.shard_index)
            if rep is not None:
                items.append(
                    ShardCheckResult(
                        shard_index=outcome.shard_index,
                        node_id=outcome.node_id,
                        outcome=rep.outcome,
                        repaired_to_node_id=rep.repaired_to_node_id,
                        detail=rep.detail or outcome.detail,
                    )
                )
            else:
                items.append(
                    ShardCheckResult(
                        shard_index=outcome.shard_index,
                        node_id=outcome.node_id,
                        outcome=outcome.outcome,
                        detail=outcome.detail,
                    )
                )
        return tuple(items)

    @staticmethod
    def _build_report(
        started_at: datetime,
        finished_at: datetime,
        results: Sequence[ChunkScrubResult],
    ) -> ScrubReport:
        return ScrubReport(
            started_at=started_at,
            finished_at=finished_at,
            chunks_scanned=sum(1 for r in results if r.status != ScrubStatus.SKIPPED),
            chunks_healthy=sum(1 for r in results if r.status == ScrubStatus.HEALTHY),
            chunks_repaired=sum(1 for r in results if r.status == ScrubStatus.REPAIRED),
            chunks_degraded=sum(1 for r in results if r.status == ScrubStatus.DEGRADED),
            chunks_unrecoverable=sum(1 for r in results if r.status == ScrubStatus.UNRECOVERABLE),
            chunks_skipped=sum(1 for r in results if r.status == ScrubStatus.SKIPPED),
            shards_verified=sum(r.shards_checked for r in results),
            corrupt_shards_found=sum(r.corrupt_detected for r in results),
            missing_shards_found=sum(r.missing_detected for r in results),
            unreachable_shards_found=sum(r.unreachable_shards for r in results),
            shards_repaired=sum(r.shards_repaired for r in results),
            shards_relocated=sum(r.shards_relocated for r in results),
            repair_failures=sum(r.repair_failures for r in results),
            results=tuple(results),
        )
