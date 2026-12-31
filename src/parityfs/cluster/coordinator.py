"""Async striped cluster coordinator with parallel httpx I/O and RS recovery."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from typing import Literal, TypeAlias

import httpx
from pydantic import BaseModel, ConfigDict, Field

from parityfs.chunking.fastcdc import chunk_data
from parityfs.cluster._shard_io import (
    ShardFetchOutcome,
    fetch_verified_shard,
    hrw_rank_nodes,
    put_verified_shard,
    reconstruct_and_verify_shards,
    repair_chunk_shards,
)
from parityfs.cluster.node import NodeHealth
from parityfs.crypto.envelope import KeyRing
from parityfs.erasure.reed_solomon import ReedSolomonCodec
from parityfs.exceptions import (
    AuthenticationError,
    CatalogError,
    ChunkConflictError,
    ClusterError,
    InsufficientNodesError,
    InsufficientShardsError,
    NodeUnavailableError,
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    ShardCorruptError,
    VersionConflictError,
)
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.metadata.manifest import ChunkInput, build_manifest, verify_manifest_integrity
from parityfs.models import (
    ChunkDescriptor,
    ChunkingConfig,
    ErasureConfig,
    NodeRecord,
    NodeStatus,
    ObjectManifest,
    ShardPlacement,
    ShardStatus,
)

BufferLike: TypeAlias = bytes | bytearray | memoryview


class ReadRepairReport(BaseModel):
    """Summary of shard anomalies detected and healed during object reads."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunks_checked: int = Field(default=0, ge=0)
    chunks_repaired: int = Field(default=0, ge=0)
    corrupt_shards_found: int = Field(default=0, ge=0)
    missing_shards_found: int = Field(default=0, ge=0)
    shards_repaired: int = Field(default=0, ge=0)
    shards_relocated: int = Field(default=0, ge=0)
    repair_failures: int = Field(default=0, ge=0)


def _to_bytes(data: BufferLike) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, memoryview):
        view = data.cast("B") if data.format != "B" else data
        return view.tobytes()
    raise TypeError(f"expected bytes-like object, got {type(data).__name__}")


class ClusterCoordinator:
    """Async coordinator performing FastCDC chunking, AEAD sealing, RS striping, and recovery."""

    def __init__(
        self,
        catalog: MetadataCatalog,
        keyring: KeyRing,
        *,
        erasure: ErasureConfig | None = None,
        chunking: ChunkingConfig | None = None,
        http_client: httpx.AsyncClient | None = None,
        request_timeout: float = 10.0,
        max_concurrency: int = 16,
        allow_degraded_writes: bool = False,
        auto_read_repair: bool = True,
        relocate_on_read_repair: bool = False,
    ) -> None:
        if request_timeout <= 0:
            raise ClusterError("request_timeout must be > 0")
        if max_concurrency < 1:
            raise ClusterError("max_concurrency must be >= 1")

        self._catalog = catalog
        self._keyring = keyring
        self._erasure = erasure or ErasureConfig()
        self._chunking = chunking or ChunkingConfig()
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(timeout=request_timeout)
        )
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._allow_degraded_writes = allow_degraded_writes
        self._auto_read_repair = auto_read_repair
        self._relocate_on_read_repair = relocate_on_read_repair
        self._chunk_locks: dict[str, tuple[asyncio.Lock, int]] = {}
        self._last_read_repair: ReadRepairReport | None = None
        self._cumulative_read_repair = ReadRepairReport()
        self._closed = False

    @property
    def catalog(self) -> MetadataCatalog:
        """MetadataCatalog backing manifests, chunks, and node registrations."""
        return self._catalog

    @property
    def keyring(self) -> KeyRing:
        """KeyRing used for keyed chunk addressing and AEAD sealing."""
        return self._keyring

    @property
    def erasure(self) -> ErasureConfig:
        """Default Reed-Solomon erasure coding policy."""
        return self._erasure

    @property
    def chunking(self) -> ChunkingConfig:
        """Default chunking policy."""
        return self._chunking

    @property
    def last_read_repair(self) -> ReadRepairReport | None:
        """Read-repair summary from the most recent get_object call."""
        return self._last_read_repair

    @property
    def read_repair_stats(self) -> ReadRepairReport:
        """Cumulative read-repair counters across the coordinator's lifetime."""
        return self._cumulative_read_repair

    async def __aenter__(self) -> ClusterCoordinator:
        return self

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the coordinator's owned httpx.AsyncClient if created internally."""
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    def register_node(self, node: NodeRecord) -> NodeRecord:
        """Register or update a storage shard node in the catalog."""
        return self._catalog.register_node(node)

    def register_nodes(self, nodes: Sequence[NodeRecord]) -> list[NodeRecord]:
        """Register multiple storage shard nodes in the catalog."""
        return [self._catalog.register_node(node) for node in nodes]

    async def health_check(self, *, update_catalog: bool = True) -> dict[str, NodeHealth | None]:
        """Probe /health across all registered nodes in parallel."""
        nodes = self._catalog.list_nodes()
        if not nodes:
            return {}

        async def _probe(node: NodeRecord) -> tuple[str, NodeHealth | None]:
            url = f"{node.endpoint.rstrip('/')}/health"
            try:
                async with self._semaphore:
                    resp = await self._client.get(url)
                if resp.status_code == 200:
                    health = NodeHealth.model_validate(resp.json())
                    if update_catalog:
                        self._catalog.update_node_status(
                            node.node_id,
                            health.status,
                            used_bytes=health.used_bytes,
                        )
                    return node.node_id, health
                if resp.status_code == 503:
                    with contextlib.suppress(Exception):
                        health = NodeHealth.model_validate(resp.json())
                        if update_catalog:
                            self._catalog.update_node_status(
                                node.node_id,
                                NodeStatus.OFFLINE,
                                used_bytes=health.used_bytes,
                            )
                        return node.node_id, health
            except (httpx.HTTPError, ValueError):
                pass

            if update_catalog:
                self._catalog.update_node_status(node.node_id, NodeStatus.OFFLINE)
            return node.node_id, None

        results = await asyncio.gather(*(_probe(node) for node in nodes))
        return dict(results)

    def select_nodes_for_chunk(
        self,
        chunk_id: str,
        count: int,
        *,
        candidates: Sequence[NodeRecord] | None = None,
        exclude_node_ids: set[str] | None = None,
    ) -> list[NodeRecord]:
        """Select ``count`` distinct nodes for a chunk via zone-aware Rendezvous Hashing."""
        ranked = self._rank_nodes_for_chunk(
            chunk_id,
            candidates=candidates,
            exclude_node_ids=exclude_node_ids,
        )
        if len(ranked) < count:
            raise InsufficientNodesError(
                f"need {count} online nodes for chunk {chunk_id}, found {len(ranked)}"
            )
        return ranked[:count]

    def _rank_nodes_for_chunk(
        self,
        chunk_id: str,
        *,
        candidates: Sequence[NodeRecord] | None = None,
        exclude_node_ids: set[str] | None = None,
    ) -> list[NodeRecord]:
        pool = list(candidates) if candidates is not None else self._catalog.list_nodes(NodeStatus.ONLINE)
        return hrw_rank_nodes(chunk_id, pool, exclude_node_ids=exclude_node_ids)

    @contextlib.asynccontextmanager
    async def _acquire_chunk_locks(self, chunk_ids: Sequence[str]) -> AsyncIterator[None]:
        ordered_ids = sorted(set(chunk_ids))
        acquired: list[tuple[str, asyncio.Lock]] = []
        try:
            for cid in ordered_ids:
                lock, waiters = self._chunk_locks.get(cid, (asyncio.Lock(), 0))
                self._chunk_locks[cid] = (lock, waiters + 1)
                await lock.acquire()
                acquired.append((cid, lock))
            yield
        finally:
            for cid, lock in reversed(acquired):
                lock.release()
                entry = self._chunk_locks.get(cid)
                if entry is not None:
                    cur_lock, waiters = entry
                    if waiters <= 1:
                        self._chunk_locks.pop(cid, None)
                    else:
                        self._chunk_locks[cid] = (cur_lock, waiters - 1)

    async def put_object(
        self,
        object_key: str,
        data: BufferLike,
        *,
        erasure: ErasureConfig | None = None,
        chunking: ChunkingConfig | None = None,
        content_type: str = "application/octet-stream",
        metadata: Mapping[str, str] | None = None,
        aad_context: str = "",
        overwrite: bool = False,
        expected_version: int | None = None,
    ) -> ObjectManifest:
        """Chunk, encrypt, erasure-code, stripe across nodes, and commit object manifest."""
        self._ensure_open()
        raw = _to_bytes(data)
        effective_erasure = erasure or self._erasure
        effective_chunking = chunking or self._chunking
        self._check_write_preconditions(
            object_key,
            overwrite=overwrite,
            expected_version=expected_version,
        )

        content_sha256 = hashlib.sha256(raw).hexdigest()
        if not raw:
            manifest, descriptors = build_manifest(
                object_key=object_key,
                chunk_inputs=[],
                content_sha256=content_sha256,
                erasure=effective_erasure,
                chunking=effective_chunking,
                content_type=content_type,
                metadata=metadata,
            )
            return self._catalog.put_manifest(
                manifest,
                descriptors,
                overwrite=overwrite,
                expected_version=expected_version,
            )

        chunks = chunk_data(raw, effective_chunking)
        chunk_entries: list[tuple[str, bytes]] = [
            (self._keyring.compute_address(c.data), c.data) for c in chunks
        ]
        unique_bytes_by_id: dict[str, bytes] = {}
        for cid, chunk_bytes in chunk_entries:
            unique_bytes_by_id.setdefault(cid, chunk_bytes)

        codec = ReedSolomonCodec.from_config(effective_erasure)

        async with self._acquire_chunk_locks(list(unique_bytes_by_id)):
            existing_descriptors: dict[str, ChunkDescriptor] = {}
            new_chunk_ids: list[str] = []

            for cid, chunk_bytes in unique_bytes_by_id.items():
                existing = self._catalog.get_chunk(cid)
                if existing is not None:
                    if existing.raw_size != len(chunk_bytes):
                        raise ChunkConflictError(
                            f"chunk {cid} length {len(chunk_bytes)} conflicts with catalog "
                            f"raw_size {existing.raw_size}"
                        )
                    if existing.erasure != effective_erasure:
                        raise ChunkConflictError(
                            f"chunk {cid} erasure policy conflicts with catalog policy"
                        )
                    existing_descriptors[cid] = existing
                else:
                    new_chunk_ids.append(cid)

            online_nodes = self._catalog.list_nodes(NodeStatus.ONLINE)
            if new_chunk_ids and len(online_nodes) < effective_erasure.total_shards:
                raise InsufficientNodesError(
                    f"need {effective_erasure.total_shards} online nodes, found {len(online_nodes)}"
                )

            uploaded_records: set[tuple[str, str, int]] = set()
            new_inputs_by_id: dict[str, ChunkInput] = {}

            try:
                if new_chunk_ids:
                    chunk_tasks = [
                        asyncio.create_task(
                            self._prepare_and_upload_chunk(
                                cid,
                                unique_bytes_by_id[cid],
                                codec=codec,
                                erasure=effective_erasure,
                                online_nodes=online_nodes,
                                aad_context=aad_context,
                                uploaded_records=uploaded_records,
                            )
                        )
                        for cid in new_chunk_ids
                    ]
                    try:
                        prepared = await asyncio.gather(*chunk_tasks)
                    except BaseException:
                        for task in chunk_tasks:
                            if not task.done():
                                task.cancel()
                        await asyncio.gather(*chunk_tasks, return_exceptions=True)
                        raise
                    for item in prepared:
                        new_inputs_by_id[item.chunk_id] = item

                chunk_inputs: list[ChunkInput] = []
                for cid, _chunk_bytes in chunk_entries:
                    existing = existing_descriptors.get(cid)
                    if existing is not None:
                        chunk_inputs.append(
                            ChunkInput(
                                chunk_id=cid,
                                raw_size=existing.raw_size,
                                stored_size=existing.stored_size,
                                encryption=existing.encryption,
                                shards=existing.shards,
                            )
                        )
                    else:
                        chunk_inputs.append(new_inputs_by_id[cid])

                manifest, descriptors = build_manifest(
                    object_key=object_key,
                    chunk_inputs=chunk_inputs,
                    content_sha256=content_sha256,
                    erasure=effective_erasure,
                    chunking=effective_chunking,
                    content_type=content_type,
                    metadata=metadata,
                )
                new_only_descriptors = [
                    d for d in descriptors if d.chunk_id not in existing_descriptors
                ]
                verify_manifest_integrity(
                    manifest,
                    {**existing_descriptors, **{d.chunk_id: d for d in new_only_descriptors}},
                )
                return self._catalog.put_manifest(
                    manifest,
                    new_only_descriptors,
                    overwrite=overwrite,
                    expected_version=expected_version,
                )
            except BaseException:
                await self._cleanup_uploaded_shards(uploaded_records)
                raise

    async def get_object(
        self,
        object_key: str,
        *,
        version_id: int | None = None,
        include_tombstoned: bool = False,
        expected_aad_context: str | None = None,
        read_repair: bool | None = None,
    ) -> bytes:
        """Fetch, verify, RS-recover, inline read-repair if enabled, and reassemble an object."""
        data, _ = await self.get_object_with_report(
            object_key,
            version_id=version_id,
            include_tombstoned=include_tombstoned,
            expected_aad_context=expected_aad_context,
            read_repair=read_repair,
        )
        return data

    async def get_object_with_report(
        self,
        object_key: str,
        *,
        version_id: int | None = None,
        include_tombstoned: bool = False,
        expected_aad_context: str | None = None,
        read_repair: bool | None = None,
    ) -> tuple[bytes, ReadRepairReport]:
        """Fetch and verify an object, returning its bytes and a ReadRepairReport."""
        self._ensure_open()
        effective_repair = self._auto_read_repair if read_repair is None else read_repair
        inspection = self._catalog.inspect_manifest(
            object_key,
            version_id=version_id,
            include_tombstoned=include_tombstoned,
        )
        manifest = inspection.manifest
        verify_manifest_integrity(manifest, inspection.chunks)

        if manifest.size_bytes == 0:
            if hashlib.sha256(b"").hexdigest() != manifest.content_sha256:
                raise AuthenticationError("empty manifest content_sha256 mismatch")
            empty_report = ReadRepairReport()
            self._last_read_repair = empty_report
            return b"", empty_report

        nodes_by_id = {node.node_id: node for node in self._catalog.list_nodes()}
        unique_descriptors = list(inspection.chunks.values())
        chunk_results = await asyncio.gather(
            *(
                self._fetch_and_decode_chunk(
                    desc,
                    nodes_by_id,
                    expected_aad_context=expected_aad_context,
                    read_repair=effective_repair,
                )
                for desc in unique_descriptors
            )
        )
        plaintext_by_id = {
            desc.chunk_id: data
            for desc, (data, _) in zip(unique_descriptors, chunk_results, strict=True)
        }

        assembled = b"".join(plaintext_by_id[entry.chunk_id] for entry in manifest.chunks)
        if len(assembled) != manifest.size_bytes:
            raise AuthenticationError(
                f"reassembled object size {len(assembled)} != manifest size {manifest.size_bytes}"
            )
        if hashlib.sha256(assembled).hexdigest() != manifest.content_sha256:
            raise AuthenticationError(f"object {object_key!r} SHA-256 verification failed")

        chunk_reports = [report for _, report in chunk_results]
        summary = ReadRepairReport(
            chunks_checked=sum(r.chunks_checked for r in chunk_reports),
            chunks_repaired=sum(r.chunks_repaired for r in chunk_reports),
            corrupt_shards_found=sum(r.corrupt_shards_found for r in chunk_reports),
            missing_shards_found=sum(r.missing_shards_found for r in chunk_reports),
            shards_repaired=sum(r.shards_repaired for r in chunk_reports),
            shards_relocated=sum(r.shards_relocated for r in chunk_reports),
            repair_failures=sum(r.repair_failures for r in chunk_reports),
        )
        self._last_read_repair = summary
        self._cumulative_read_repair = ReadRepairReport(
            chunks_checked=self._cumulative_read_repair.chunks_checked + summary.chunks_checked,
            chunks_repaired=self._cumulative_read_repair.chunks_repaired + summary.chunks_repaired,
            corrupt_shards_found=(
                self._cumulative_read_repair.corrupt_shards_found + summary.corrupt_shards_found
            ),
            missing_shards_found=(
                self._cumulative_read_repair.missing_shards_found + summary.missing_shards_found
            ),
            shards_repaired=self._cumulative_read_repair.shards_repaired + summary.shards_repaired,
            shards_relocated=self._cumulative_read_repair.shards_relocated + summary.shards_relocated,
            repair_failures=self._cumulative_read_repair.repair_failures + summary.repair_failures,
        )
        return assembled, summary

    async def delete_object(
        self,
        object_key: str,
        *,
        expected_version: int | None = None,
    ) -> ObjectManifest:
        """Soft-delete an active object in the metadata catalog."""
        self._ensure_open()
        return self._catalog.delete_object(object_key, expected_version=expected_version)

    def _ensure_open(self) -> None:
        if self._closed:
            raise ClusterError("ClusterCoordinator is closed")

    def _check_write_preconditions(
        self,
        object_key: str,
        *,
        overwrite: bool,
        expected_version: int | None,
    ) -> None:
        try:
            active = self._catalog.get_manifest(object_key)
        except ObjectNotFoundError:
            if expected_version is not None and expected_version != 0:
                raise VersionConflictError(
                    f"expected active version {expected_version} for {object_key!r}, found 0"
                ) from None
            return

        if expected_version is not None:
            if active.version_id != expected_version:
                raise VersionConflictError(
                    f"expected active version {expected_version} for {object_key!r}, "
                    f"found {active.version_id}"
                )
            return

        if not overwrite:
            raise ObjectAlreadyExistsError(
                f"active object {object_key!r} already exists at version {active.version_id}"
            )

    async def _prepare_and_upload_chunk(
        self,
        chunk_id: str,
        chunk_bytes: bytes,
        *,
        codec: ReedSolomonCodec,
        erasure: ErasureConfig,
        online_nodes: Sequence[NodeRecord],
        aad_context: str,
        uploaded_records: set[tuple[str, str, int]],
    ) -> ChunkInput:
        sealed = self._keyring.seal_chunk(
            chunk_bytes,
            aad_context=aad_context,
            bind_address=True,
        )
        shards = codec.encode(sealed.ciphertext)
        ranked = self._rank_nodes_for_chunk(chunk_id, candidates=online_nodes)
        total = erasure.total_shards
        if len(ranked) < total:
            raise InsufficientNodesError(
                f"need {total} online nodes for chunk {chunk_id}, found {len(ranked)}"
            )

        targets = list(ranked[:total])
        spares = list(ranked[total:])
        placements: dict[int, ShardPlacement] = {}
        pending: list[tuple[int, NodeRecord]] = [
            (shard_idx, targets[shard_idx]) for shard_idx in range(total)
        ]

        last_error: Exception | None = None
        while pending:
            shard_tasks: list[asyncio.Task[ShardPlacement]] = []
            for shard_idx, node in pending:
                uploaded_records.add((node.endpoint, chunk_id, shard_idx))
                shard_tasks.append(
                    asyncio.create_task(
                        self._put_single_shard(
                            node,
                            chunk_id=chunk_id,
                            shard_index=shard_idx,
                            is_parity=(shard_idx >= erasure.data_shards),
                            shard_bytes=shards[shard_idx],
                        )
                    )
                )
            try:
                results = await asyncio.gather(*shard_tasks, return_exceptions=True)
            except BaseException:
                for task in shard_tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*shard_tasks, return_exceptions=True)
                raise

            failed_indices: list[int] = []
            for (shard_idx, _node), outcome in zip(pending, results, strict=True):
                if isinstance(outcome, BaseException):
                    if isinstance(outcome, Exception):
                        last_error = outcome
                    failed_indices.append(shard_idx)
                else:
                    placements[shard_idx] = outcome

            if not failed_indices:
                break

            next_pending: list[tuple[int, NodeRecord]] = []
            unassigned: list[int] = []
            for shard_idx in failed_indices:
                if spares:
                    next_pending.append((shard_idx, spares.pop(0)))
                else:
                    unassigned.append(shard_idx)
            if unassigned:
                healthy_so_far = sum(
                    1 for p in placements.values() if p.status == ShardStatus.HEALTHY
                )
                if (
                    self._allow_degraded_writes
                    and healthy_so_far + len(next_pending) >= erasure.data_shards
                ):
                    for shard_idx in unassigned:
                        shard_bytes = shards[shard_idx]
                        placements[shard_idx] = ShardPlacement(
                            shard_index=shard_idx,
                            is_parity=(shard_idx >= erasure.data_shards),
                            node_id=targets[shard_idx].node_id,
                            shard_hash=hashlib.sha256(shard_bytes).hexdigest(),
                            size_bytes=len(shard_bytes),
                            status=ShardStatus.MISSING,
                        )
                else:
                    msg = f"failed to stripe all {total} shards for chunk {chunk_id}"
                    if last_error is not None:
                        raise NodeUnavailableError(f"{msg}: {last_error}") from last_error
                    raise NodeUnavailableError(msg)
            pending = next_pending

        ordered_placements = tuple(placements[idx] for idx in range(total))
        return ChunkInput(
            chunk_id=chunk_id,
            raw_size=len(chunk_bytes),
            stored_size=sealed.stored_size,
            encryption=sealed.meta,
            shards=ordered_placements,
        )

    async def _put_single_shard(
        self,
        node: NodeRecord,
        *,
        chunk_id: str,
        shard_index: int,
        is_parity: bool,
        shard_bytes: bytes,
    ) -> ShardPlacement:
        return await put_verified_shard(
            self._client,
            self._semaphore,
            node,
            chunk_id=chunk_id,
            shard_index=shard_index,
            is_parity=is_parity,
            shard_bytes=shard_bytes,
        )

    async def _cleanup_uploaded_shards(
        self,
        uploaded_records: Iterable[tuple[str, str, int]],
    ) -> None:
        targets = tuple(uploaded_records)
        if not targets:
            return

        async def _delete(endpoint: str, chunk_id: str, shard_index: int) -> None:
            url = f"{endpoint.rstrip('/')}/shards/{chunk_id}/{shard_index}"
            with contextlib.suppress(httpx.HTTPError):
                async with self._semaphore:
                    await self._client.delete(url)

        await asyncio.gather(
            *(_delete(ep, cid, idx) for ep, cid, idx in targets),
            return_exceptions=True,
        )

    async def _fetch_and_decode_chunk(
        self,
        desc: ChunkDescriptor,
        nodes_by_id: Mapping[str, NodeRecord],
        *,
        expected_aad_context: str | None,
        read_repair: bool,
    ) -> tuple[bytes, ReadRepairReport]:
        k = desc.erasure.data_shards
        total = desc.erasure.total_shards
        if len(desc.shards) < k:
            raise InsufficientShardsError(
                f"chunk {desc.chunk_id} only records {len(desc.shards)} shards (need {k})"
            )

        def _priority_key(placement: ShardPlacement) -> tuple[int, int, int, int]:
            node = nodes_by_id.get(placement.node_id)
            node_online = node is not None and node.status == NodeStatus.ONLINE
            node_not_offline = node is not None and node.status != NodeStatus.OFFLINE
            healthy_placement = placement.status == ShardStatus.HEALTHY
            return (
                0 if (healthy_placement and node_online) else 1,
                0 if node_not_offline else 1,
                0 if not placement.is_parity else 1,
                placement.shard_index,
            )

        ordered = sorted(desc.shards, key=_priority_key)
        shard_slots: list[bytes | None] = [None] * total
        outcomes_by_index: dict[int, ShardFetchOutcome] = {}
        valid_count = 0

        async def _fetch_batch(batch: Sequence[ShardPlacement]) -> None:
            nonlocal valid_count
            if not batch:
                return
            fetched = await asyncio.gather(
                *(
                    fetch_verified_shard(
                        self._client,
                        self._semaphore,
                        nodes_by_id.get(placement.node_id),
                        desc.chunk_id,
                        placement,
                    )
                    for placement in batch
                )
            )
            for outcome in fetched:
                outcomes_by_index[outcome.shard_index] = outcome
                if outcome.outcome == "healthy" and outcome.payload is not None:
                    if shard_slots[outcome.shard_index] is None:
                        shard_slots[outcome.shard_index] = outcome.payload
                        valid_count += 1

        await _fetch_batch(ordered[:k])

        if valid_count < k:
            remaining = ordered[k:]
            non_offline = [
                p
                for p in remaining
                if (node := nodes_by_id.get(p.node_id)) is not None
                and node.status != NodeStatus.OFFLINE
            ]
            offline_fallback = [p for p in remaining if p not in non_offline]
            await _fetch_batch(non_offline)
            if valid_count < k and offline_fallback:
                await _fetch_batch(offline_fallback)

        self._record_detected_anomalies(desc.chunk_id, outcomes_by_index)

        if valid_count < k:
            raise InsufficientShardsError(
                f"chunk {desc.chunk_id} recovered {valid_count}/{k} required shards"
            )

        codec = ReedSolomonCodec.from_config(desc.erasure)
        ciphertext = codec.decode(shard_slots, original_size=desc.stored_size)

        if desc.encryption is not None:
            plaintext = self._keyring.open_chunk(
                ciphertext,
                desc.encryption,
                chunk_id=desc.chunk_id,
                expected_aad_context=expected_aad_context,
                verify_address=True,
            )
        else:
            self._keyring.verify_address(ciphertext, desc.chunk_id)
            plaintext = ciphertext

        if len(plaintext) != desc.raw_size:
            raise ShardCorruptError(
                f"decoded chunk {desc.chunk_id} size {len(plaintext)} != raw_size {desc.raw_size}"
            )

        report = await self._maybe_inline_read_repair(
            desc,
            shard_slots,
            outcomes_by_index,
            nodes_by_id,
            enabled=read_repair,
        )
        return plaintext, report

    def _record_detected_anomalies(
        self,
        chunk_id: str,
        outcomes_by_index: Mapping[int, ShardFetchOutcome],
    ) -> None:
        for outcome in outcomes_by_index.values():
            if outcome.outcome == "corrupt":
                with contextlib.suppress(CatalogError):
                    self._catalog.update_shard_status(
                        chunk_id,
                        outcome.shard_index,
                        ShardStatus.CORRUPT,
                    )
            elif outcome.outcome == "missing":
                with contextlib.suppress(CatalogError):
                    self._catalog.update_shard_status(
                        chunk_id,
                        outcome.shard_index,
                        ShardStatus.MISSING,
                    )

    async def _maybe_inline_read_repair(
        self,
        desc: ChunkDescriptor,
        shard_slots: Sequence[bytes | None],
        outcomes_by_index: Mapping[int, ShardFetchOutcome],
        nodes_by_id: Mapping[str, NodeRecord],
        *,
        enabled: bool,
    ) -> ReadRepairReport:
        corrupt_found = sum(1 for o in outcomes_by_index.values() if o.outcome == "corrupt")
        missing_found = sum(1 for o in outcomes_by_index.values() if o.outcome == "missing")
        if not enabled:
            return ReadRepairReport(
                chunks_checked=1,
                corrupt_shards_found=corrupt_found,
                missing_shards_found=missing_found,
            )

        targets: list[tuple[ShardPlacement, Literal["corrupt", "missing", "unreachable", "degraded"]]] = []
        for placement in desc.shards:
            outcome = outcomes_by_index.get(placement.shard_index)
            if outcome is not None:
                if outcome.outcome == "corrupt":
                    targets.append((placement, "corrupt"))
                elif outcome.outcome == "missing":
                    targets.append((placement, "missing"))
                elif outcome.outcome == "unreachable" and self._relocate_on_read_repair:
                    targets.append((placement, "unreachable"))
            elif placement.status != ShardStatus.HEALTHY:
                node = nodes_by_id.get(placement.node_id)
                node_offline = node is not None and node.status == NodeStatus.OFFLINE
                if not node_offline or self._relocate_on_read_repair:
                    reason: Literal["corrupt", "missing", "degraded"] = (
                        "corrupt"
                        if placement.status == ShardStatus.CORRUPT
                        else "missing"
                        if placement.status == ShardStatus.MISSING
                        else "degraded"
                    )
                    targets.append((placement, reason))

        if not targets:
            return ReadRepairReport(
                chunks_checked=1,
                corrupt_shards_found=corrupt_found,
                missing_shards_found=missing_found,
            )

        async with self._acquire_chunk_locks([desc.chunk_id]):
            current_desc = self._catalog.get_chunk(desc.chunk_id)
            if current_desc is None:
                return ReadRepairReport(
                    chunks_checked=1,
                    corrupt_shards_found=corrupt_found,
                    missing_shards_found=missing_found,
                )
            reconstructed = reconstruct_and_verify_shards(
                current_desc,
                shard_slots,
                verify_aead=False,
            )
            repair_records = await repair_chunk_shards(
                self._catalog,
                self._client,
                self._semaphore,
                current_desc,
                reconstructed,
                targets,
                nodes_by_id,
                relocate_on_failure=self._relocate_on_read_repair,
            )

        repaired = sum(1 for r in repair_records if r.outcome == "repaired")
        relocated = sum(1 for r in repair_records if r.outcome == "relocated")
        failures = sum(1 for r in repair_records if r.outcome == "repair_failed")
        return ReadRepairReport(
            chunks_checked=1,
            chunks_repaired=1 if (repaired + relocated) > 0 else 0,
            corrupt_shards_found=corrupt_found,
            missing_shards_found=missing_found,
            shards_repaired=repaired,
            shards_relocated=relocated,
            repair_failures=failures,
        )
