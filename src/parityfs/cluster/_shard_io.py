"""Shared async shard I/O, HRW placement, and verification helpers."""

from __future__ import annotations

import asyncio
import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import httpx

from parityfs.cluster.node import ShardMetadata
from parityfs.crypto.envelope import KeyRing
from parityfs.erasure.reed_solomon import ReedSolomonCodec
from parityfs.exceptions import (
    CatalogError,
    ClusterError,
    InvalidKeyError,
    KeyNotFoundError,
    ShardCorruptError,
)
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import ChunkDescriptor, NodeRecord, NodeStatus, ShardPlacement, ShardStatus


@dataclass(frozen=True, slots=True)
class ShardFetchOutcome:
    """Result of fetching and verifying a single shard from a storage node."""

    shard_index: int
    node_id: str
    outcome: Literal["healthy", "corrupt", "missing", "unreachable"]
    payload: bytes | None = None
    detail: str | None = None


def hrw_score(chunk_id: str, node_id: str) -> bytes:
    """Compute a 128-bit BLAKE2b Rendezvous Hashing score for (chunk_id, node_id)."""
    payload = f"{chunk_id}:{node_id}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).digest()


def hrw_rank_nodes(
    chunk_id: str,
    candidates: Sequence[NodeRecord],
    *,
    exclude_node_ids: set[str] | None = None,
) -> list[NodeRecord]:
    """Rank eligible nodes by zone-spread Highest Random Weight (HRW) score."""
    excluded = exclude_node_ids or set()
    eligible = [node for node in candidates if node.node_id not in excluded]
    if not eligible:
        return []

    scores = {node.node_id: hrw_score(chunk_id, node.node_id) for node in eligible}
    remaining = sorted(eligible, key=lambda n: scores[n.node_id], reverse=True)
    zone_counts: Counter[str] = Counter()
    selected: list[NodeRecord] = []

    while remaining:
        min_zone_count = min(zone_counts[node.zone] for node in remaining)
        for idx, node in enumerate(remaining):
            if zone_counts[node.zone] == min_zone_count:
                selected.append(remaining.pop(idx))
                zone_counts[node.zone] += 1
                break

    return selected


async def fetch_verified_shard(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    node: NodeRecord | None,
    chunk_id: str,
    placement: ShardPlacement,
) -> ShardFetchOutcome:
    """Fetch a shard over HTTP and verify its byte length and SHA-256 against the catalog."""
    if node is None:
        return ShardFetchOutcome(
            shard_index=placement.shard_index,
            node_id=placement.node_id,
            outcome="unreachable",
            detail="node is not registered in catalog",
        )

    url = f"{node.endpoint.rstrip('/')}/shards/{chunk_id}/{placement.shard_index}"
    try:
        async with semaphore:
            response = await client.get(url)
    except httpx.HTTPError as exc:
        return ShardFetchOutcome(
            shard_index=placement.shard_index,
            node_id=placement.node_id,
            outcome="unreachable",
            detail=str(exc),
        )

    if response.status_code == 404:
        return ShardFetchOutcome(
            shard_index=placement.shard_index,
            node_id=placement.node_id,
            outcome="missing",
            detail="shard missing on node",
        )
    if response.status_code == 500:
        return ShardFetchOutcome(
            shard_index=placement.shard_index,
            node_id=placement.node_id,
            outcome="corrupt",
            detail="node reported checksum mismatch on read",
        )
    if response.status_code != 200:
        return ShardFetchOutcome(
            shard_index=placement.shard_index,
            node_id=placement.node_id,
            outcome="unreachable",
            detail=f"HTTP {response.status_code}",
        )

    body = response.content
    if len(body) != placement.size_bytes:
        return ShardFetchOutcome(
            shard_index=placement.shard_index,
            node_id=placement.node_id,
            outcome="corrupt",
            detail=f"size mismatch: expected {placement.size_bytes}, got {len(body)}",
        )
    actual_hash = hashlib.sha256(body).hexdigest()
    if actual_hash != placement.shard_hash:
        return ShardFetchOutcome(
            shard_index=placement.shard_index,
            node_id=placement.node_id,
            outcome="corrupt",
            detail=f"sha256 mismatch: expected {placement.shard_hash}, got {actual_hash}",
        )

    return ShardFetchOutcome(
        shard_index=placement.shard_index,
        node_id=placement.node_id,
        outcome="healthy",
        payload=body,
    )


async def put_verified_shard(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    node: NodeRecord,
    *,
    chunk_id: str,
    shard_index: int,
    is_parity: bool,
    shard_bytes: bytes,
) -> ShardPlacement:
    """Upload a shard with SHA-256 verification and build its ShardPlacement."""
    shard_hash = hashlib.sha256(shard_bytes).hexdigest()
    url = f"{node.endpoint.rstrip('/')}/shards/{chunk_id}/{shard_index}"
    async with semaphore:
        response = await client.put(
            url,
            content=shard_bytes,
            headers={"X-Shard-Sha256": shard_hash},
        )
        response.raise_for_status()
        meta = ShardMetadata.model_validate(response.json())

    if meta.shard_hash != shard_hash or meta.size_bytes != len(shard_bytes):
        raise ShardCorruptError(
            f"node {node.node_id!r} returned mismatched metadata for ({chunk_id}, {shard_index})"
        )

    return ShardPlacement(
        shard_index=shard_index,
        is_parity=is_parity,
        node_id=node.node_id,
        shard_hash=shard_hash,
        size_bytes=len(shard_bytes),
        status=ShardStatus.HEALTHY,
        verified_at=meta.stored_at,
    )


async def delete_remote_shard(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    node: NodeRecord | None,
    *,
    chunk_id: str,
    shard_index: int,
    expected_sha256: str | None = None,
) -> Literal["deleted", "not_found", "conflict", "unreachable"]:
    """Delete a shard on a remote storage node with optional hash guard."""
    if node is None:
        return "unreachable"

    url = f"{node.endpoint.rstrip('/')}/shards/{chunk_id}/{shard_index}"
    params = {"expected_sha256": expected_sha256} if expected_sha256 is not None else None
    try:
        async with semaphore:
            response = await client.delete(url, params=params)
    except httpx.HTTPError:
        return "unreachable"

    if response.status_code == 200:
        return "deleted"
    if response.status_code == 404:
        return "not_found"
    if response.status_code == 409:
        return "conflict"
    return "unreachable"


def reconstruct_and_verify_shards(
    desc: ChunkDescriptor,
    valid_slots: Sequence[bytes | None],
    *,
    keyring: KeyRing | None = None,
    expected_aad_context: str | None = None,
    verify_aead: bool = True,
    ignore_missing_or_revoked_key: bool = False,
) -> list[bytes]:
    """Reconstruct all RS shards from >= k valid shards and verify integrity before repair."""
    codec = ReedSolomonCodec.from_config(desc.erasure)
    reconstructed = codec.reconstruct(valid_slots)
    k = desc.erasure.data_shards
    ciphertext = b"".join(reconstructed[:k])[: desc.stored_size]

    if verify_aead and keyring is not None:
        if desc.encryption is not None:
            try:
                plaintext = keyring.open_chunk(
                    ciphertext,
                    desc.encryption,
                    chunk_id=desc.chunk_id,
                    expected_aad_context=expected_aad_context,
                    verify_address=True,
                )
            except (InvalidKeyError, KeyNotFoundError):
                if not ignore_missing_or_revoked_key:
                    raise
                plaintext = None
        else:
            plaintext = ciphertext
            keyring.verify_address(plaintext, desc.chunk_id)

        if plaintext is not None and len(plaintext) != desc.raw_size:
            raise ShardCorruptError(
                f"reconstructed chunk {desc.chunk_id} size {len(plaintext)} != {desc.raw_size}"
            )

    for placement in desc.shards:
        candidate = reconstructed[placement.shard_index]
        if len(candidate) != placement.size_bytes:
            raise ShardCorruptError(
                f"reconstructed shard ({desc.chunk_id}, {placement.shard_index}) size "
                f"{len(candidate)} != {placement.size_bytes}"
            )
        if hashlib.sha256(candidate).hexdigest() != placement.shard_hash:
            raise ShardCorruptError(
                f"reconstructed shard ({desc.chunk_id}, {placement.shard_index}) checksum mismatch"
            )

    return reconstructed


@dataclass(frozen=True, slots=True)
class ShardRepairRecord:
    """Outcome of repairing or relocating one shard."""

    shard_index: int
    node_id: str
    outcome: Literal["repaired", "relocated", "repair_failed"]
    repaired_to_node_id: str | None = None
    detail: str | None = None


async def repair_chunk_shards(
    catalog: MetadataCatalog,
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    desc: ChunkDescriptor,
    reconstructed_shards: Sequence[bytes],
    targets: Sequence[tuple[ShardPlacement, Literal["corrupt", "missing", "unreachable", "degraded"]]],
    nodes_by_id: Mapping[str, NodeRecord],
    *,
    relocate_on_failure: bool,
) -> list[ShardRepairRecord]:
    """Repair corrupt/missing shards in-place or relocate onto healthy spare nodes."""
    if not targets:
        return []

    used_node_ids = {placement.node_id for placement in desc.shards}
    ranked_spares: list[NodeRecord] | None = None
    records: list[ShardRepairRecord] = []

    for placement, reason in targets:
        try:
            catalog.update_shard_status(
                desc.chunk_id,
                placement.shard_index,
                ShardStatus.REPAIRING,
            )
        except CatalogError:
            return records

        shard_bytes = reconstructed_shards[placement.shard_index]
        last_error: str | None = None
        repaired_record: ShardRepairRecord | None = None

        target_node = nodes_by_id.get(placement.node_id)
        if reason != "unreachable" and target_node is not None:
            try:
                updated = await put_verified_shard(
                    client,
                    semaphore,
                    target_node,
                    chunk_id=desc.chunk_id,
                    shard_index=placement.shard_index,
                    is_parity=placement.is_parity,
                    shard_bytes=shard_bytes,
                )
                catalog.update_shard_placement(
                    desc.chunk_id,
                    placement.shard_index,
                    shard_hash=updated.shard_hash,
                    size_bytes=updated.size_bytes,
                    status=ShardStatus.HEALTHY,
                    verified_at=updated.verified_at,
                )
                repaired_record = ShardRepairRecord(
                    shard_index=placement.shard_index,
                    node_id=placement.node_id,
                    outcome="repaired",
                )
            except (httpx.HTTPError, ClusterError, ValueError) as exc:
                last_error = str(exc)

        if repaired_record is None and relocate_on_failure:
            if ranked_spares is None:
                online_nodes = catalog.list_nodes(NodeStatus.ONLINE)
                ranked_spares = hrw_rank_nodes(
                    desc.chunk_id,
                    online_nodes,
                    exclude_node_ids=used_node_ids,
                )

            for spare in list(ranked_spares):
                if spare.node_id in used_node_ids:
                    continue
                try:
                    updated = await put_verified_shard(
                        client,
                        semaphore,
                        spare,
                        chunk_id=desc.chunk_id,
                        shard_index=placement.shard_index,
                        is_parity=placement.is_parity,
                        shard_bytes=shard_bytes,
                    )
                    used_node_ids.add(spare.node_id)
                    catalog.update_shard_placement(
                        desc.chunk_id,
                        placement.shard_index,
                        node_id=spare.node_id,
                        shard_hash=updated.shard_hash,
                        size_bytes=updated.size_bytes,
                        status=ShardStatus.HEALTHY,
                        verified_at=updated.verified_at,
                    )
                    repaired_record = ShardRepairRecord(
                        shard_index=placement.shard_index,
                        node_id=placement.node_id,
                        outcome="relocated",
                        repaired_to_node_id=spare.node_id,
                        detail=f"relocated from {placement.node_id} to {spare.node_id}",
                    )
                    break
                except (httpx.HTTPError, ClusterError, ValueError) as exc:
                    last_error = str(exc)

        if repaired_record is not None:
            records.append(repaired_record)
            continue

        fallback_status = (
            ShardStatus.CORRUPT if reason == "corrupt" else ShardStatus.MISSING
        )
        try:
            catalog.update_shard_status(desc.chunk_id, placement.shard_index, fallback_status)
        except CatalogError:
            pass
        records.append(
            ShardRepairRecord(
                shard_index=placement.shard_index,
                node_id=placement.node_id,
                outcome="repair_failed",
                detail=last_error or f"unable to repair {reason} shard",
            )
        )

    return records
