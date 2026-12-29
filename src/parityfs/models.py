"""Pydantic v2 domain types for ParityFS manifests, chunks, shards, and nodes."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

_HEX_DIGEST_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")
_HEX_64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NONCE_24_RE = re.compile(r"^[0-9a-fA-F]{24}$")


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def normalize_utc(dt: datetime) -> datetime:
    """Ensure timestamps are timezone-aware in UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_hex_digest(value: str) -> str:
    if not _HEX_DIGEST_RE.fullmatch(value) or len(value) % 2 != 0:
        raise ValueError("digest must be an even-length hex string between 32 and 128 chars")
    return value.lower()


def _validate_hex64(value: str) -> str:
    if not _HEX_64_RE.fullmatch(value):
        raise ValueError("digest must be a 64-character hex string")
    return value.lower()


def _validate_nonce_hex(value: str) -> str:
    if not _NONCE_24_RE.fullmatch(value):
        raise ValueError("nonce_hex must be a 24-character (12-byte) hex string")
    return value.lower()


def _validate_object_key(value: str) -> str:
    if "\x00" in value or "\n" in value or "\r" in value:
        raise ValueError("object_key must not contain control or NUL characters")
    if not value.strip():
        raise ValueError("object_key must not be empty or whitespace-only")
    return value


HexDigest = Annotated[str, AfterValidator(_validate_hex_digest)]
Sha256Hex = Annotated[str, AfterValidator(_validate_hex64)]
NonceHex = Annotated[str, AfterValidator(_validate_nonce_hex)]
UtcDatetime = Annotated[datetime, AfterValidator(normalize_utc)]
ObjectKey = Annotated[str, Field(min_length=1, max_length=1024), AfterValidator(_validate_object_key)]


class NodeStatus(StrEnum):
    """Operational state of a storage shard node."""

    ONLINE = "online"
    DEGRADED = "degraded"
    OFFLINE = "offline"


class ShardStatus(StrEnum):
    """Integrity state of an individual erasure-coded shard."""

    HEALTHY = "healthy"
    MISSING = "missing"
    CORRUPT = "corrupt"
    REPAIRING = "repairing"


class ObjectStatus(StrEnum):
    """Lifecycle state of an object manifest in the catalog."""

    ACTIVE = "active"
    TOMBSTONED = "tombstoned"


class GCRunPhase(StrEnum):
    """Execution phase of a persistent two-phase mark-and-sweep GC run."""

    MARKING = "marking"
    SWEEPING = "sweeping"
    COMPLETED = "completed"


class GCCandidateState(StrEnum):
    """Per-chunk progress state within a persistent GC sweep run."""

    MARKED = "marked"
    SHARDS_DELETED = "shards_deleted"
    RECLAIMED = "reclaimed"
    SUPERSEDED = "superseded"


class CipherAlgorithm(StrEnum):
    """Authenticated encryption algorithm applied to chunk payloads."""

    CHACHA20_POLY1305 = "chacha20-poly1305"
    NONE = "none"


class ErasureConfig(BaseModel):
    """Systematic Reed-Solomon (k, m) erasure coding profile over GF(2^8)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_shards: int = Field(default=4, ge=1, le=255)
    parity_shards: int = Field(default=2, ge=0, le=255)
    matrix_type: Literal["cauchy_gf256"] = "cauchy_gf256"

    @model_validator(mode="after")
    def _validate_gf256_shard_limit(self) -> ErasureConfig:
        if self.data_shards + self.parity_shards > 255:
            raise ValueError("data_shards + parity_shards must not exceed 255 for GF(2^8)")
        return self

    @property
    def total_shards(self) -> int:
        """Total number of systematic data and parity shards."""
        return self.data_shards + self.parity_shards

    @property
    def fault_tolerance(self) -> int:
        """Maximum simultaneous shard losses tolerated."""
        return self.parity_shards


class ChunkingConfig(BaseModel):
    """Content-defined or fixed-size chunking parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    algorithm: Literal["fastcdc", "fixed"] = "fastcdc"
    min_size: int = Field(default=4096, ge=256)
    avg_size: int = Field(default=16384, ge=256)
    max_size: int = Field(default=65536, ge=256)

    @model_validator(mode="after")
    def _validate_size_ordering(self) -> ChunkingConfig:
        if not (self.min_size <= self.avg_size <= self.max_size):
            raise ValueError("chunk sizes must satisfy min_size <= avg_size <= max_size")
        return self


class EncryptionEnvelopeMeta(BaseModel):
    """AEAD encryption and key-rotation metadata for a stored chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    algorithm: CipherAlgorithm = CipherAlgorithm.CHACHA20_POLY1305
    key_id: str = Field(min_length=1, max_length=128)
    key_version: int = Field(default=1, ge=1)
    nonce_hex: NonceHex | None = None
    aad_context: str = Field(default="", max_length=512)


class ShardPlacement(BaseModel):
    """Cluster placement and integrity metadata for one erasure-coded shard."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shard_index: int = Field(ge=0, lt=255)
    is_parity: bool
    node_id: str = Field(min_length=1, max_length=128)
    shard_hash: HexDigest
    size_bytes: int = Field(ge=0)
    status: ShardStatus = ShardStatus.HEALTHY
    verified_at: UtcDatetime | None = None


class ChunkDescriptor(BaseModel):
    """Deduplicated content-addressed chunk metadata and shard placement map."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: HexDigest
    raw_size: int = Field(gt=0)
    stored_size: int = Field(gt=0)
    erasure: ErasureConfig = Field(default_factory=ErasureConfig)
    encryption: EncryptionEnvelopeMeta | None = None
    shards: tuple[ShardPlacement, ...] = ()
    created_at: UtcDatetime = Field(default_factory=utc_now)
    last_scrubbed_at: UtcDatetime | None = None

    @model_validator(mode="after")
    def _validate_shards(self) -> ChunkDescriptor:
        if not self.shards:
            return self

        seen_indices: set[int] = set()
        total = self.erasure.total_shards
        for shard in self.shards:
            if shard.shard_index in seen_indices:
                raise ValueError(f"duplicate shard_index {shard.shard_index}")
            if shard.shard_index >= total:
                raise ValueError(
                    f"shard_index {shard.shard_index} exceeds total_shards {total}"
                )
            expected_parity = shard.shard_index >= self.erasure.data_shards
            if shard.is_parity != expected_parity:
                raise ValueError(
                    f"shard_index {shard.shard_index} must have is_parity={expected_parity}"
                )
            seen_indices.add(shard.shard_index)

        ordered = tuple(sorted(self.shards, key=lambda s: s.shard_index))
        object.__setattr__(self, "shards", ordered)
        return self


class ManifestChunkEntry(BaseModel):
    """Ordered byte-range reference from an object manifest to a chunk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seq_index: int = Field(ge=0)
    chunk_id: HexDigest
    offset: int = Field(ge=0)
    length: int = Field(gt=0)
    raw_digest: HexDigest | None = None


class ObjectManifest(BaseModel):
    """Canonical manifest describing an object, its chunks, and erasure policy."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_version: int = Field(default=1, ge=1)
    object_key: ObjectKey
    version_id: int = Field(default=1, ge=1)
    epoch: int = Field(default=1, ge=1)
    status: ObjectStatus = ObjectStatus.ACTIVE
    size_bytes: int = Field(ge=0)
    content_sha256: Sha256Hex
    content_type: str = Field(default="application/octet-stream", min_length=1, max_length=256)
    erasure: ErasureConfig = Field(default_factory=ErasureConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    chunks: tuple[ManifestChunkEntry, ...] = ()
    metadata: dict[str, str] = Field(default_factory=dict)
    created_at: UtcDatetime = Field(default_factory=utc_now)
    deleted_at: UtcDatetime | None = None
    deleted_epoch: int | None = None

    @model_validator(mode="after")
    def _validate_manifest_invariants(self) -> ObjectManifest:
        self._validate_chunk_layout()
        self._validate_lifecycle_fields()
        return self

    def _validate_chunk_layout(self) -> None:
        if self.size_bytes == 0:
            if self.chunks:
                raise ValueError("zero-byte object manifest must not contain chunks")
            return

        if not self.chunks:
            raise ValueError("non-empty object manifest must contain at least one chunk")

        expected_offset = 0
        for expected_seq, entry in enumerate(self.chunks):
            if entry.seq_index != expected_seq:
                raise ValueError(
                    f"chunk seq_index {entry.seq_index} out of order (expected {expected_seq})"
                )
            if entry.offset != expected_offset:
                raise ValueError(
                    f"chunk offset {entry.offset} creates gap/overlap (expected {expected_offset})"
                )
            expected_offset += entry.length

        if expected_offset != self.size_bytes:
            raise ValueError(
                f"sum of chunk lengths ({expected_offset}) != size_bytes ({self.size_bytes})"
            )

    def _validate_lifecycle_fields(self) -> None:
        if self.status == ObjectStatus.ACTIVE:
            if self.deleted_at is not None or self.deleted_epoch is not None:
                raise ValueError("active manifest must not set deleted_at or deleted_epoch")
            return

        if self.deleted_at is None or self.deleted_epoch is None:
            raise ValueError("tombstoned manifest requires both deleted_at and deleted_epoch")
        if self.deleted_epoch < self.epoch:
            raise ValueError("deleted_epoch must be >= manifest epoch")

    def manifest_digest(self) -> str:
        """Compute deterministic SHA-256 hex digest over immutable manifest fields."""
        canonical_payload = {
            "manifest_version": self.manifest_version,
            "object_key": self.object_key,
            "version_id": self.version_id,
            "size_bytes": self.size_bytes,
            "content_sha256": self.content_sha256,
            "content_type": self.content_type,
            "erasure": self.erasure.model_dump(mode="json"),
            "chunking": self.chunking.model_dump(mode="json"),
            "chunks": [entry.model_dump(mode="json") for entry in self.chunks],
            "metadata": dict(sorted(self.metadata.items())),
        }
        encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


class NodeRecord(BaseModel):
    """Registered storage node capable of hosting erasure-coded shards."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    endpoint: str = Field(min_length=1, max_length=512)
    status: NodeStatus = NodeStatus.ONLINE
    zone: str = Field(default="default", min_length=1, max_length=64)
    capacity_bytes: int | None = Field(default=None, ge=0)
    used_bytes: int = Field(default=0, ge=0)
    last_heartbeat_at: UtcDatetime = Field(default_factory=utc_now)


class ObjectSummary(BaseModel):
    """Lightweight object listing projection returned by catalog queries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_key: str
    version_id: int
    epoch: int
    status: ObjectStatus
    size_bytes: int
    chunk_count: int
    content_sha256: str
    content_type: str
    created_at: UtcDatetime
    deleted_at: UtcDatetime | None = None
    deleted_epoch: int | None = None


class ManifestInspection(BaseModel):
    """Resolved object manifest paired with its deduplicated chunk descriptors."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest: ObjectManifest
    chunks: dict[str, ChunkDescriptor]
    unique_chunk_count: int = Field(ge=0)
    total_chunk_refs: int = Field(ge=0)
    unique_raw_bytes: int = Field(ge=0)
    manifest_digest: Sha256Hex


class CatalogStats(BaseModel):
    """Aggregate storage, deduplication, and cluster metrics from the catalog."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    current_epoch: int = Field(ge=1)
    total_manifests: int = Field(ge=0)
    active_objects: int = Field(ge=0)
    tombstoned_manifests: int = Field(ge=0)
    unique_chunks: int = Field(ge=0)
    reclaimable_chunks: int = Field(ge=0)
    total_shard_placements: int = Field(ge=0)
    logical_bytes: int = Field(ge=0)
    unique_raw_chunk_bytes: int = Field(ge=0)
    physical_stored_bytes: int = Field(ge=0)
    dedup_ratio: float = Field(ge=0.0)
    online_nodes: int = Field(ge=0)


class GCCandidateShard(BaseModel):
    """Snapshot of a physical shard scheduled for deletion during GC sweep."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shard_index: int = Field(ge=0, lt=255)
    node_id: str = Field(min_length=1, max_length=128)
    shard_hash: HexDigest
    size_bytes: int = Field(ge=0)


class GCCandidateRecord(BaseModel):
    """Persisted per-chunk state for crash-safe two-phase mark-and-sweep GC."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=128)
    chunk_id: HexDigest
    state: GCCandidateState
    pending_shards: tuple[GCCandidateShard, ...] = ()
    shards_deleted: int = Field(default=0, ge=0)
    bytes_reclaimed: int = Field(default=0, ge=0)


class GCRunRecord(BaseModel):
    """Persistent checkpoint record for a two-phase mark-and-sweep GC cycle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1, max_length=128)
    phase: GCRunPhase
    cutoff_epoch: int = Field(ge=1)
    grace_epochs: int = Field(ge=0)
    started_at: UtcDatetime
    mark_completed_at: UtcDatetime | None = None
    completed_at: UtcDatetime | None = None
    tombstones_purged: int = Field(default=0, ge=0)
    chunks_marked: int = Field(default=0, ge=0)
    chunks_swept: int = Field(default=0, ge=0)
    chunks_superseded: int = Field(default=0, ge=0)
    shards_deleted: int = Field(default=0, ge=0)
    bytes_reclaimed: int = Field(default=0, ge=0)
