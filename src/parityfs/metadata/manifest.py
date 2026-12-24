"""Manifest slice construction, verification, and canonical serialization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from parityfs.exceptions import InvalidManifestError
from parityfs.models import (
    ChunkDescriptor,
    ChunkingConfig,
    EncryptionEnvelopeMeta,
    ErasureConfig,
    HexDigest,
    ManifestChunkEntry,
    ObjectManifest,
    ShardPlacement,
)


class ChunkInput(BaseModel):
    """Input chunk specification used to assemble an ObjectManifest slice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: HexDigest
    raw_size: int = Field(gt=0)
    stored_size: int | None = Field(default=None, gt=0)
    raw_digest: HexDigest | None = None
    encryption: EncryptionEnvelopeMeta | None = None
    shards: tuple[ShardPlacement, ...] = ()


def build_manifest(
    object_key: str,
    chunk_inputs: Sequence[ChunkInput],
    content_sha256: str,
    *,
    erasure: ErasureConfig | None = None,
    chunking: ChunkingConfig | None = None,
    content_type: str = "application/octet-stream",
    metadata: Mapping[str, str] | None = None,
) -> tuple[ObjectManifest, list[ChunkDescriptor]]:
    """Build a validated ObjectManifest and deduplicated ChunkDescriptor list."""
    effective_erasure = erasure or ErasureConfig()
    effective_chunking = chunking or ChunkingConfig()

    entries: list[ManifestChunkEntry] = []
    descriptors_by_id: dict[str, ChunkDescriptor] = {}
    offset = 0

    for seq_index, item in enumerate(chunk_inputs):
        stored_size = item.stored_size if item.stored_size is not None else item.raw_size
        try:
            candidate = ChunkDescriptor(
                chunk_id=item.chunk_id,
                raw_size=item.raw_size,
                stored_size=stored_size,
                erasure=effective_erasure,
                encryption=item.encryption,
                shards=item.shards,
            )
        except ValidationError as exc:
            raise InvalidManifestError(f"invalid chunk descriptor at index {seq_index}: {exc}") from exc

        existing = descriptors_by_id.get(candidate.chunk_id)
        if existing is not None:
            _ensure_compatible_descriptor(existing, candidate)
            if not existing.shards and candidate.shards:
                descriptors_by_id[candidate.chunk_id] = candidate
        else:
            descriptors_by_id[candidate.chunk_id] = candidate

        entries.append(
            ManifestChunkEntry(
                seq_index=seq_index,
                chunk_id=candidate.chunk_id,
                offset=offset,
                length=candidate.raw_size,
                raw_digest=item.raw_digest,
            )
        )
        offset += candidate.raw_size

    try:
        manifest = ObjectManifest(
            object_key=object_key,
            size_bytes=offset,
            content_sha256=content_sha256,
            content_type=content_type,
            erasure=effective_erasure,
            chunking=effective_chunking,
            chunks=tuple(entries),
            metadata=dict(metadata) if metadata else {},
        )
    except ValidationError as exc:
        raise InvalidManifestError(f"invalid manifest for {object_key!r}: {exc}") from exc

    return manifest, list(descriptors_by_id.values())


def _ensure_compatible_descriptor(existing: ChunkDescriptor, candidate: ChunkDescriptor) -> None:
    if (
        existing.raw_size != candidate.raw_size
        or existing.stored_size != candidate.stored_size
        or existing.encryption != candidate.encryption
    ):
        raise InvalidManifestError(
            f"conflicting chunk metadata for duplicate chunk_id {candidate.chunk_id}"
        )
    if existing.shards and candidate.shards and existing.shards != candidate.shards:
        raise InvalidManifestError(
            f"conflicting shard placement for duplicate chunk_id {candidate.chunk_id}"
        )


def verify_manifest_integrity(
    manifest: ObjectManifest,
    chunk_descriptors: Mapping[str, ChunkDescriptor],
) -> None:
    """Verify every manifest chunk entry matches its descriptor and erasure policy."""
    for entry in manifest.chunks:
        descriptor = chunk_descriptors.get(entry.chunk_id)
        if descriptor is None:
            raise InvalidManifestError(
                f"manifest {manifest.object_key!r} references missing chunk {entry.chunk_id}"
            )
        if descriptor.raw_size != entry.length:
            raise InvalidManifestError(
                f"chunk {entry.chunk_id} length mismatch: manifest={entry.length}, "
                f"descriptor={descriptor.raw_size}"
            )
        if descriptor.erasure != manifest.erasure:
            raise InvalidManifestError(
                f"chunk {entry.chunk_id} erasure config differs from manifest policy"
            )


def serialize_manifest(manifest: ObjectManifest) -> str:
    """Serialize an ObjectManifest to canonical JSON text."""
    return manifest.model_dump_json()


def deserialize_manifest(payload: str) -> ObjectManifest:
    """Parse and validate an ObjectManifest from JSON text."""
    try:
        return ObjectManifest.model_validate_json(payload)
    except ValidationError as exc:
        raise InvalidManifestError(f"failed to parse object manifest JSON: {exc}") from exc
