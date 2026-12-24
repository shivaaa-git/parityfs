from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from parityfs.models import (
    ChunkDescriptor,
    ChunkingConfig,
    CipherAlgorithm,
    EncryptionEnvelopeMeta,
    ErasureConfig,
    ManifestChunkEntry,
    NodeRecord,
    NodeStatus,
    ObjectManifest,
    ObjectStatus,
    ShardPlacement,
    ShardStatus,
)


def _hex64(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def test_erasure_config_validates_gf256_bounds() -> None:
    cfg = ErasureConfig(data_shards=4, parity_shards=2)
    assert cfg.total_shards == 6
    assert cfg.fault_tolerance == 2

    with pytest.raises(ValidationError):
        ErasureConfig(data_shards=0, parity_shards=2)

    with pytest.raises(ValidationError):
        ErasureConfig(data_shards=200, parity_shards=56)


def test_chunking_config_requires_ordered_thresholds() -> None:
    cfg = ChunkingConfig(algorithm="fastcdc", min_size=4096, avg_size=16384, max_size=65536)
    assert cfg.avg_size == 16384

    with pytest.raises(ValidationError):
        ChunkingConfig(min_size=16384, avg_size=8192, max_size=65536)

    with pytest.raises(ValidationError):
        ChunkingConfig(min_size=4096, avg_size=65536, max_size=32768)


def test_encryption_envelope_normalizes_and_validates_nonce() -> None:
    meta = EncryptionEnvelopeMeta(
        algorithm=CipherAlgorithm.CHACHA20_POLY1305,
        key_id="master-2026",
        key_version=2,
        nonce_hex="AABBCCDDEEFF001122334455",
        aad_context="chunk:v2",
    )
    assert meta.nonce_hex == "aabbccddeeff001122334455"

    with pytest.raises(ValidationError):
        EncryptionEnvelopeMeta(key_id="master-2026", nonce_hex="deadbeef")

    with pytest.raises(ValidationError):
        EncryptionEnvelopeMeta(key_id="master-2026", nonce_hex="zzzz" * 6)


def test_chunk_descriptor_validates_shard_parity_and_indices() -> None:
    erasure = ErasureConfig(data_shards=2, parity_shards=1)
    chunk_id = _hex64("chunk-1")
    shards = (
        ShardPlacement(
            shard_index=0,
            is_parity=False,
            node_id="node-a",
            shard_hash=_hex64("s0"),
            size_bytes=512,
        ),
        ShardPlacement(
            shard_index=2,
            is_parity=True,
            node_id="node-c",
            shard_hash=_hex64("s2"),
            size_bytes=512,
        ),
    )
    desc = ChunkDescriptor(
        chunk_id=chunk_id.upper(),
        raw_size=1024,
        stored_size=1024,
        erasure=erasure,
        shards=shards,
    )
    assert desc.chunk_id == chunk_id

    # Wrong is_parity flag for data shard index 0
    with pytest.raises(ValidationError):
        ChunkDescriptor(
            chunk_id=chunk_id,
            raw_size=1024,
            stored_size=1024,
            erasure=erasure,
            shards=(
                ShardPlacement(
                    shard_index=0,
                    is_parity=True,
                    node_id="node-a",
                    shard_hash=_hex64("bad"),
                    size_bytes=512,
                ),
            ),
        )

    # Duplicate shard index
    with pytest.raises(ValidationError):
        ChunkDescriptor(
            chunk_id=chunk_id,
            raw_size=1024,
            stored_size=1024,
            erasure=erasure,
            shards=(shards[0], shards[0]),
        )

    # Out-of-range shard index
    with pytest.raises(ValidationError):
        ChunkDescriptor(
            chunk_id=chunk_id,
            raw_size=1024,
            stored_size=1024,
            erasure=erasure,
            shards=(
                ShardPlacement(
                    shard_index=3,
                    is_parity=True,
                    node_id="node-d",
                    shard_hash=_hex64("s3"),
                    size_bytes=512,
                ),
            ),
        )


def test_object_manifest_enforces_chunk_contiguity_and_tombstone_invariants() -> None:
    c0 = _hex64("c0")
    c1 = _hex64("c1")
    manifest = ObjectManifest(
        object_key="datasets/sample.bin",
        size_bytes=1500,
        content_sha256=_hex64("payload"),
        chunks=(
            ManifestChunkEntry(seq_index=0, chunk_id=c0, offset=0, length=1000),
            ManifestChunkEntry(seq_index=1, chunk_id=c1, offset=1000, length=500),
        ),
        metadata={"owner": "ml-team"},
    )
    digest_a = manifest.manifest_digest()
    assert len(digest_a) == 64

    # Changing metadata alters canonical manifest digest
    manifest_b = manifest.model_copy(update={"metadata": {"owner": "storage-team"}})
    assert manifest_b.manifest_digest() != digest_a

    # Gap in byte offsets must fail
    with pytest.raises(ValidationError):
        ObjectManifest(
            object_key="datasets/bad-gap.bin",
            size_bytes=1500,
            content_sha256=_hex64("payload"),
            chunks=(
                ManifestChunkEntry(seq_index=0, chunk_id=c0, offset=0, length=1000),
                ManifestChunkEntry(seq_index=1, chunk_id=c1, offset=1001, length=500),
            ),
        )

    # Zero-byte object must have no chunks
    empty_manifest = ObjectManifest(
        object_key="empty.txt",
        size_bytes=0,
        content_sha256=hashlib.sha256(b"").hexdigest(),
        chunks=(),
    )
    assert empty_manifest.size_bytes == 0

    with pytest.raises(ValidationError):
        ObjectManifest(
            object_key="bad-empty.txt",
            size_bytes=0,
            content_sha256=hashlib.sha256(b"").hexdigest(),
            chunks=(ManifestChunkEntry(seq_index=0, chunk_id=c0, offset=0, length=10),),
        )

    # Tombstone invariants
    with pytest.raises(ValidationError):
        ObjectManifest(
            object_key="tombstone-missing-epoch.txt",
            size_bytes=0,
            content_sha256=hashlib.sha256(b"").hexdigest(),
            status=ObjectStatus.TOMBSTONED,
            deleted_at=datetime.now(timezone.utc),
            deleted_epoch=None,
        )


def test_object_manifest_json_roundtrip_and_node_record() -> None:
    manifest = ObjectManifest(
        object_key="logs/app.log",
        size_bytes=512,
        content_sha256=_hex64("app-log"),
        chunks=(ManifestChunkEntry(seq_index=0, chunk_id=_hex64("blk"), offset=0, length=512),),
    )
    encoded = manifest.model_dump_json()
    decoded = ObjectManifest.model_validate_json(encoded)
    assert decoded == manifest

    node = NodeRecord(
        node_id="shard-node-01",
        endpoint="http://127.0.0.1:9101",
        status=NodeStatus.ONLINE,
        capacity_bytes=1_000_000_000,
    )
    assert node.used_bytes == 0
    assert ShardStatus.HEALTHY == "healthy"
