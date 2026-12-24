from __future__ import annotations

import hashlib

import pytest

from parityfs.exceptions import InvalidManifestError
from parityfs.metadata.manifest import (
    ChunkInput,
    build_manifest,
    deserialize_manifest,
    serialize_manifest,
    verify_manifest_integrity,
)
from parityfs.models import ChunkingConfig, ErasureConfig, ShardPlacement


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_build_manifest_computes_offsets_and_deduplicates_descriptors() -> None:
    block_a = b"alpha-" * 100
    block_b = b"beta-" * 50
    hash_a = _sha256(block_a)
    hash_b = _sha256(block_b)
    full_payload = block_a + block_b + block_a

    erasure = ErasureConfig(data_shards=2, parity_shards=1)
    chunking = ChunkingConfig(algorithm="fixed", min_size=256, avg_size=512, max_size=4096)

    manifest, descriptors = build_manifest(
        object_key="archives/repeated.bin",
        content_sha256=_sha256(full_payload),
        chunk_inputs=[
            ChunkInput(
                chunk_id=hash_a,
                raw_size=len(block_a),
                raw_digest=hash_a,
                shards=(
                    ShardPlacement(
                        shard_index=0,
                        is_parity=False,
                        node_id="node-1",
                        shard_hash=hash_a,
                        size_bytes=300,
                    ),
                ),
            ),
            ChunkInput(chunk_id=hash_b, raw_size=len(block_b), raw_digest=hash_b),
            ChunkInput(chunk_id=hash_a, raw_size=len(block_a), raw_digest=hash_a),
        ],
        erasure=erasure,
        chunking=chunking,
        metadata={"source": "slice-test"},
    )

    assert manifest.size_bytes == len(full_payload)
    assert len(manifest.chunks) == 3
    assert [c.offset for c in manifest.chunks] == [0, len(block_a), len(block_a) + len(block_b)]
    # Repeated chunk_id yields only 2 unique descriptors
    assert len(descriptors) == 2

    descriptor_map = {d.chunk_id: d for d in descriptors}
    verify_manifest_integrity(manifest, descriptor_map)

    raw_json = serialize_manifest(manifest)
    roundtripped = deserialize_manifest(raw_json)
    assert roundtripped == manifest


def test_build_manifest_rejects_conflicting_duplicate_chunk_inputs() -> None:
    cid = _sha256(b"same-id")
    with pytest.raises(InvalidManifestError):
        build_manifest(
            object_key="bad/conflict.bin",
            content_sha256=_sha256(b"payload"),
            chunk_inputs=[
                ChunkInput(chunk_id=cid, raw_size=128),
                ChunkInput(chunk_id=cid, raw_size=256),
            ],
        )


def test_verify_manifest_integrity_detects_missing_or_mismatched_chunks() -> None:
    data = b"hello-parityfs"
    cid = _sha256(data)
    manifest, descriptors = build_manifest(
        object_key="docs/hello.txt",
        content_sha256=cid,
        chunk_inputs=[ChunkInput(chunk_id=cid, raw_size=len(data))],
    )

    with pytest.raises(InvalidManifestError):
        verify_manifest_integrity(manifest, {})

    altered = descriptors[0].model_copy(update={"raw_size": len(data) + 1})
    with pytest.raises(InvalidManifestError):
        verify_manifest_integrity(manifest, {cid: altered})


def test_build_empty_object_manifest_and_reject_bad_json() -> None:
    manifest, descriptors = build_manifest(
        object_key="empty.dat",
        content_sha256=_sha256(b""),
        chunk_inputs=[],
    )
    assert manifest.size_bytes == 0
    assert descriptors == []
    verify_manifest_integrity(manifest, {})

    with pytest.raises(InvalidManifestError):
        deserialize_manifest("{not-json")
