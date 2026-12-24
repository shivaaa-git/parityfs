from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pytest

from parityfs.exceptions import (
    ChunkConflictError,
    MissingChunkMetadataError,
    NodeNotFoundError,
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    VersionConflictError,
)
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.metadata.manifest import ChunkInput, build_manifest
from parityfs.models import (
    ChunkDescriptor,
    CipherAlgorithm,
    EncryptionEnvelopeMeta,
    ErasureConfig,
    NodeRecord,
    NodeStatus,
    ObjectStatus,
    ShardPlacement,
    ShardStatus,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _register_default_nodes(catalog: MetadataCatalog, count: int = 3) -> None:
    for idx in range(count):
        catalog.register_node(
            NodeRecord(
                node_id=f"node-{idx}",
                endpoint=f"http://127.0.0.1:{9100 + idx}",
                status=NodeStatus.ONLINE,
                capacity_bytes=10_000_000,
            )
        )


def test_catalog_enables_wal_and_tracks_schema_version(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "catalog.db"
    with MetadataCatalog(db_path) as catalog:
        assert catalog.journal_mode == "wal"
        assert catalog.schema_version >= 1
        assert catalog.current_epoch() == 1
        stats = catalog.get_stats()
        assert stats.active_objects == 0
        assert stats.dedup_ratio == 1.0


def test_put_get_inspect_manifest_and_deduplication(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    chunk_shared = b"shared-block-" * 64
    chunk_unique_a = b"unique-a-" * 32
    chunk_unique_b = b"unique-b-" * 32

    id_shared = _sha256(chunk_shared)
    id_a = _sha256(chunk_unique_a)
    id_b = _sha256(chunk_unique_b)

    erasure = ErasureConfig(data_shards=2, parity_shards=1)

    with MetadataCatalog(db_path) as catalog:
        _register_default_nodes(catalog, 3)

        shards_shared = tuple(
            ShardPlacement(
                shard_index=i,
                is_parity=(i >= 2),
                node_id=f"node-{i}",
                shard_hash=_sha256(f"shared-shard-{i}".encode()),
                size_bytes=512,
            )
            for i in range(3)
        )

        # Object 1 uses [shared, unique_a, shared] -> self-deduplicated + cross-deduplicated
        m1, d1 = build_manifest(
            object_key="datasets/run1.bin",
            content_sha256=_sha256(chunk_shared + chunk_unique_a + chunk_shared),
            chunk_inputs=[
                ChunkInput(chunk_id=id_shared, raw_size=len(chunk_shared), shards=shards_shared),
                ChunkInput(chunk_id=id_a, raw_size=len(chunk_unique_a)),
                ChunkInput(chunk_id=id_shared, raw_size=len(chunk_shared)),
            ],
            erasure=erasure,
        )
        committed_1 = catalog.put_manifest(m1, d1)
        assert committed_1.version_id == 1
        assert committed_1.epoch == 2

        # Object 2 reuses id_shared without re-supplying its descriptor
        m2, d2 = build_manifest(
            object_key="datasets/run2.bin",
            content_sha256=_sha256(chunk_shared + chunk_unique_b),
            chunk_inputs=[
                ChunkInput(chunk_id=id_shared, raw_size=len(chunk_shared)),
                ChunkInput(chunk_id=id_b, raw_size=len(chunk_unique_b)),
            ],
            erasure=erasure,
        )
        committed_2 = catalog.put_manifest(m2, [d for d in d2 if d.chunk_id != id_shared])
        assert committed_2.version_id == 1
        assert committed_2.epoch == 3

        assert catalog.get_chunk_ref_count(id_shared) == 3
        assert catalog.get_chunk_ref_count(id_a) == 1
        assert catalog.get_chunk_ref_count(id_b) == 1

        fetched = catalog.get_manifest("datasets/run1.bin")
        assert fetched.object_key == "datasets/run1.bin"
        assert len(fetched.chunks) == 3

        inspected = catalog.inspect_manifest("datasets/run1.bin")
        assert inspected.unique_chunk_count == 2
        assert inspected.total_chunk_refs == 3
        assert len(inspected.chunks[id_shared].shards) == 3

        stats = catalog.get_stats()
        expected_logical = (2 * len(chunk_shared) + len(chunk_unique_a)) + (
            len(chunk_shared) + len(chunk_unique_b)
        )
        expected_unique = len(chunk_shared) + len(chunk_unique_a) + len(chunk_unique_b)
        assert stats.active_objects == 2
        assert stats.unique_chunks == 3
        assert stats.total_shard_placements == 3
        assert stats.logical_bytes == expected_logical
        assert stats.unique_raw_chunk_bytes == expected_unique
        assert stats.dedup_ratio == pytest.approx(expected_logical / expected_unique)


def test_overwrite_cas_tombstone_and_grace_epoch_purge(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    b1 = b"v1-data-" * 16
    b2 = b"v2-data-" * 16
    c1 = _sha256(b1)
    c2 = _sha256(b2)

    with MetadataCatalog(db_path) as catalog:
        m1, d1 = build_manifest("models/weights.bin", [ChunkInput(chunk_id=c1, raw_size=len(b1))], _sha256(b1))
        v1 = catalog.put_manifest(m1, d1)
        assert v1.version_id == 1

        # Reject duplicate put when overwrite=False
        m2, d2 = build_manifest("models/weights.bin", [ChunkInput(chunk_id=c2, raw_size=len(b2))], _sha256(b2))
        with pytest.raises(ObjectAlreadyExistsError):
            catalog.put_manifest(m2, d2, overwrite=False)

        # Wrong expected_version fails CAS
        with pytest.raises(VersionConflictError):
            catalog.put_manifest(m2, d2, overwrite=True, expected_version=99)

        # Overwrite with matching expected_version succeeds and tombstones v1
        v2 = catalog.put_manifest(m2, d2, overwrite=True, expected_version=1)
        assert v2.version_id == 2
        assert catalog.get_manifest("models/weights.bin").version_id == 2

        v1_tombstone = catalog.get_manifest("models/weights.bin", version_id=1, include_tombstoned=True)
        assert v1_tombstone.status == ObjectStatus.TOMBSTONED
        assert v1_tombstone.deleted_epoch == v2.epoch

        # Soft-delete latest v2
        tombstoned_v2 = catalog.delete_object("models/weights.bin")
        assert tombstoned_v2.status == ObjectStatus.TOMBSTONED
        assert tombstoned_v2.version_id == 2

        with pytest.raises(ObjectNotFoundError):
            catalog.get_manifest("models/weights.bin")

        # Chunks stay protected during tombstone grace window
        assert catalog.list_unreferenced_chunks() == []

        # Re-creating key after tombstone is allowed with overwrite=False and bumps version_id
        m3, d3 = build_manifest("models/weights.bin", [ChunkInput(chunk_id=c2, raw_size=len(b2))], _sha256(b2))
        v3 = catalog.put_manifest(m3, d3, overwrite=False)
        assert v3.version_id == 3

        # Advance epoch and purge tombstones created before current epoch
        cutoff = catalog.advance_epoch()
        purged = catalog.purge_tombstones(before_epoch=cutoff)
        assert purged == 2

        # c1 was only referenced by purged v1 -> now unreferenced; c2 still referenced by active v3
        unreferenced = catalog.list_unreferenced_chunks()
        assert [c.chunk_id for c in unreferenced] == [c1]
        assert catalog.get_chunk_ref_count(c2) == 1

        deleted_chunks = catalog.delete_unreferenced_chunks([c1, c2])
        assert deleted_chunks == 1
        assert catalog.get_chunk(c1) is None
        assert catalog.get_chunk(c2) is not None


def test_put_manifest_rolls_back_atomically_on_errors(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    cid = _sha256(b"payload")

    with MetadataCatalog(db_path) as catalog:
        epoch_before = catalog.current_epoch()

        # Missing chunk metadata
        m_missing, _ = build_manifest("broken/missing.bin", [ChunkInput(chunk_id=cid, raw_size=7)], cid)
        with pytest.raises(MissingChunkMetadataError):
            catalog.put_manifest(m_missing)
        assert catalog.current_epoch() == epoch_before
        assert catalog.list_objects() == []

        # Unregistered shard node
        m_bad_node, d_bad_node = build_manifest(
            "broken/node.bin",
            [
                ChunkInput(
                    chunk_id=cid,
                    raw_size=7,
                    shards=(
                        ShardPlacement(
                            shard_index=0,
                            is_parity=False,
                            node_id="missing-node",
                            shard_hash=cid,
                            size_bytes=7,
                        ),
                    ),
                )
            ],
            cid,
        )
        with pytest.raises(NodeNotFoundError):
            catalog.put_manifest(m_bad_node, d_bad_node)
        assert catalog.current_epoch() == epoch_before
        assert catalog.get_chunk(cid) is None

        # Chunk descriptor raw_size conflict with existing chunk
        m_ok, d_ok = build_manifest("ok/file.bin", [ChunkInput(chunk_id=cid, raw_size=7)], cid)
        catalog.put_manifest(m_ok, d_ok)

        m_conflict, d_conflict = build_manifest(
            "bad/conflict.bin",
            [ChunkInput(chunk_id=cid, raw_size=99)],
            _sha256(b"different"),
        )
        with pytest.raises(ChunkConflictError):
            catalog.put_manifest(m_conflict, d_conflict)
        assert catalog.get_chunk_ref_count(cid) == 1


def test_list_objects_prefix_pagination_and_shard_status_updates(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    with MetadataCatalog(db_path) as catalog:
        _register_default_nodes(catalog, 2)
        for name in ("images/a.png", "images/b.png", "logs/today.txt"):
            payload = name.encode()
            cid = _sha256(payload)
            shards = (
                ShardPlacement(
                    shard_index=0,
                    is_parity=False,
                    node_id="node-0",
                    shard_hash=cid,
                    size_bytes=len(payload),
                ),
            )
            m, d = build_manifest(
                name,
                [ChunkInput(chunk_id=cid, raw_size=len(payload), shards=shards)],
                cid,
                erasure=ErasureConfig(data_shards=1, parity_shards=0),
            )
            catalog.put_manifest(m, d)

        imgs = catalog.list_objects(prefix="images/")
        assert [obj.object_key for obj in imgs] == ["images/a.png", "images/b.png"]
        paged = catalog.list_objects(prefix="images/", limit=1, offset=1)
        assert [obj.object_key for obj in paged] == ["images/b.png"]

        target_cid = _sha256(b"images/a.png")
        now = datetime.now(timezone.utc)
        updated = catalog.update_shard_status(target_cid, 0, ShardStatus.CORRUPT, verified_at=now)
        assert updated.status == ShardStatus.CORRUPT
        assert updated.verified_at == now

        node_updated = catalog.update_node_status("node-1", NodeStatus.DEGRADED, used_bytes=2048)
        assert node_updated.status == NodeStatus.DEGRADED
        assert node_updated.used_bytes == 2048


def test_concurrent_wal_writers_and_readers(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent.db"
    with MetadataCatalog(db_path) as init_catalog:
        _register_default_nodes(init_catalog, 2)

    def write_worker(idx: int) -> str:
        key = f"concurrent/item-{idx:02d}.bin"
        payload = f"payload-{idx}".encode()
        cid = _sha256(payload)
        m, d = build_manifest(key, [ChunkInput(chunk_id=cid, raw_size=len(payload))], cid)
        with MetadataCatalog(db_path) as worker_catalog:
            worker_catalog.put_manifest(m, d)
            fetched = worker_catalog.get_manifest(key)
            return fetched.object_key

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(write_worker, range(18)))

    assert len(results) == 18
    with MetadataCatalog(db_path) as verify_catalog:
        listed = verify_catalog.list_objects(prefix="concurrent/", limit=50)
        assert len(listed) == 18
        assert verify_catalog.get_stats().active_objects == 18


def test_prefix_matching_is_case_sensitive_and_literal(tmp_path: Path) -> None:
    db_path = tmp_path / "prefix.db"
    with MetadataCatalog(db_path) as catalog:
        for key in ("dir_a/1.txt", "dirXa/2.txt", "Dir_a/3.txt", "100%/report.csv", "100x/other.csv"):
            payload = key.encode()
            cid = _sha256(payload)
            m, d = build_manifest(key, [ChunkInput(chunk_id=cid, raw_size=len(payload))], cid)
            catalog.put_manifest(m, d)

        assert [o.object_key for o in catalog.list_objects(prefix="dir_a/")] == ["dir_a/1.txt"]
        assert [o.object_key for o in catalog.list_objects(prefix="Dir_a/")] == ["Dir_a/3.txt"]
        assert [o.object_key for o in catalog.list_objects(prefix="100%/")] == ["100%/report.csv"]


def test_empty_object_and_encryption_metadata_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "enc.db"
    enc_meta = EncryptionEnvelopeMeta(
        algorithm=CipherAlgorithm.CHACHA20_POLY1305,
        key_id="kek-primary",
        key_version=3,
        nonce_hex="00112233445566778899aabb",
        aad_context="tenant=alpha",
    )
    payload = b"encrypted-chunk"
    cid = _sha256(payload)

    with MetadataCatalog(db_path) as catalog:
        m_empty, d_empty = build_manifest("zero.bin", [], _sha256(b""))
        catalog.put_manifest(m_empty, d_empty)
        assert catalog.inspect_manifest("zero.bin").unique_chunk_count == 0

        m_enc, d_enc = build_manifest(
            "secret.bin",
            [
                ChunkInput(
                    chunk_id=cid,
                    raw_size=len(payload),
                    stored_size=len(payload) + 16,
                    encryption=enc_meta,
                )
            ],
            cid,
        )
        catalog.put_manifest(m_enc, d_enc)
        inspected = catalog.inspect_manifest("secret.bin")
        assert inspected.chunks[cid].encryption == enc_meta
        assert inspected.chunks[cid].stored_size == len(payload) + 16

        # Conflicting encryption metadata on same chunk_id must fail
        m_bad, d_bad = build_manifest(
            "secret-conflict.bin",
            [
                ChunkInput(
                    chunk_id=cid,
                    raw_size=len(payload),
                    stored_size=len(payload) + 16,
                    encryption=enc_meta.model_copy(update={"key_version": 4}),
                )
            ],
            cid,
        )
        with pytest.raises(ChunkConflictError):
            catalog.put_manifest(m_bad, d_bad)


def test_in_memory_catalog_and_not_found_errors() -> None:
    with MetadataCatalog(":memory:") as catalog:
        assert catalog.journal_mode == "memory"
        with pytest.raises(ObjectNotFoundError):
            catalog.get_manifest("missing.bin")
        with pytest.raises(ObjectNotFoundError):
            catalog.delete_object("missing.bin")
        with pytest.raises(NodeNotFoundError):
            catalog.get_node("missing-node")
