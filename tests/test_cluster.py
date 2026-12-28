from __future__ import annotations

import asyncio
import hashlib
import itertools
import os
import random
from pathlib import Path

import httpx
import pytest

from parityfs.cluster.coordinator import ClusterCoordinator
from parityfs.cluster.node import (
    NodeHealth,
    ShardMetadata,
    ShardNodeConfig,
    ShardNodeServer,
    ShardStore,
    create_node_app,
)
from parityfs.crypto.envelope import KeyRing
from parityfs.exceptions import (
    AuthenticationError,
    ClusterError,
    InsufficientNodesError,
    InsufficientShardsError,
    InvalidKeyError,
    NodeUnavailableError,
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    ParityFSError,
    VersionConflictError,
)
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import (
    ChunkingConfig,
    ErasureConfig,
    NodeStatus,
    ShardStatus,
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def _start_cluster(
    tmp_path: Path,
    count: int = 6,
    *,
    capacity_bytes: int | None = None,
) -> tuple[MetadataCatalog, list[ShardNodeServer]]:
    catalog = MetadataCatalog(tmp_path / "catalog.db")
    servers = [
        ShardNodeServer(
            ShardNodeConfig(
                node_id=f"node-{idx}",
                data_dir=tmp_path / f"node-{idx}",
                host="127.0.0.1",
                port=0,
                zone=f"zone-{idx % 3}",
                capacity_bytes=capacity_bytes,
            )
        )
        for idx in range(count)
    ]
    try:
        await asyncio.gather(*(server.start() for server in servers))
        for server in servers:
            catalog.register_node(server.to_node_record())
    except Exception:
        await asyncio.gather(*(server.stop() for server in servers), return_exceptions=True)
        catalog.close()
        raise
    return catalog, servers


async def _stop_cluster(catalog: MetadataCatalog, servers: list[ShardNodeServer]) -> None:
    await asyncio.gather(*(server.stop() for server in servers if server.is_running))
    catalog.close()


@pytest.mark.asyncio
async def test_shard_node_http_lifecycle_validation_and_bitrot(tmp_path: Path) -> None:
    chunk_id = _sha256(b"chunk-alpha")
    shard_data = b"erasure-shard-payload-" * 32
    shard_hash = _sha256(shard_data)

    server = ShardNodeServer(
        ShardNodeConfig(
            node_id="node-0",
            data_dir=tmp_path / "node-0",
            capacity_bytes=len(shard_data) + 64,
        )
    )
    async with server:
        assert server.is_running
        assert server.port > 0
        assert server.endpoint.startswith("http://127.0.0.1:")

        async with httpx.AsyncClient(base_url=server.endpoint) as client:
            health_res = await client.get("/health")
            assert health_res.status_code == 200
            health = NodeHealth.model_validate(health_res.json())
            assert health.node_id == "node-0"
            assert health.status == NodeStatus.ONLINE
            assert health.shard_count == 0
            assert health.used_bytes == 0

            # Reject bad checksum on PUT
            bad_put = await client.put(
                f"/shards/{chunk_id}/0",
                content=shard_data,
                headers={"X-Shard-Sha256": "0" * 64},
            )
            assert bad_put.status_code == 422

            # Reject invalid chunk_id / path traversal
            bad_cid = await client.put("/shards/not-hex-digest/0", content=shard_data)
            assert bad_cid.status_code in (400, 422)

            # Valid PUT
            put_res = await client.put(
                f"/shards/{chunk_id}/0",
                content=shard_data,
                headers={"X-Shard-Sha256": shard_hash},
            )
            assert put_res.status_code == 200
            meta = ShardMetadata.model_validate(put_res.json())
            assert meta.chunk_id == chunk_id
            assert meta.shard_index == 0
            assert meta.shard_hash == shard_hash
            assert meta.size_bytes == len(shard_data)

            # Enforce capacity limit
            over_cap = await client.put(f"/shards/{chunk_id}/1", content=b"x" * 128)
            assert over_cap.status_code == 507

            # HEAD and GET
            head_res = await client.head(f"/shards/{chunk_id}/0")
            assert head_res.status_code == 200
            assert head_res.headers["x-shard-sha256"] == shard_hash
            assert int(head_res.headers["content-length"]) == len(shard_data)

            get_res = await client.get(f"/shards/{chunk_id}/0")
            assert get_res.status_code == 200
            assert get_res.content == shard_data
            assert get_res.headers["x-shard-sha256"] == shard_hash

            list_res = await client.get("/shards")
            assert list_res.status_code == 200
            listed = [ShardMetadata.model_validate(item) for item in list_res.json()]
            assert len(listed) == 1

            # Corrupt shard file directly on disk -> node detects bit-rot on GET
            shard_file = server.store.shard_path(chunk_id, 0)
            raw = bytearray(shard_file.read_bytes())
            raw[len(raw) // 2] ^= 0xFF
            shard_file.write_bytes(bytes(raw))

            corrupt_res = await client.get(f"/shards/{chunk_id}/0")
            assert corrupt_res.status_code == 500

            # DELETE shard cleans up and restores capacity
            del_res = await client.delete(f"/shards/{chunk_id}/0")
            assert del_res.status_code == 200
            assert (await client.get(f"/shards/{chunk_id}/0")).status_code == 404

            after_health = NodeHealth.model_validate((await client.get("/health")).json())
            assert after_health.shard_count == 0
            assert after_health.used_bytes == 0


@pytest.mark.asyncio
async def test_cluster_striped_put_get_edge_payloads(tmp_path: Path) -> None:
    assert issubclass(ClusterError, ParityFSError)
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="cluster-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            # Empty 0-byte object
            empty_manifest = await coord.put_object("empty.bin", b"")
            assert empty_manifest.size_bytes == 0
            assert await coord.get_object("empty.bin") == b""

            # Small object smaller than min_size and not divisible by k
            tiny = b"tiny-13-bytes"
            tiny_manifest = await coord.put_object("tiny.bin", tiny, aad_context="bucket=test")
            assert tiny_manifest.size_bytes == len(tiny)
            assert await coord.get_object("tiny.bin", expected_aad_context="bucket=test") == tiny

            with pytest.raises(AuthenticationError):
                await coord.get_object("tiny.bin", expected_aad_context="bucket=wrong")

            # Multi-chunk payload striped across all 6 distinct nodes
            payload = os.urandom(32 * 1024 + 777)
            manifest = await coord.put_object(
                "datasets/blob.bin",
                payload,
                content_type="application/octet-stream",
                metadata={"source": "integration"},
            )
            assert manifest.size_bytes == len(payload)
            assert len(manifest.chunks) > 4

            inspected = catalog.inspect_manifest("datasets/blob.bin")
            for desc in inspected.chunks.values():
                assert len(desc.shards) == 6
                assert len({s.node_id for s in desc.shards}) == 6

            recovered = await coord.get_object("datasets/blob.bin")
            assert recovered == payload

            health = await coord.health_check()
            assert len(health) == 6
            assert all(h is not None and h.status == NodeStatus.ONLINE for h in health.values())
            assert sum(h.shard_count for h in health.values() if h is not None) > 0
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_cluster_degraded_mode_recovery_up_to_m_dead_nodes(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="degraded-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)

    rng = random.Random(2026)
    payload = rng.randbytes(24 * 1024 + 321)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("resilient/payload.bin", payload)
            inspected = catalog.inspect_manifest("resilient/payload.bin")
            first_chunk = next(iter(inspected.chunks.values()))
            node_by_id = {s.node_id: s for s in servers}

            data_nodes = [s.node_id for s in first_chunk.shards if not s.is_parity]
            parity_nodes = [s.node_id for s in first_chunk.shards if s.is_parity]

            # Case 1: 2 data nodes dead (== m)
            await node_by_id[data_nodes[0]].stop()
            await node_by_id[data_nodes[1]].stop()
            assert await coord.get_object("resilient/payload.bin") == payload

            # Case 2: Restart one data node, kill one parity node -> 1 data + 1 parity dead (== m)
            await node_by_id[data_nodes[1]].start()
            await node_by_id[parity_nodes[0]].stop()
            assert await coord.get_object("resilient/payload.bin") == payload

            # Case 3: Restart data node, kill second parity node -> 2 parity nodes dead (== m)
            await node_by_id[data_nodes[0]].start()
            await node_by_id[parity_nodes[1]].stop()
            assert await coord.get_object("resilient/payload.bin") == payload

            # Case 4: Kill 1 data node as well -> 3 dead nodes (> m) -> must fail
            await node_by_id[data_nodes[2]].stop()
            with pytest.raises(InsufficientShardsError):
                await coord.get_object("resilient/payload.bin")

            # Restart dead nodes and confirm recovery via health_check
            await node_by_id[parity_nodes[0]].start()
            await node_by_id[parity_nodes[1]].start()
            await node_by_id[data_nodes[2]].start()
            health = await coord.health_check()
            assert all(h is not None and h.status == NodeStatus.ONLINE for h in health.values())
            assert await coord.get_object("resilient/payload.bin") == payload
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_cluster_recovers_from_corrupt_shards_and_rogue_bytes(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="bitrot-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)

    payload = os.urandom(16 * 1024 + 55)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("bitrot/file.bin", payload)
            inspected = catalog.inspect_manifest("bitrot/file.bin")
            node_by_id = {s.node_id: s for s in servers}

            # Corrupt 2 shards on every chunk (1 detected by node, 1 silent sidecar+data overwrite)
            for desc in inspected.chunks.values():
                data_shards = [s for s in desc.shards if not s.is_parity]
                target_a = node_by_id[data_shards[0].node_id]
                path_a = target_a.store.shard_path(desc.chunk_id, data_shards[0].shard_index)
                buf_a = bytearray(path_a.read_bytes())
                buf_a[0] ^= 0xAA
                path_a.write_bytes(bytes(buf_a))

                # Silent corruption: rewrite via store.put_shard with different bytes (updates node's own meta)
                # so node returns HTTP 200 with wrong bytes, testing coordinator's SHA-256 verification!
                target_b = node_by_id[data_shards[1].node_id]
                path_b = target_b.store.shard_path(desc.chunk_id, data_shards[1].shard_index)
                bad_bytes = b"\x00" * len(path_b.read_bytes())
                target_b.store.put_shard(desc.chunk_id, data_shards[1].shard_index, bad_bytes)

            recovered = await coord.get_object("bitrot/file.bin")
            assert recovered == payload
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_cluster_dedup_versioning_concurrency_and_key_rotation(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=7)
    keyring = KeyRing.generate(key_id="cluster-rot")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)

    rng = random.Random(42)
    base_payload = rng.randbytes(48 * 1024)
    shifted_payload = rng.randbytes(200) + base_payload

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            m1 = await coord.put_object("datasets/base.bin", base_payload)
            assert m1.version_id == 1

            # Overwrite / CAS enforcement
            with pytest.raises(ObjectAlreadyExistsError):
                await coord.put_object("datasets/base.bin", shifted_payload, overwrite=False)
            with pytest.raises(VersionConflictError):
                await coord.put_object(
                    "datasets/base.bin",
                    shifted_payload,
                    overwrite=True,
                    expected_version=99,
                )

            # FastCDC deduplication after 200-byte prepend
            m2 = await coord.put_object("datasets/shifted.bin", shifted_payload)
            assert m2.version_id == 1
            stats = catalog.get_stats()
            assert stats.dedup_ratio > 1.3

            # Concurrent striped PUTs sharing overlapping data
            shared_tail = rng.randbytes(16 * 1024)
            concurrent_inputs = [
                (f"concurrent/obj-{i}.bin", rng.randbytes(2048) + shared_tail)
                for i in range(6)
            ]
            put_results = await asyncio.gather(
                *(coord.put_object(key, data) for key, data in concurrent_inputs)
            )
            assert len(put_results) == 6

            get_results = await asyncio.gather(
                *(coord.get_object(key) for key, _ in concurrent_inputs)
            )
            assert get_results == [data for _, data in concurrent_inputs]

            # Failover during PUT when 1 of 7 nodes is dead (still 6 online >= k + m)
            await servers[0].stop()
            m_failover = await coord.put_object("failover/ok.bin", rng.randbytes(8192))
            assert m_failover.size_bytes == 8192
            assert await coord.get_object("failover/ok.bin") is not None

            # If another node dies (only 5 left < k + m = 6), PUT must fail cleanly
            await servers[1].stop()
            with pytest.raises((InsufficientNodesError, NodeUnavailableError)):
                await coord.put_object("failover/too-few.bin", rng.randbytes(4096))
            with pytest.raises(ObjectNotFoundError):
                catalog.get_manifest("failover/too-few.bin")

            # Bring servers back and verify key rotation + versioning + delete
            await servers[0].start()
            await servers[1].start()
            await coord.health_check()

            keyring.rotate_key()
            rotated_payload = rng.randbytes(16 * 1024)
            await coord.put_object("datasets/after-rotation.bin", rotated_payload)
            rotated_info = catalog.inspect_manifest("datasets/after-rotation.bin")
            assert all(
                desc.encryption is not None and desc.encryption.key_version == 2
                for desc in rotated_info.chunks.values()
            )

            m_v2 = await coord.put_object(
                "datasets/base.bin",
                shifted_payload,
                overwrite=True,
                expected_version=1,
            )
            assert m_v2.version_id == 2
            assert await coord.get_object("datasets/base.bin") == shifted_payload
            assert (
                await coord.get_object("datasets/base.bin", version_id=1, include_tombstoned=True)
                == base_payload
            )

            # Revoke v1 key -> old v1-encrypted object unreadable, v2-encrypted object still readable
            keyring.revoke_key("cluster-rot", 1)
            with pytest.raises(InvalidKeyError):
                await coord.get_object("datasets/base.bin", version_id=1, include_tombstoned=True)
            assert await coord.get_object("datasets/after-rotation.bin") == rotated_payload

            # Delete soft-tombstones object
            await coord.delete_object("datasets/base.bin")
            with pytest.raises(ObjectNotFoundError):
                await coord.get_object("datasets/base.bin")
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_shard_store_reloads_existing_usage_and_app_offline_status(tmp_path: Path) -> None:
    store = ShardStore(node_id="node-a", data_dir=tmp_path / "node-a")
    cid = _sha256(b"persisted-chunk")
    meta = store.put_shard(cid, 2, b"abcde")
    assert meta.size_bytes == 5

    reloaded = ShardStore(node_id="node-a", data_dir=tmp_path / "node-a")
    health = reloaded.health()
    assert health.shard_count == 1
    assert health.used_bytes == 5
    assert reloaded.list_shards()[0].chunk_id == cid

    current_status = NodeStatus.ONLINE
    app = create_node_app(reloaded, status_provider=lambda: current_status)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        assert (await client.get("/health")).status_code == 200
        assert (await client.get(f"/shards/{cid}/2")).content == b"abcde"

        current_status = NodeStatus.OFFLINE
        assert (await client.get("/health")).status_code == 503
        assert (await client.get(f"/shards/{cid}/2")).status_code == 503


@pytest.mark.asyncio
async def test_cluster_exhaustive_two_node_outage_and_zone_fault_tolerance(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="exhaustive-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(77).randbytes(20 * 1024 + 99)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("exhaustive/blob.bin", payload)

            # Verify every single C(6, 2) = 15 pair of offline nodes still recovers intact
            for dead_pair in itertools.combinations(range(6), 2):
                for idx in dead_pair:
                    servers[idx].set_status(NodeStatus.OFFLINE)
                try:
                    assert await coord.get_object("exhaustive/blob.bin") == payload
                finally:
                    for idx in dead_pair:
                        servers[idx].set_status(NodeStatus.ONLINE)

            # Verify zone-aware placement for (k=2, m=1) spans all 3 zones across 6 nodes
            zoned_payload = random.Random(78).randbytes(4096)
            zoned_manifest = await coord.put_object(
                "zoned/blob.bin",
                zoned_payload,
                erasure=ErasureConfig(data_shards=2, parity_shards=1),
            )
            assert zoned_manifest.size_bytes == 4096
            inspected = catalog.inspect_manifest("zoned/blob.bin")
            node_zones = {s.node_id: s.config.zone for s in servers}
            for desc in inspected.chunks.values():
                placed_zones = {node_zones[p.node_id] for p in desc.shards}
                assert len(placed_zones) == 3

            # Entire zone-0 outage (2 nodes in zone-0) still leaves 2 zones online (>= k=2)
            for server in servers:
                if server.config.zone == "zone-0":
                    server.set_status(NodeStatus.OFFLINE)
            assert await coord.get_object("zoned/blob.bin") == zoned_payload
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_cluster_degraded_write_mode_and_coordinator_lifecycle_guards(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="degraded-write-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(99).randbytes(6 * 1024)

    try:
        with pytest.raises(ClusterError):
            ClusterCoordinator(catalog, keyring, request_timeout=0)
        with pytest.raises(ClusterError):
            ClusterCoordinator(catalog, keyring, max_concurrency=0)

        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
            allow_degraded_writes=True,
        ) as coord:
            # Mark 1 node offline -> degraded write succeeds with 5 healthy + 1 MISSING shard
            servers[0].set_status(NodeStatus.OFFLINE)
            await coord.put_object("degraded-write/item.bin", payload)
            inspected = catalog.inspect_manifest("degraded-write/item.bin")
            for desc in inspected.chunks.values():
                statuses = {p.node_id: p.status for p in desc.shards}
                assert statuses["node-0"] == ShardStatus.MISSING
                assert sum(1 for s in statuses.values() if s == ShardStatus.HEALTHY) == 5

            assert await coord.get_object("degraded-write/item.bin") == payload

            # With 3 nodes offline (< k=4 healthy shards), even degraded writes must fail
            servers[1].set_status(NodeStatus.OFFLINE)
            servers[2].set_status(NodeStatus.OFFLINE)
            fresh_payload = random.Random(100).randbytes(6 * 1024)
            with pytest.raises(NodeUnavailableError):
                await coord.put_object("degraded-write/too-few.bin", fresh_payload)

        with pytest.raises(ClusterError):
            await coord.get_object("degraded-write/item.bin")
    finally:
        await _stop_cluster(catalog, servers)
