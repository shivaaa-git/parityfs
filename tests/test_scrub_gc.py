from __future__ import annotations

import asyncio
import hashlib
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from parityfs.cluster.coordinator import ClusterCoordinator, ReadRepairReport
from parityfs.cluster.node import ShardNodeConfig, ShardNodeServer
from parityfs.crypto.envelope import KeyRing
from parityfs.exceptions import (
    AuthenticationError,
    GCError,
    InsufficientShardsError,
    ScrubberError,
    ShardConflictError,
)
from parityfs.gc.reclaimer import GCReport, MarkSweepReclaimer
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import (
    ChunkingConfig,
    ErasureConfig,
    GCCandidateState,
    GCRunPhase,
    NodeStatus,
    ObjectStatus,
    ShardStatus,
)
from parityfs.scrubber import BitRotScrubber, ScrubStatus


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def _start_cluster(
    tmp_path: Path,
    count: int = 6,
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
async def test_inline_read_repair_heals_corrupt_and_missing_shards(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="read-repair-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(101).randbytes(16 * 1024 + 123)
    node_by_id = {s.node_id: s for s in servers}

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
            auto_read_repair=True,
        ) as coord:
            await coord.put_object("repair/item.bin", payload)
            inspected = catalog.inspect_manifest("repair/item.bin")

            corrupted_nodes: set[str] = set()
            healthy_nodes_to_stop: list[str] = []

            # Corrupt 2 data shards per chunk: one raw disk bit-flip (node HTTP 500),
            # one silent overwrite (node HTTP 200 with bad bytes), or deleted shard (HTTP 404).
            for idx, desc in enumerate(inspected.chunks.values()):
                data_shards = [p for p in desc.shards if not p.is_parity]
                parity_shards = [p for p in desc.shards if p.is_parity]

                # Shard A: raw bit flip on disk
                srv_a = node_by_id[data_shards[0].node_id]
                path_a = srv_a.store.shard_path(desc.chunk_id, data_shards[0].shard_index)
                raw_a = bytearray(path_a.read_bytes())
                raw_a[len(raw_a) // 2] ^= 0xFF
                path_a.write_bytes(bytes(raw_a))
                corrupted_nodes.add(srv_a.node_id)

                # Shard B: alternate between silent stale overwrite and deleted file
                srv_b = node_by_id[data_shards[1].node_id]
                if idx % 2 == 0:
                    bad = b"\x55" * data_shards[1].size_bytes
                    srv_b.store.put_shard(desc.chunk_id, data_shards[1].shard_index, bad)
                else:
                    srv_b.store.delete_shard(desc.chunk_id, data_shards[1].shard_index)
                corrupted_nodes.add(srv_b.node_id)

                if not healthy_nodes_to_stop:
                    healthy_nodes_to_stop = [p.node_id for p in parity_shards]

            recovered, report = await coord.get_object_with_report("repair/item.bin")
            assert recovered == payload
            assert isinstance(report, ReadRepairReport)
            assert report.chunks_repaired == len(inspected.chunks)
            assert report.shards_repaired == 2 * len(inspected.chunks)
            assert report.repair_failures == 0
            assert coord.last_read_repair == report

            # Verify catalog and disk shards are now healthy again
            post_inspect = catalog.inspect_manifest("repair/item.bin")
            for desc in post_inspect.chunks.values():
                for placement in desc.shards:
                    assert placement.status == ShardStatus.HEALTHY
                    srv = node_by_id[placement.node_id]
                    raw_disk, meta = srv.store.get_shard(desc.chunk_id, placement.shard_index)
                    assert meta.shard_hash == placement.shard_hash
                    assert _sha256(raw_disk) == placement.shard_hash

            # Stop the 2 parity nodes that were needed earlier; object must still decode
            # because the 2 repaired data shards are intact again.
            for nid in healthy_nodes_to_stop:
                await node_by_id[nid].stop()
            assert await coord.get_object("repair/item.bin") == payload
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_inline_read_repair_disabled_and_heals_degraded_write(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="degraded-rr-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(102).randbytes(8 * 1024)
    node_by_id = {s.node_id: s for s in servers}

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
            allow_degraded_writes=True,
            auto_read_repair=False,
        ) as coord:
            servers[0].set_status(NodeStatus.OFFLINE)
            await coord.put_object("degraded/file.bin", payload)

            # Corrupt another shard while auto_read_repair is disabled
            inspected = catalog.inspect_manifest("degraded/file.bin")
            first_desc = next(iter(inspected.chunks.values()))
            online_target = next(p for p in first_desc.shards if p.node_id != "node-0")
            srv_target = node_by_id[online_target.node_id]
            srv_target.store.delete_shard(first_desc.chunk_id, online_target.shard_index)

            assert await coord.get_object("degraded/file.bin") == payload
            assert coord.last_read_repair is not None
            assert coord.last_read_repair.shards_repaired == 0

            # Bring node-0 back online and explicitly enable read_repair on this read
            servers[0].set_status(NodeStatus.ONLINE)
            recovered, report = await coord.get_object_with_report(
                "degraded/file.bin", read_repair=True
            )
            assert recovered == payload
            assert report.shards_repaired >= 2

            rechecked = catalog.inspect_manifest("degraded/file.bin")
            for desc in rechecked.chunks.values():
                assert all(p.status == ShardStatus.HEALTHY for p in desc.shards)
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_inline_read_repair_never_writes_on_over_threshold_corruption(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="unrecoverable-rr-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(103).randbytes(4 * 1024)
    node_by_id = {s.node_id: s for s in servers}

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
            auto_read_repair=True,
        ) as coord:
            await coord.put_object("doomed/file.bin", payload)
            desc = next(iter(catalog.inspect_manifest("doomed/file.bin").chunks.values()))

            # Silently corrupt 3 (> m=2) shards so RS cannot decode valid ciphertext
            for placement in desc.shards[:3]:
                srv = node_by_id[placement.node_id]
                srv.store.put_shard(
                    desc.chunk_id,
                    placement.shard_index,
                    b"\x00" * placement.size_bytes,
                )

            with pytest.raises((InsufficientShardsError, AuthenticationError)):
                await coord.get_object("doomed/file.bin")
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_scrubber_detects_and_repairs_silent_parity_and_data_bitrot(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="scrub-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(201).randbytes(14 * 1024)
    node_by_id = {s.node_id: s for s in servers}

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("cold/archive.bin", payload)

        inspected = catalog.inspect_manifest("cold/archive.bin")
        # Corrupt cold parity shards (which normal reads don't fetch) and one data shard
        for desc in inspected.chunks.values():
            parity_0 = next(p for p in desc.shards if p.is_parity)
            srv_p = node_by_id[parity_0.node_id]
            path_p = srv_p.store.shard_path(desc.chunk_id, parity_0.shard_index)
            buf = bytearray(path_p.read_bytes())
            buf[-1] ^= 0x7F
            path_p.write_bytes(bytes(buf))

            data_0 = next(p for p in desc.shards if not p.is_parity)
            srv_d = node_by_id[data_0.node_id]
            # Silent sidecar+data corruption returning HTTP 200 with wrong bytes
            srv_d.store.put_shard(
                desc.chunk_id,
                data_0.shard_index,
                b"\xab" * data_0.size_bytes,
            )

        async with BitRotScrubber(catalog, keyring=keyring, relocate_on_failure=False) as scrubber:
            report = await scrubber.run_once()
            assert report.chunks_scanned == len(inspected.chunks)
            assert report.chunks_repaired == len(inspected.chunks)
            assert report.corrupt_shards_found == 2 * len(inspected.chunks)
            assert report.shards_repaired == 2 * len(inspected.chunks)
            assert report.repair_failures == 0
            assert report.chunks_unrecoverable == 0

            # Second scrub pass must report all chunks clean and healthy
            second = await scrubber.run_once()
            assert second.chunks_healthy == len(inspected.chunks)
            assert second.corrupt_shards_found == 0
            assert second.shards_repaired == 0

            # Incremental stale_after scrub skips freshly scrubbed chunks
            fresh = await scrubber.run_once(stale_after=timedelta(hours=1))
            assert fresh.chunks_scanned == 0

        # Confirm object still reads back cleanly even with revoked key? No, key is active here:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
            auto_read_repair=False,
        ) as coord:
            assert await coord.get_object("cold/archive.bin") == payload
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_scrubber_relocates_from_dead_node_and_recovers_from_repairing_crash(
    tmp_path: Path,
) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=7)
    keyring = KeyRing.generate(key_id="relocate-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fixed", min_size=8192, avg_size=8192, max_size=8192)
    payload = random.Random(202).randbytes(6 * 1024)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("relocate/blob.bin", payload)

        desc = next(iter(catalog.inspect_manifest("relocate/blob.bin").chunks.values()))
        dead_shard = desc.shards[0]
        dead_server = next(s for s in servers if s.node_id == dead_shard.node_id)
        spare_node = next(
            s.node_id for s in servers if s.node_id not in {p.node_id for p in desc.shards}
        )

        # Simulate a crashed repair that left shard 1 stuck in REPAIRING state
        stuck_shard = desc.shards[1]
        catalog.update_shard_status(desc.chunk_id, stuck_shard.shard_index, ShardStatus.REPAIRING)
        catalog.mark_chunk_scrubbed(desc.chunk_id, scrubbed_at=datetime.now(timezone.utc))

        # Permanently stop dead_server and mark it offline in catalog
        await dead_server.stop()
        catalog.update_node_status(dead_server.node_id, NodeStatus.OFFLINE)

        async with BitRotScrubber(catalog, keyring=keyring, relocate_on_failure=True) as scrubber:
            # Even with stale_after=1h, include_unhealthy=True must pick up REPAIRING chunk
            report = await scrubber.run_once(stale_after=timedelta(hours=1), include_unhealthy=True)
            assert report.chunks_scanned == 1
            assert report.shards_relocated == 1
            assert report.repair_failures == 0

        updated_desc = catalog.get_chunk(desc.chunk_id)
        assert updated_desc is not None
        relocated_placement = next(
            p for p in updated_desc.shards if p.shard_index == dead_shard.shard_index
        )
        assert relocated_placement.node_id == spare_node
        assert relocated_placement.status == ShardStatus.HEALTHY
        assert updated_desc.shards[stuck_shard.shard_index].status == ShardStatus.HEALTHY

        # Bring the old dead server back online: its stale shard is now an orphan
        await dead_server.start()
        catalog.update_node_status(dead_server.node_id, NodeStatus.ONLINE)
        assert len(dead_server.store.list_shards()) >= 1

        async with MarkSweepReclaimer(catalog) as reclaimer:
            orphan_res = await reclaimer.sweep_orphan_shards(min_age_seconds=0.0)
            assert orphan_res.orphans_deleted >= 1

        # Verify relocated object reads back cleanly
        async with ClusterCoordinator(catalog, keyring, erasure=erasure, chunking=chunking) as coord:
            assert await coord.get_object("relocate/blob.bin") == payload
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_scrubber_handles_unrecoverable_and_revoked_key_chunks(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="scrub-revoked-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fixed", min_size=4096, avg_size=4096, max_size=4096)
    node_by_id = {s.node_id: s for s in servers}

    p_ok = random.Random(203).randbytes(2048)
    p_bad = random.Random(204).randbytes(2048)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("ok/revoked-key.bin", p_ok)
            await coord.put_object("bad/three-corrupt.bin", p_bad)

        # Revoke v1 key after rotating; healthy SHA-256 shards must still pass scrub
        keyring.rotate_key()
        keyring.revoke_key("scrub-revoked-key", 1)

        bad_desc = next(iter(catalog.inspect_manifest("bad/three-corrupt.bin").chunks.values()))
        for placement in bad_desc.shards[:3]:
            node_by_id[placement.node_id].store.delete_shard(
                bad_desc.chunk_id, placement.shard_index
            )

        async with BitRotScrubber(catalog, keyring=keyring) as scrubber:
            report = await scrubber.run_once()
            assert report.chunks_scanned == 2
            assert report.chunks_healthy == 1
            assert report.chunks_unrecoverable == 1

            ok_res = await scrubber.scrub_object("ok/revoked-key.bin")
            assert ok_res.chunks_healthy == 1
            bad_res = await scrubber.scrub_object("bad/three-corrupt.bin")
            assert bad_res.chunks_unrecoverable == 1
            assert bad_res.results[0].status == ScrubStatus.UNRECOVERABLE
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_gc_tombstone_grace_epochs_and_dedup_refcount_protection(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="gc-grace-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)

    rng = random.Random(301)
    shared = rng.randbytes(12 * 1024)
    obj_a = rng.randbytes(1500) + shared
    obj_b = rng.randbytes(1500) + shared

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("a.bin", obj_a)
            await coord.put_object("b.bin", obj_b)

            chunks_a = set(catalog.inspect_manifest("a.bin").chunks.keys())
            chunks_b = set(catalog.inspect_manifest("b.bin").chunks.keys())
            shared_chunks = chunks_a & chunks_b
            only_a = chunks_a - chunks_b
            assert shared_chunks
            assert only_a

            # Delete a.bin at epoch E
            tomb_a = await coord.delete_object("a.bin")
            assert tomb_a.status == ObjectStatus.TOMBSTONED
            assert tomb_a.deleted_epoch is not None

        async with MarkSweepReclaimer(catalog, grace_epochs=2) as reclaimer:
            # Epoch delta = 0 (< 2): protected by grace window
            r0 = await reclaimer.collect()
            assert r0.tombstones_purged == 0
            assert r0.chunks_swept == 0
            for cid in only_a:
                assert catalog.get_chunk(cid) is not None

            # Advance 1 epoch: delta = 1 (< 2): still protected
            catalog.advance_epoch()
            r1 = await reclaimer.collect()
            assert r1.tombstones_purged == 0
            assert r1.chunks_swept == 0

            # Advance 1 more epoch: delta = 2 (>= 2): tombstone purged, only_a reclaimed,
            # while shared_chunks remain live because b.bin still references them!
            catalog.advance_epoch()
            r2 = await reclaimer.collect()
            assert isinstance(r2, GCReport)
            assert r2.tombstones_purged == 1
            assert r2.chunks_swept == len(only_a)
            assert r2.shards_deleted == len(only_a) * 6

            for cid in only_a:
                assert catalog.get_chunk(cid) is None
            for cid in shared_chunks:
                assert catalog.get_chunk(cid) is not None
                assert catalog.get_chunk_ref_count(cid) >= 1

        # Verify b.bin is intact and readable
        async with ClusterCoordinator(catalog, keyring, erasure=erasure, chunking=chunking) as coord:
            assert await coord.get_object("b.bin") == obj_b
            await coord.delete_object("b.bin")

        # Delete b.bin and advance past grace window -> all chunks & node shards reclaimed
        catalog.advance_epoch()
        catalog.advance_epoch()
        async with MarkSweepReclaimer(catalog, grace_epochs=2) as reclaimer:
            r3 = await reclaimer.collect()
            assert r3.tombstones_purged == 1
            assert r3.chunks_swept == len(chunks_b)

        stats = catalog.get_stats()
        assert stats.unique_chunks == 0
        assert stats.total_shard_placements == 0
        assert all(len(s.store.list_shards()) == 0 for s in servers)
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_gc_crash_recovery_after_mark_and_mid_sweep(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="gc-crash-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(302).randbytes(10 * 1024)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("ephemeral.bin", payload)
            chunk_ids = list(catalog.inspect_manifest("ephemeral.bin").chunks.keys())
            assert len(chunk_ids) >= 2
            await coord.delete_object("ephemeral.bin")

        # Phase 1 only: mark (simulating process crash right before sweep starts)
        async with MarkSweepReclaimer(catalog, grace_epochs=0) as reclaimer_1:
            mark_res = await reclaimer_1.mark()
            assert mark_res.phase == GCRunPhase.SWEEPING
            assert mark_res.tombstones_purged == 1
            assert mark_res.chunks_marked == len(chunk_ids)

            # Physical shards must still exist before sweep
            total_physical = sum(len(s.store.list_shards()) for s in servers)
            assert total_physical == len(chunk_ids) * 6

        # Simulate partial deletion crash mid-sweep on the first chunk (3 of 6 shards deleted)
        first_desc = catalog.get_chunk(chunk_ids[0], include_sweeping=True)
        assert first_desc is not None
        node_by_id = {s.node_id: s for s in servers}
        for placement in first_desc.shards[:3]:
            node_by_id[placement.node_id].store.delete_shard(
                first_desc.chunk_id, placement.shard_index
            )

        # Fresh reclaimer recovers pending run idempotently (tolerating 404 on deleted shards)
        async with MarkSweepReclaimer(catalog, grace_epochs=0) as reclaimer_2:
            runs = catalog.list_gc_runs(phase=GCRunPhase.SWEEPING)
            assert len(runs) == 1
            sweep_res = await reclaimer_2.sweep()
            assert sweep_res.runs_completed == 1
            assert sweep_res.chunks_swept == len(chunk_ids)
            assert sweep_res.errors == ()

        assert catalog.list_gc_runs(phase=GCRunPhase.SWEEPING) == []
        assert catalog.get_stats().unique_chunks == 0
        assert all(len(s.store.list_shards()) == 0 for s in servers)
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_gc_recovers_shards_deleted_checkpoint_and_reconciles_refcount_drift(
    tmp_path: Path,
) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="gc-drift-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fixed", min_size=4096, avg_size=4096, max_size=4096)
    live_data = random.Random(304).randbytes(2048)
    dead_data = random.Random(305).randbytes(2048)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("live.bin", live_data)
            await coord.put_object("dead.bin", dead_data)
            live_cid = next(iter(catalog.inspect_manifest("live.bin").chunks.keys()))
            dead_cid = next(iter(catalog.inspect_manifest("dead.bin").chunks.keys()))
            await coord.delete_object("dead.bin")

        # Inject artificial ref_count drift before GC mark
        with catalog._write_tx() as conn:
            conn.execute("UPDATE chunks SET ref_count = 0 WHERE chunk_id = ?", (live_cid,))
            conn.execute("UPDATE chunks SET ref_count = 7 WHERE chunk_id = ?", (dead_cid,))
            conn.execute(
                "DELETE FROM manifests WHERE object_key = 'dead.bin'"
            )

        async with MarkSweepReclaimer(catalog, grace_epochs=0) as reclaimer:
            mark_res = await reclaimer.mark()
            assert mark_res.marked_chunk_ids == (dead_cid,)
            assert catalog.get_chunk_ref_count(live_cid) == 1

            # Simulate deleting shards and persisting SHARDS_DELETED checkpoint before crash
            dead_desc = catalog.get_chunk(dead_cid, include_sweeping=True)
            assert dead_desc is not None
            node_by_id = {s.node_id: s for s in servers}
            for placement in dead_desc.shards:
                node_by_id[placement.node_id].store.delete_shard(
                    dead_cid, placement.shard_index
                )
            catalog.record_gc_candidate_progress(
                mark_res.run_id,
                dead_cid,
                pending_shards=(),
                shards_deleted_delta=6,
                bytes_reclaimed_delta=sum(p.size_bytes for p in dead_desc.shards),
            )
            cands = catalog.list_gc_candidates(
                mark_res.run_id, states=(GCCandidateState.SHARDS_DELETED,)
            )
            assert len(cands) == 1

            # Resuming sweep finalizes the SHARDS_DELETED candidate and completes the run
            sweep_res = await reclaimer.sweep()
            assert sweep_res.runs_completed == 1
            assert sweep_res.chunks_swept == 1

        assert catalog.get_chunk(dead_cid, include_sweeping=True) is None
        assert catalog.get_chunk(live_cid) is not None
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_scrubber_background_loop_and_catalog_v1_migration(tmp_path: Path) -> None:
    # Verify opening a v1 schema SQLite file upgrades cleanly to v2
    legacy_db = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-01-01T00:00:00+00:00');
        CREATE TABLE catalog_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO catalog_meta VALUES ('current_epoch', '1');
        CREATE TABLE nodes (
            node_id TEXT PRIMARY KEY, endpoint TEXT NOT NULL, status TEXT NOT NULL,
            zone TEXT NOT NULL, capacity_bytes INTEGER, used_bytes INTEGER NOT NULL DEFAULT 0,
            last_heartbeat_at TEXT NOT NULL
        );
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY, raw_size INTEGER NOT NULL, stored_size INTEGER NOT NULL,
            data_shards INTEGER NOT NULL, parity_shards INTEGER NOT NULL, matrix_type TEXT NOT NULL,
            encryption_json TEXT, ref_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, last_scrubbed_at TEXT
        );
        CREATE TABLE shard_placements (
            chunk_id TEXT NOT NULL, shard_index INTEGER NOT NULL, is_parity INTEGER NOT NULL,
            node_id TEXT NOT NULL, shard_hash TEXT NOT NULL, size_bytes INTEGER NOT NULL,
            status TEXT NOT NULL, verified_at TEXT, PRIMARY KEY (chunk_id, shard_index)
        );
        CREATE TABLE manifests (
            object_key TEXT NOT NULL, version_id INTEGER NOT NULL, manifest_version INTEGER NOT NULL,
            epoch INTEGER NOT NULL, status TEXT NOT NULL, is_latest INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL, content_sha256 TEXT NOT NULL, content_type TEXT NOT NULL,
            erasure_json TEXT NOT NULL, chunking_json TEXT NOT NULL, metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL, deleted_at TEXT, deleted_epoch INTEGER,
            PRIMARY KEY (object_key, version_id)
        );
        CREATE TABLE manifest_chunks (
            object_key TEXT NOT NULL, version_id INTEGER NOT NULL, seq_index INTEGER NOT NULL,
            chunk_id TEXT NOT NULL, offset_bytes INTEGER NOT NULL, length_bytes INTEGER NOT NULL,
            raw_digest TEXT, PRIMARY KEY (object_key, version_id, seq_index)
        );
        """
    )
    conn.close()

    with MetadataCatalog(legacy_db) as migrated:
        assert migrated.schema_version == 2
        assert migrated.list_gc_runs() == []

    # Verify background scrubber loop heals injected bit-rot and validates lifecycle guards
    catalog, servers = await _start_cluster(tmp_path / "bg", count=6)
    keyring = KeyRing.generate(key_id="bg-scrub-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fixed", min_size=4096, avg_size=4096, max_size=4096)
    payload = random.Random(205).randbytes(2048)

    try:
        with pytest.raises(ScrubberError):
            BitRotScrubber(catalog, request_timeout=0)
        with pytest.raises(GCError):
            MarkSweepReclaimer(catalog, grace_epochs=-1)

        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("bg/item.bin", payload)

        desc = next(iter(catalog.inspect_manifest("bg/item.bin").chunks.values()))
        target = desc.shards[-1]
        target_srv = next(s for s in servers if s.node_id == target.node_id)
        target_srv.store.delete_shard(desc.chunk_id, target.shard_index)

        async with BitRotScrubber(catalog, keyring=keyring) as scrubber:
            scrubber.start_background(interval_seconds=0.05)
            assert scrubber.is_running
            for _ in range(40):
                if (
                    scrubber.last_report is not None
                    and scrubber.last_report.shards_repaired >= 1
                ):
                    break
                await asyncio.sleep(0.05)
            await scrubber.stop_background()
            assert not scrubber.is_running

        raw_repaired, _ = target_srv.store.get_shard(desc.chunk_id, target.shard_index)
        assert _sha256(raw_repaired) == target.shard_hash
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_gc_offline_node_deferral_and_concurrent_chunk_revival_safety(
    tmp_path: Path,
) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="gc-race-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(303).randbytes(6 * 1024)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("revive-target.bin", payload)
            target_cids = list(catalog.inspect_manifest("revive-target.bin").chunks.keys())
            await coord.delete_object("revive-target.bin")

        # Mark chunk(s) for sweep (Phase 1)
        async with MarkSweepReclaimer(catalog, grace_epochs=0) as reclaimer:
            mark_res = await reclaimer.mark()
            assert mark_res.chunks_marked == len(target_cids)

            # Before sweep runs, client writes an object containing the exact same chunk content!
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=erasure,
                chunking=chunking,
            ) as coord:
                await coord.put_object("revived.bin", payload)

            # Sweep must recognize the chunk was revived (superseded) and NOT delete its new shards!
            sweep_res = await reclaimer.sweep()
            assert sweep_res.chunks_superseded == len(target_cids)
            assert sweep_res.chunks_swept == 0

        async with ClusterCoordinator(catalog, keyring, erasure=erasure, chunking=chunking) as coord:
            assert await coord.get_object("revived.bin") == payload

        # Also verify conditional delete protects newer shard hash directly on ShardStore
        revived_desc = next(iter(catalog.inspect_manifest("revived.bin").chunks.values()))
        p0 = revived_desc.shards[0]
        srv0 = next(s for s in servers if s.node_id == p0.node_id)
        with pytest.raises(ShardConflictError):
            srv0.store.delete_shard(
                revived_desc.chunk_id,
                p0.shard_index,
                expected_sha256="0" * 64,
            )

        # Now test offline node deferral during sweep
        async with ClusterCoordinator(catalog, keyring, erasure=erasure, chunking=chunking) as coord:
            await coord.delete_object("revived.bin")

        await servers[0].stop()
        async with MarkSweepReclaimer(catalog, grace_epochs=0) as reclaimer:
            first_pass = await reclaimer.collect()
            assert first_pass.sweep.chunks_deferred >= 1
            assert catalog.list_gc_runs(phase=GCRunPhase.SWEEPING)

            # Bring node-0 back online and sweep again -> remaining shard deleted & finalized
            await servers[0].start()
            second_pass = await reclaimer.sweep()
            assert second_pass.runs_completed == 1
            assert second_pass.chunks_deferred == 0

        assert catalog.get_stats().unique_chunks == 0
        assert all(len(s.store.list_shards()) == 0 for s in servers)
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_gc_recovers_shards_deleted_checkpoint_and_reconciles_refcount_drift(
    tmp_path: Path,
) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = KeyRing.generate(key_id="gc-drift-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fixed", min_size=4096, avg_size=4096, max_size=4096)
    live_data = random.Random(304).randbytes(2048)
    dead_data = random.Random(305).randbytes(2048)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("live.bin", live_data)
            await coord.put_object("dead.bin", dead_data)
            live_cid = next(iter(catalog.inspect_manifest("live.bin").chunks.keys()))
            dead_cid = next(iter(catalog.inspect_manifest("dead.bin").chunks.keys()))
            await coord.delete_object("dead.bin")

        # Inject artificial ref_count drift before GC mark
        with catalog._write_tx() as conn:
            conn.execute("UPDATE chunks SET ref_count = 0 WHERE chunk_id = ?", (live_cid,))
            conn.execute("UPDATE chunks SET ref_count = 7 WHERE chunk_id = ?", (dead_cid,))
            conn.execute(
                "DELETE FROM manifests WHERE object_key = 'dead.bin'"
            )

        async with MarkSweepReclaimer(catalog, grace_epochs=0) as reclaimer:
            mark_res = await reclaimer.mark()
            assert mark_res.marked_chunk_ids == (dead_cid,)
            assert catalog.get_chunk_ref_count(live_cid) == 1

            # Simulate deleting shards and persisting SHARDS_DELETED checkpoint before crash
            dead_desc = catalog.get_chunk(dead_cid, include_sweeping=True)
            assert dead_desc is not None
            node_by_id = {s.node_id: s for s in servers}
            for placement in dead_desc.shards:
                node_by_id[placement.node_id].store.delete_shard(
                    dead_cid, placement.shard_index
                )
            catalog.record_gc_candidate_progress(
                mark_res.run_id,
                dead_cid,
                pending_shards=(),
                shards_deleted_delta=6,
                bytes_reclaimed_delta=sum(p.size_bytes for p in dead_desc.shards),
            )
            cands = catalog.list_gc_candidates(
                mark_res.run_id, states=(GCCandidateState.SHARDS_DELETED,)
            )
            assert len(cands) == 1

            # Resuming sweep finalizes the SHARDS_DELETED candidate and completes the run
            sweep_res = await reclaimer.sweep()
            assert sweep_res.runs_completed == 1
            assert sweep_res.chunks_swept == 1

        assert catalog.get_chunk(dead_cid, include_sweeping=True) is None
        assert catalog.get_chunk(live_cid) is not None
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_scrubber_background_loop_and_catalog_v1_migration(tmp_path: Path) -> None:
    # Verify opening a v1 schema SQLite file upgrades cleanly to v2
    legacy_db = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
        INSERT INTO schema_migrations VALUES (1, '2026-01-01T00:00:00+00:00');
        CREATE TABLE catalog_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        INSERT INTO catalog_meta VALUES ('current_epoch', '1');
        CREATE TABLE nodes (
            node_id TEXT PRIMARY KEY, endpoint TEXT NOT NULL, status TEXT NOT NULL,
            zone TEXT NOT NULL, capacity_bytes INTEGER, used_bytes INTEGER NOT NULL DEFAULT 0,
            last_heartbeat_at TEXT NOT NULL
        );
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY, raw_size INTEGER NOT NULL, stored_size INTEGER NOT NULL,
            data_shards INTEGER NOT NULL, parity_shards INTEGER NOT NULL, matrix_type TEXT NOT NULL,
            encryption_json TEXT, ref_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, last_scrubbed_at TEXT
        );
        CREATE TABLE shard_placements (
            chunk_id TEXT NOT NULL, shard_index INTEGER NOT NULL, is_parity INTEGER NOT NULL,
            node_id TEXT NOT NULL, shard_hash TEXT NOT NULL, size_bytes INTEGER NOT NULL,
            status TEXT NOT NULL, verified_at TEXT, PRIMARY KEY (chunk_id, shard_index)
        );
        CREATE TABLE manifests (
            object_key TEXT NOT NULL, version_id INTEGER NOT NULL, manifest_version INTEGER NOT NULL,
            epoch INTEGER NOT NULL, status TEXT NOT NULL, is_latest INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL, content_sha256 TEXT NOT NULL, content_type TEXT NOT NULL,
            erasure_json TEXT NOT NULL, chunking_json TEXT NOT NULL, metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL, deleted_at TEXT, deleted_epoch INTEGER,
            PRIMARY KEY (object_key, version_id)
        );
        CREATE TABLE manifest_chunks (
            object_key TEXT NOT NULL, version_id INTEGER NOT NULL, seq_index INTEGER NOT NULL,
            chunk_id TEXT NOT NULL, offset_bytes INTEGER NOT NULL, length_bytes INTEGER NOT NULL,
            raw_digest TEXT, PRIMARY KEY (object_key, version_id, seq_index)
        );
        """
    )
    conn.close()

    with MetadataCatalog(legacy_db) as migrated:
        assert migrated.schema_version == 2
        assert migrated.list_gc_runs() == []

    # Verify background scrubber loop heals injected bit-rot and validates lifecycle guards
    catalog, servers = await _start_cluster(tmp_path / "bg", count=6)
    keyring = KeyRing.generate(key_id="bg-scrub-key")
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fixed", min_size=4096, avg_size=4096, max_size=4096)
    payload = random.Random(205).randbytes(2048)

    try:
        with pytest.raises(ScrubberError):
            BitRotScrubber(catalog, request_timeout=0)
        with pytest.raises(GCError):
            MarkSweepReclaimer(catalog, grace_epochs=-1)

        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as coord:
            await coord.put_object("bg/item.bin", payload)

        desc = next(iter(catalog.inspect_manifest("bg/item.bin").chunks.values()))
        target = desc.shards[-1]
        target_srv = next(s for s in servers if s.node_id == target.node_id)
        target_srv.store.delete_shard(desc.chunk_id, target.shard_index)

        async with BitRotScrubber(catalog, keyring=keyring) as scrubber:
            scrubber.start_background(interval_seconds=0.05)
            assert scrubber.is_running
            for _ in range(40):
                if (
                    scrubber.last_report is not None
                    and scrubber.last_report.shards_repaired >= 1
                ):
                    break
                await asyncio.sleep(0.05)
            await scrubber.stop_background()
            assert not scrubber.is_running

        raw_repaired, _ = target_srv.store.get_shard(desc.chunk_id, target.shard_index)
        assert _sha256(raw_repaired) == target.shard_hash
    finally:
        await _stop_cluster(catalog, servers)
