from __future__ import annotations

import asyncio
import json
import random
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from parityfs.chaos import (
    ChaosCampaignReport,
    ChaosConfig,
    ChaosHttpTransport,
    ChaosRunReport,
    ChaosSuite,
    FaultKind,
    KillTrigger,
    WireBitFlipRule,
    corrupt_object_shards,
    flip_bytes,
    flip_shard_bytes,
)
from parityfs.chunking.fastcdc import chunk_data
from parityfs.cluster._shard_io import hrw_rank_nodes
from parityfs.cluster.coordinator import ClusterCoordinator
from parityfs.cluster.node import ShardNodeConfig, ShardNodeServer
from parityfs.crypto.envelope import KeyRing
from parityfs.exceptions import (
    ChaosError,
    InsufficientShardsError,
    NodeUnavailableError,
    ObjectNotFoundError,
    ParityFSError,
)
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import ChunkingConfig, ErasureConfig, NodeStatus, ShardStatus
from parityfs.scrubber import BitRotScrubber

REPO_ROOT = Path(__file__).resolve().parent.parent


def _deterministic_keyring(key_id: str = "chaos-key") -> KeyRing:
    return KeyRing(
        key_id=key_id,
        encryption_key=bytes(range(32)),
        addressing_key=bytes(range(32, 64)),
    )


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


def test_deterministic_flip_bytes_and_validation() -> None:
    assert issubclass(ChaosError, ParityFSError)

    payload = bytes(range(256)) * 4
    out_a, offsets_a = flip_bytes(payload, rng=random.Random(1234), flip_count=8)
    out_b, offsets_b = flip_bytes(payload, rng=random.Random(1234), flip_count=8)
    out_c, offsets_c = flip_bytes(payload, rng=random.Random(5678), flip_count=8)

    assert out_a == out_b
    assert offsets_a == offsets_b
    assert len(offsets_a) == 8
    assert len(set(offsets_a)) == 8
    assert out_a != payload
    assert out_a != out_c or offsets_a != offsets_c

    for idx in offsets_a:
        assert out_a[idx] != payload[idx]

    with pytest.raises(ChaosError):
        flip_bytes(b"", rng=random.Random(1), flip_count=1)
    with pytest.raises(ChaosError):
        flip_bytes(b"abc", rng=random.Random(1), flip_count=0)
    with pytest.raises(ChaosError):
        flip_bytes(b"abc", rng=random.Random(1), flip_count=True)
    with pytest.raises(ValueError):
        ChaosConfig(bitflip_shards_per_chunk=1, corrupt_modes=())


@pytest.mark.asyncio
async def test_flip_shard_bytes_disk_and_silent_modes(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = _deterministic_keyring()
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(77).randbytes(12 * 1024)
    node_by_id = {s.node_id: s for s in servers}

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
            auto_read_repair=True,
        ) as coord:
            await coord.put_object("flip/item.bin", payload)
            desc = next(iter(catalog.inspect_manifest("flip/item.bin").chunks.values()))
            p0, p1 = desc.shards[0], desc.shards[1]

            res_disk = flip_shard_bytes(
                node_by_id[p0.node_id],
                desc.chunk_id,
                p0.shard_index,
                rng=random.Random(9001),
                flip_count=4,
                mode="disk_bitflip",
            )
            assert res_disk.mode == "disk_bitflip"
            assert len(res_disk.flipped_offsets) == 4
            assert res_disk.original_sha256 != res_disk.corrupted_sha256

            res_silent = flip_shard_bytes(
                node_by_id[p1.node_id],
                desc.chunk_id,
                p1.shard_index,
                rng=random.Random(9002),
                flip_count=4,
                mode="silent_bitflip",
            )
            assert res_silent.mode == "silent_bitflip"
            assert res_silent.corrupted_sha256 != res_silent.original_sha256

            # disk_bitflip causes node 500; silent_bitflip returns HTTP 200 with corrupt bytes
            async with httpx.AsyncClient() as raw_client:
                disk_resp = await raw_client.get(
                    f"{node_by_id[p0.node_id].endpoint}/shards/{desc.chunk_id}/{p0.shard_index}"
                )
                silent_resp = await raw_client.get(
                    f"{node_by_id[p1.node_id].endpoint}/shards/{desc.chunk_id}/{p1.shard_index}"
                )
                assert disk_resp.status_code == 500
                assert silent_resp.status_code == 200

            with pytest.raises(ChaosError):
                flip_shard_bytes(
                    node_by_id[p0.node_id],
                    desc.chunk_id,
                    99,
                    rng=random.Random(1),
                )

            recovered, report = await coord.get_object_with_report("flip/item.bin")
            assert recovered == payload
            assert report.corrupt_shards_found >= 2
            assert report.shards_repaired >= 2
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_mid_get_server_kills_up_to_m_and_wire_bitflips(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = _deterministic_keyring()
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(404).randbytes(24 * 1024 + 17)
    node_by_id = {s.node_id: s for s in servers}

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as setup_coord:
            await setup_coord.put_object("mid-get/blob.bin", payload)

        inspected = catalog.inspect_manifest("mid-get/blob.bin")
        descs = sorted(inspected.chunks.values(), key=lambda d: d.chunk_id)
        assert len(descs) >= 3

        # Pick 2 distinct data nodes (== m) from the first chunk to kill mid-GET
        first_data_nodes = [p.node_id for p in descs[0].shards if not p.is_parity]
        kill_targets = first_data_nodes[:2]

        transport = ChaosHttpTransport(servers, seed=101)
        transport.arm_kills(
            [
                KillTrigger(node_id=kill_targets[0], method="GET", after_requests=1),
                KillTrigger(node_id=kill_targets[1], method="GET", after_requests=1),
            ]
        )

        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=erasure,
                chunking=chunking,
                http_client=client,
            ) as chaos_coord:
                recovered = await chaos_coord.get_object("mid-get/blob.bin")
                assert recovered == payload

        # Both target servers were actually stopped mid-transfer
        for nid in kill_targets:
            assert not node_by_id[nid].is_running
        kill_events = [e for e in transport.events if e.kind == FaultKind.NODE_KILL_GET]
        assert {e.node_id for e in kill_events} == set(kill_targets)

        # Revive servers, then test combined: 1 mid-GET server kill + 1 wire bit-flip per chunk
        await asyncio.gather(*(node_by_id[nid].start() for nid in kill_targets))
        transport.clear()
        kill_one = kill_targets[0]
        wire_rules = []
        for desc in descs:
            candidate = next(
                p for p in desc.shards if p.node_id != kill_one and not p.is_parity
            )
            wire_rules.append(
                WireBitFlipRule(chunk_id=desc.chunk_id, shard_index=candidate.shard_index, flip_count=6)
            )
        transport.arm_kills([KillTrigger(node_id=kill_one, method="GET", after_requests=0)])
        transport.arm_wire_flips(wire_rules)

        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=erasure,
                chunking=chunking,
                http_client=client,
                auto_read_repair=False,
            ) as chaos_coord:
                recovered = await chaos_coord.get_object("mid-get/blob.bin")
                assert recovered == payload

        assert not node_by_id[kill_one].is_running
        wire_events = [e for e in transport.events if e.kind == FaultKind.WIRE_BITFLIP]
        assert len(wire_events) == len(descs)
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_mid_put_server_kills_failover_degraded_and_rollback(tmp_path: Path) -> None:
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    keyring = _deterministic_keyring()
    payload = random.Random(515).randbytes(16 * 1024 + 9)

    # 1. Failover to spare nodes when m=2 servers die mid-PUT (8-node cluster)
    cat_spare, srv_spare = await _start_cluster(tmp_path / "spare", count=8)
    try:
        chunks = chunk_data(payload, chunking)
        first_cid = keyring.compute_address(chunks[0].data)
        ranked = hrw_rank_nodes(first_cid, cat_spare.list_nodes(NodeStatus.ONLINE))
        kill_nodes = [ranked[0].node_id, ranked[1].node_id]

        transport = ChaosHttpTransport(srv_spare, seed=7)
        transport.arm_kills(
            [
                KillTrigger(node_id=kill_nodes[0], method="PUT", after_requests=0),
                KillTrigger(node_id=kill_nodes[1], method="PUT", after_requests=1),
            ]
        )
        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            async with ClusterCoordinator(
                cat_spare,
                keyring,
                erasure=erasure,
                chunking=chunking,
                http_client=client,
            ) as coord:
                manifest = await coord.put_object("spare/item.bin", payload)
                assert manifest.size_bytes == len(payload)
                assert await coord.get_object("spare/item.bin") == payload

        by_id = {s.node_id: s for s in srv_spare}
        assert all(not by_id[nid].is_running for nid in kill_nodes)
        assert any(e.kind == FaultKind.NODE_KILL_PUT for e in transport.events)
    finally:
        await _stop_cluster(cat_spare, srv_spare)

    # 2. Degraded write succeeds on 6-node cluster when allow_degraded_writes=True
    cat_deg, srv_deg = await _start_cluster(tmp_path / "degraded", count=6)
    try:
        transport = ChaosHttpTransport(srv_deg, seed=8)
        transport.arm_kills(
            [
                KillTrigger(node_id="node-0", method="PUT", after_requests=0),
                KillTrigger(node_id="node-3", method="PUT", after_requests=1),
            ]
        )
        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            async with ClusterCoordinator(
                cat_deg,
                keyring,
                erasure=erasure,
                chunking=chunking,
                http_client=client,
                allow_degraded_writes=True,
            ) as coord:
                await coord.put_object("deg/item.bin", payload)
                assert await coord.get_object("deg/item.bin") == payload

        # Bring nodes back and verify BitRotScrubber heals MISSING shards
        for s in srv_deg:
            if not s.is_running:
                await s.start()
        async with ClusterCoordinator(cat_deg, keyring, erasure=erasure, chunking=chunking) as coord:
            await coord.health_check()
        async with BitRotScrubber(cat_deg, keyring=keyring) as scrubber:
            scrub = await scrubber.run_once()
            assert scrub.repair_failures == 0
            assert scrub.shards_repaired > 0
    finally:
        await _stop_cluster(cat_deg, srv_deg)

    # 3. Strict PUT without spares rolls back cleanly on mid-PUT server kill
    cat_strict, srv_strict = await _start_cluster(tmp_path / "strict", count=6)
    try:
        transport = ChaosHttpTransport(srv_strict, seed=9)
        transport.arm_kills([KillTrigger(node_id="node-2", method="PUT", after_requests=1)])
        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            async with ClusterCoordinator(
                cat_strict,
                keyring,
                erasure=erasure,
                chunking=chunking,
                http_client=client,
                allow_degraded_writes=False,
            ) as coord:
                with pytest.raises(NodeUnavailableError):
                    await coord.put_object("strict/fail.bin", payload)

        with pytest.raises(ObjectNotFoundError):
            cat_strict.get_manifest("strict/fail.bin")
        assert cat_strict.get_stats().unique_chunks == 0
        # Surviving nodes must have zero leaked shards after rollback
        for s in srv_strict:
            if s.is_running:
                assert s.store.list_shards() == []
    finally:
        await _stop_cluster(cat_strict, srv_strict)


@pytest.mark.asyncio
async def test_strict_put_rollback_cancels_inflight_siblings_with_no_leaked_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import parityfs.cluster.coordinator as coord_mod

    cat_strict, srv_strict = await _start_cluster(tmp_path / "strict-race", count=6)
    keyring = _deterministic_keyring()
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(505).randbytes(6 * 1024)

    orig_put = coord_mod.put_verified_shard
    seen_chunks: list[str] = []

    async def lag_non_primary_shards(
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        node: object,
        *,
        chunk_id: str,
        shard_index: int,
        is_parity: bool,
        shard_bytes: bytes,
    ) -> object:
        if chunk_id not in seen_chunks:
            seen_chunks.append(chunk_id)
        if chunk_id in seen_chunks[2:4] and getattr(node, "node_id", "") != "node-0":
            await asyncio.sleep(0.20)
        return await orig_put(
            client,
            semaphore,
            node,  # type: ignore[arg-type]
            chunk_id=chunk_id,
            shard_index=shard_index,
            is_parity=is_parity,
            shard_bytes=shard_bytes,
        )

    monkeypatch.setattr(coord_mod, "put_verified_shard", lag_non_primary_shards)

    try:
        transport = ChaosHttpTransport(srv_strict, seed=9)
        transport.arm_kills([KillTrigger(node_id="node-2", method="PUT", after_requests=1)])
        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            async with ClusterCoordinator(
                cat_strict,
                keyring,
                erasure=erasure,
                chunking=chunking,
                http_client=client,
                allow_degraded_writes=False,
            ) as coord:
                with pytest.raises(NodeUnavailableError):
                    await coord.put_object("strict/race.bin", payload)

        with pytest.raises(ObjectNotFoundError):
            cat_strict.get_manifest("strict/race.bin")
        assert cat_strict.get_stats().unique_chunks == 0
        for s in srv_strict:
            if s.is_running:
                assert s.store.list_shards() == []
    finally:
        await _stop_cluster(cat_strict, srv_strict)


@pytest.mark.asyncio
async def test_over_budget_chaos_fails_safely_with_insufficient_shards(tmp_path: Path) -> None:
    catalog, servers = await _start_cluster(tmp_path, count=6)
    keyring = _deterministic_keyring()
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    payload = random.Random(606).randbytes(8 * 1024)

    try:
        async with ClusterCoordinator(
            catalog,
            keyring,
            erasure=erasure,
            chunking=chunking,
        ) as setup_coord:
            await setup_coord.put_object("over/budget.bin", payload)

        # Corrupt 1 shard per chunk on node-0, then kill 2 OTHER nodes mid-GET -> 3 faults > m=2
        flips = corrupt_object_shards(
            catalog,
            servers,
            "over/budget.bin",
            seed=42,
            shards_per_chunk=1,
            flips_per_shard=4,
            modes=("silent_bitflip",),
            dead_node_ids=("node-1", "node-2"),
            max_total_faults_per_chunk=None,
        )
        assert len(flips) >= 1

        transport = ChaosHttpTransport(servers, seed=42)
        transport.arm_kills(
            [
                KillTrigger(node_id="node-1", method="GET", after_requests=0),
                KillTrigger(node_id="node-2", method="GET", after_requests=0),
            ]
        )
        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=erasure,
                chunking=chunking,
                http_client=client,
            ) as coord:
                with pytest.raises(InsufficientShardsError):
                    await coord.get_object("over/budget.bin")
    finally:
        await _stop_cluster(catalog, servers)


@pytest.mark.asyncio
async def test_chaos_suite_determinism_and_campaign(tmp_path: Path) -> None:
    payload = random.Random(999).randbytes(20 * 1024 + 33)
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)

    async def _run_with_seed(subdir: str, seed: int) -> ChaosRunReport:
        catalog, servers = await _start_cluster(tmp_path / subdir, count=8)
        try:
            suite = ChaosSuite(
                catalog,
                servers,
                _deterministic_keyring(),
                erasure=erasure,
                chunking=chunking,
                seed=seed,
            )
            cfg = ChaosConfig(
                seed=seed,
                max_killed_nodes=2,
                bitflip_shards_per_chunk=1,
                flips_per_shard=4,
                corrupt_modes=("disk_bitflip", "silent_bitflip", "wire_bitflip"),
                kill_during_put=True,
                kill_during_get=True,
                verify_scrub_heal=True,
            )
            return await suite.run_scenario("chaos/sample.bin", payload, config=cfg)
        finally:
            await _stop_cluster(catalog, servers)

    run_1 = await _run_with_seed("det-a", seed=2026)
    run_2 = await _run_with_seed("det-b", seed=2026)

    assert isinstance(run_1, ChaosRunReport)
    assert run_1.put_succeeded
    assert run_1.get_succeeded
    assert run_1.data_verified
    assert len(run_1.nodes_killed_put) == 2
    assert len(run_1.nodes_killed_get) >= 1
    assert run_1.shards_corrupted >= run_1.chunk_count
    assert run_1.bytes_flipped >= run_1.shards_corrupted * 4

    # Same seed yields identical deterministic fault selection and bit-flip offsets
    assert run_1.nodes_killed_put == run_2.nodes_killed_put
    assert run_1.nodes_killed_get == run_2.nodes_killed_get
    assert run_1.shards_corrupted == run_2.shards_corrupted
    assert run_1.bytes_flipped == run_2.bytes_flipped
    flips_1 = sorted(
        (e.kind, e.chunk_id, e.shard_index, e.flipped_offsets)
        for e in run_1.events
        if e.flipped_offsets
    )
    flips_2 = sorted(
        (e.kind, e.chunk_id, e.shard_index, e.flipped_offsets)
        for e in run_2.events
        if e.flipped_offsets
    )
    assert flips_1 == flips_2

    # Multi-seed campaign on one cluster
    cat_camp, srv_camp = await _start_cluster(tmp_path / "campaign", count=8)
    try:
        suite = ChaosSuite(
            cat_camp,
            srv_camp,
            _deterministic_keyring(),
            erasure=erasure,
            chunking=chunking,
            seed=1,
        )
        campaign = await suite.run_campaign(
            {
                "obj-a.bin": random.Random(10).randbytes(14 * 1024),
                "obj-b.bin": random.Random(20).randbytes(18 * 1024),
            },
            seeds=(11, 22, 33),
        )
        assert isinstance(campaign, ChaosCampaignReport)
        assert campaign.total_runs == 6
        assert campaign.all_verified
        assert campaign.total_nodes_killed > 0
        assert campaign.total_shards_corrupted > 0
        assert campaign.total_bytes_flipped > 0

        # Over-budget scenario through ChaosSuite fails safely
        over_cfg = ChaosConfig(
            seed=77,
            max_killed_nodes=2,
            bitflip_shards_per_chunk=1,
            flips_per_shard=4,
            corrupt_modes=("silent_bitflip",),
            kill_during_put=False,
            kill_during_get=True,
            verify_scrub_heal=False,
            allow_over_budget=True,
        )
        over_report = await suite.run_scenario(
            "over-suite.bin",
            random.Random(30).randbytes(10 * 1024),
            config=over_cfg,
        )
        assert over_report.put_succeeded
        assert not over_report.get_succeeded
        assert not over_report.data_verified
        assert over_report.error is not None

        with pytest.raises(ChaosError):
            ChaosSuite(cat_camp, (), _deterministic_keyring())
        with pytest.raises(ChaosError):
            await suite.run_campaign({})
        with pytest.raises(ChaosError):
            ChaosHttpTransport(())
    finally:
        await _stop_cluster(cat_camp, srv_camp)


def test_benchmark_script_runs_and_reports_real_metrics() -> None:
    bench_path = REPO_ROOT / "benchmarks" / "benchmark_storage.py"
    assert bench_path.is_file()

    proc = subprocess.run(
        [sys.executable, str(bench_path), "--quick", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)

    dedup_rows = report["fastcdc_dedup"]
    rs_rows = report["reed_solomon"]
    assert len(dedup_rows) >= 4
    assert len(rs_rows) >= 2

    by_key = {(r["scenario"], r["chunker_name"]): r for r in dedup_rows}
    prepend_cdc = by_key[("prepend_256b", "fastcdc_16k")]
    prepend_fix = by_key[("prepend_256b", "fixed_16k")]
    assert prepend_cdc["dedup_ratio"] > prepend_fix["dedup_ratio"] + 0.5
    assert prepend_cdc["dedup_ratio"] >= 1.75
    assert prepend_cdc["throughput_mb_s"] > 0

    for row in rs_rows:
        assert row["encode_mb_s"] > 0
        assert row["decode_mb_s"] > 0
        assert row["reconstruct_mb_s"] > 0
