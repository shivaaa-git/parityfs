from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner

from parityfs.cli import app
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import ShardStatus

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_cli_proc(args: list[str], *, input_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [sys.executable, "-m", "parityfs.cli", *args],
        cwd=REPO_ROOT,
        input=input_bytes,
        capture_output=True,
        check=False,
    )


@contextmanager
def _managed_cluster(
    data_dir: Path,
    *,
    nodes: int = 6,
    data_shards: int = 4,
    parity_shards: int = 2,
) -> Iterator[None]:
    init_proc = _run_cli_proc(
        [
            "cluster",
            "init",
            "--data-dir",
            str(data_dir),
            "--nodes",
            str(nodes),
            "--data-shards",
            str(data_shards),
            "--parity-shards",
            str(parity_shards),
            "--min-size",
            "512",
            "--avg-size",
            "1024",
            "--max-size",
            "4096",
        ]
    )
    assert init_proc.returncode == 0, init_proc.stderr.decode("utf-8", errors="replace")

    start_proc = _run_cli_proc(["cluster", "start", "--data-dir", str(data_dir)])
    assert start_proc.returncode == 0, start_proc.stderr.decode("utf-8", errors="replace")
    try:
        yield
    finally:
        _run_cli_proc(["cluster", "stop", "--data-dir", str(data_dir)])


def test_cli_help_version_and_subcommands() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0, res.output
    for cmd in ("cluster", "put", "get", "ls", "rm", "scrub", "gc", "bench"):
        assert cmd in res.output

    ver = runner.invoke(app, ["--version"])
    assert ver.exit_code == 0
    assert "0.1.0" in ver.output

    cluster_help = runner.invoke(app, ["cluster", "--help"])
    assert cluster_help.exit_code == 0
    for sub in ("init", "start", "stop", "status", "serve-node"):
        assert sub in cluster_help.output

    proc = _run_cli_proc(["--help"])
    assert proc.returncode == 0
    assert b"ParityFS" in proc.stdout or b"parityfs" in proc.stdout.lower()


def test_cli_bench_command_rich_and_json() -> None:
    runner = CliRunner()

    plain = runner.invoke(app, ["bench", "--quick"])
    assert plain.exit_code == 0, plain.output
    assert "FastCDC" in plain.output
    assert "Reed-Solomon" in plain.output

    as_json = runner.invoke(
        app,
        ["bench", "--quick", "--json", "--profile", "4:2", "--profile", "6:2"],
    )
    assert as_json.exit_code == 0, as_json.output
    payload = json.loads(as_json.output)
    assert "fastcdc_dedup" in payload
    assert "reed_solomon" in payload
    assert len(payload["reed_solomon"]) == 2

    by_key = {(r["scenario"], r["chunker_name"]): r for r in payload["fastcdc_dedup"]}
    assert by_key[("prepend_256b", "fastcdc_16k")]["dedup_ratio"] >= 1.75
    assert by_key[("prepend_256b", "fixed_16k")]["dedup_ratio"] < 1.2

    bad_profile = runner.invoke(app, ["bench", "--quick", "--profile", "invalid"])
    assert bad_profile.exit_code != 0


def test_cli_uninitialized_cluster_errors(tmp_path: Path) -> None:
    runner = CliRunner()
    empty_dir = tmp_path / "missing-cluster"

    for argv in (
        ["ls", "--data-dir", str(empty_dir)],
        ["cluster", "status", "--data-dir", str(empty_dir)],
        ["rm", "--data-dir", str(empty_dir), "nope.bin"],
        ["scrub", "--data-dir", str(empty_dir)],
        ["gc", "--data-dir", str(empty_dir)],
    ):
        res = runner.invoke(app, argv)
        assert res.exit_code != 0
        assert "not initialized" in res.output.lower()


def test_cli_end_to_end_cluster_degraded_scrub_and_gc(tmp_path: Path) -> None:
    data_dir = tmp_path / "cluster-state"
    src_file = tmp_path / "sample.bin"
    restored_file = tmp_path / "restored.bin"
    payload = random.Random(42).randbytes(24 * 1024 + 137)
    src_file.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    with _managed_cluster(data_dir, nodes=6, data_shards=4, parity_shards=2):
        # Status reports 6 online nodes
        status_proc = _run_cli_proc(["cluster", "status", "--data-dir", str(data_dir), "--json"])
        assert status_proc.returncode == 0, status_proc.stderr.decode()
        status_data = json.loads(status_proc.stdout)
        assert status_data["stats"]["online_nodes"] == 6
        assert len(status_data["nodes"]) == 6
        assert all(n["status"] == "online" for n in status_data["nodes"])

        # PUT file
        put_proc = _run_cli_proc(
            [
                "put",
                "--data-dir",
                str(data_dir),
                str(src_file),
                "datasets/sample.bin",
                "--json",
            ]
        )
        assert put_proc.returncode == 0, put_proc.stderr.decode()
        put_json = json.loads(put_proc.stdout)
        assert put_json["object_key"] == "datasets/sample.bin"
        assert put_json["size_bytes"] == len(payload)
        assert put_json["content_sha256"] == expected_sha
        assert put_json["version_id"] == 1

        # LS lists uploaded object
        ls_proc = _run_cli_proc(["ls", "--data-dir", str(data_dir), "--json"])
        assert ls_proc.returncode == 0, ls_proc.stderr.decode()
        listed = json.loads(ls_proc.stdout)
        assert [item["object_key"] for item in listed] == ["datasets/sample.bin"]

        # Stop 2 nodes (== parity_shards m=2) and verify degraded GET succeeds
        stop_two = _run_cli_proc(
            [
                "cluster",
                "stop",
                "--data-dir",
                str(data_dir),
                "--node",
                "node-0",
                "--node",
                "node-4",
            ]
        )
        assert stop_two.returncode == 0, stop_two.stderr.decode()

        degraded_get = _run_cli_proc(
            [
                "get",
                "--data-dir",
                str(data_dir),
                "datasets/sample.bin",
                str(restored_file),
                "--json",
            ]
        )
        assert degraded_get.returncode == 0, degraded_get.stderr.decode()
        assert restored_file.read_bytes() == payload

        # Restart stopped nodes
        restart_two = _run_cli_proc(
            [
                "cluster",
                "start",
                "--data-dir",
                str(data_dir),
                "--node",
                "node-0",
                "--node",
                "node-4",
            ]
        )
        assert restart_two.returncode == 0, restart_two.stderr.decode()

        # Corrupt one shard on disk and heal with scrub
        with MetadataCatalog(data_dir / "catalog.db") as catalog:
            inspected = catalog.inspect_manifest("datasets/sample.bin")
            first_desc = next(iter(inspected.chunks.values()))
            target_shard = first_desc.shards[0]
            shard_bin = (
                data_dir
                / "nodes"
                / target_shard.node_id
                / "shards"
                / first_desc.chunk_id[:2]
                / first_desc.chunk_id
                / f"{target_shard.shard_index}.bin"
            )
            raw_shard = bytearray(shard_bin.read_bytes())
            raw_shard[0] ^= 0xFF
            shard_bin.write_bytes(bytes(raw_shard))

        scrub_proc = _run_cli_proc(["scrub", "--data-dir", str(data_dir), "--json"])
        assert scrub_proc.returncode == 0, scrub_proc.stderr.decode()
        scrub_json = json.loads(scrub_proc.stdout)
        assert scrub_json["corrupt_shards_found"] >= 1
        assert scrub_json["shards_repaired"] >= 1
        assert scrub_json["repair_failures"] == 0

        with MetadataCatalog(data_dir / "catalog.db") as catalog:
            post_desc = catalog.inspect_manifest("datasets/sample.bin").chunks[first_desc.chunk_id]
            assert all(s.status == ShardStatus.HEALTHY for s in post_desc.shards)

        # RM tombstones the object, GC reclaims chunks after grace epoch
        rm_proc = _run_cli_proc(
            ["rm", "--data-dir", str(data_dir), "datasets/sample.bin", "--json"]
        )
        assert rm_proc.returncode == 0, rm_proc.stderr.decode()
        rm_json = json.loads(rm_proc.stdout)
        assert rm_json["status"] == "tombstoned"

        ls_active = _run_cli_proc(["ls", "--data-dir", str(data_dir), "--json"])
        assert json.loads(ls_active.stdout) == []

        gc_proc = _run_cli_proc(
            [
                "gc",
                "--data-dir",
                str(data_dir),
                "--advance-epoch",
                "--grace-epochs",
                "1",
                "--json",
            ]
        )
        assert gc_proc.returncode == 0, gc_proc.stderr.decode()
        gc_json = json.loads(gc_proc.stdout)
        assert gc_json["mark"]["tombstones_purged"] == 1
        assert gc_json["sweep"]["chunks_swept"] == len(inspected.chunks)
        assert gc_json["sweep"]["shards_deleted"] == 6 * len(inspected.chunks)

    # Cluster stopped cleanly; status reflects offline nodes
    post_stop = _run_cli_proc(["cluster", "status", "--data-dir", str(data_dir), "--json"])
    assert post_stop.returncode == 0
    assert json.loads(post_stop.stdout)["stats"]["online_nodes"] == 0


def test_cli_stdin_stdout_cas_aad_ls_and_two_phase_gc(tmp_path: Path) -> None:
    data_dir = tmp_path / "cluster-runner"
    runner = CliRunner()
    payload_v1 = os.urandom(4096 + 73)
    payload_v2 = os.urandom(5120 + 19)

    with _managed_cluster(data_dir, nodes=6, data_shards=4, parity_shards=2):
        # Root --data-dir before subcommand + stdin PUT
        put_stdin = runner.invoke(
            app,
            [
                "--data-dir",
                str(data_dir),
                "put",
                "-",
                "logs/app.bin",
                "--aad",
                "tenant=alpha",
                "--meta",
                "env=prod",
                "--json",
            ],
            input=payload_v1,
        )
        assert put_stdin.exit_code == 0, put_stdin.output
        assert json.loads(put_stdin.output)["version_id"] == 1

        # Duplicate PUT without --overwrite fails cleanly
        dup_put = runner.invoke(
            app,
            ["put", "--data-dir", str(data_dir), "-", "logs/app.bin"],
            input=payload_v2,
        )
        assert dup_put.exit_code != 0

        # CAS mismatch fails; matching version succeeds
        bad_cas = runner.invoke(
            app,
            [
                "put",
                "--data-dir",
                str(data_dir),
                "-",
                "logs/app.bin",
                "--expected-version",
                "99",
            ],
            input=payload_v2,
        )
        assert bad_cas.exit_code != 0

        good_cas = runner.invoke(
            app,
            [
                "put",
                "--data-dir",
                str(data_dir),
                "-",
                "logs/app.bin",
                "--expected-version",
                "1",
                "--aad",
                "tenant=alpha",
                "--json",
            ],
            input=payload_v2,
        )
        assert good_cas.exit_code == 0, good_cas.output
        assert json.loads(good_cas.output)["version_id"] == 2

        # Wrong AAD rejected on GET
        bad_aad = runner.invoke(
            app,
            ["get", "--data-dir", str(data_dir), "logs/app.bin", "--aad", "tenant=wrong"],
        )
        assert bad_aad.exit_code != 0

        # Binary GET to stdout preserves exact bytes
        stdout_get = _run_cli_proc(
            [
                "get",
                "--data-dir",
                str(data_dir),
                "logs/app.bin",
                "-",
                "--aad",
                "tenant=alpha",
            ]
        )
        assert stdout_get.returncode == 0, stdout_get.stderr.decode()
        assert stdout_get.stdout == payload_v2

        # Also upload another prefix and test ls filtering + two-phase gc
        runner.invoke(
            app,
            ["put", "--data-dir", str(data_dir), "-", "models/weights.bin"],
            input=b"weights-data" * 128,
        )
        ls_filtered = runner.invoke(
            app,
            ["ls", "--data-dir", str(data_dir), "logs/", "--json"],
        )
        assert ls_filtered.exit_code == 0
        assert [row["object_key"] for row in json.loads(ls_filtered.output)] == ["logs/app.bin"]

        # Remove logs/app.bin and run mark-only + sweep-only
        assert runner.invoke(app, ["rm", "--data-dir", str(data_dir), "logs/app.bin"]).exit_code == 0
        ls_tomb = runner.invoke(
            app,
            ["ls", "--data-dir", str(data_dir), "--all", "--json"],
        )
        assert ls_tomb.exit_code == 0
        statuses = {row["object_key"]: row["status"] for row in json.loads(ls_tomb.output)}
        assert statuses == {"logs/app.bin": "tombstoned", "models/weights.bin": "active"}

        bad_gc = runner.invoke(
            app,
            ["gc", "--data-dir", str(data_dir), "--mark-only", "--sweep-only"],
        )
        assert bad_gc.exit_code != 0

        mark_res = runner.invoke(
            app,
            [
                "gc",
                "--data-dir",
                str(data_dir),
                "--advance-epoch",
                "--grace-epochs",
                "1",
                "--mark-only",
                "--json",
            ],
        )
        assert mark_res.exit_code == 0, mark_res.output
        mark_data = json.loads(mark_res.output)
        assert mark_data["chunks_marked"] >= 1

        sweep_res = runner.invoke(
            app,
            [
                "gc",
                "--data-dir",
                str(data_dir),
                "--sweep-only",
                "--run-id",
                mark_data["run_id"],
                "--json",
            ],
        )
        assert sweep_res.exit_code == 0, sweep_res.output
        assert json.loads(sweep_res.output)["chunks_swept"] == mark_data["chunks_marked"]


def test_cli_auto_init_default_key_scrub_object_and_foreground_signal(tmp_path: Path) -> None:
    import signal
    import time

    auto_dir = tmp_path / "auto-cluster"
    runner = CliRunner()

    # cluster start auto-initializes when cluster.json does not exist yet
    try:
        start_res = runner.invoke(
            app,
            ["cluster", "start", "--data-dir", str(auto_dir), "--nodes", "6", "--json"],
        )
        assert start_res.exit_code == 0, start_res.output
        assert len(json.loads(start_res.output)) == 6

        sample = tmp_path / "auto-name.bin"
        payload = b"auto-key-payload-" * 64
        sample.write_bytes(payload)

        # Omit object_key -> defaults to file basename
        put_res = runner.invoke(app, ["put", "--data-dir", str(auto_dir), str(sample), "--json"])
        assert put_res.exit_code == 0, put_res.output
        assert json.loads(put_res.output)["object_key"] == "auto-name.bin"

        # Scrub single object
        scrub_res = runner.invoke(
            app,
            ["scrub", "--data-dir", str(auto_dir), "auto-name.bin", "--json"],
        )
        assert scrub_res.exit_code == 0, scrub_res.output
        assert json.loads(scrub_res.output)["chunks_healthy"] >= 1
    finally:
        runner.invoke(app, ["cluster", "stop", "--data-dir", str(auto_dir)])

    # Foreground mode boots in-process and shuts down cleanly on SIGTERM
    fg_dir = tmp_path / "fg-cluster"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "parityfs.cli",
            "cluster",
            "start",
            "--data-dir",
            str(fg_dir),
            "--foreground",
        ],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if (fg_dir / "pids" / "node-5.json").is_file():
                break
            assert proc.poll() is None, f"foreground cluster exited early: {proc.stderr.read()}"
            time.sleep(0.05)
        assert (fg_dir / "pids" / "node-5.json").is_file()

        proc.send_signal(signal.SIGTERM)
        ret = proc.wait(timeout=10.0)
        assert ret == 0
        assert not (fg_dir / "pids" / "node-0.json").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

