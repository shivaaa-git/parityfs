"""Cluster configuration, key persistence, and node process management for the CLI."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field

from parityfs.cluster.node import NodeHealth, ShardNodeConfig, ShardNodeServer
from parityfs.crypto.envelope import (
    KeyRing,
    KeyStatus,
    generate_addressing_key,
    generate_encryption_key,
)
from parityfs.exceptions import ClusterError, NodeNotFoundError
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import (
    ChunkingConfig,
    ErasureConfig,
    NodeRecord,
    NodeStatus,
    UtcDatetime,
    utc_now,
)


class NodeSpec(BaseModel):
    """Static definition of a managed shard node in a local cluster."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    host: str = Field(default="127.0.0.1", min_length=1, max_length=255)
    port: int = Field(default=0, ge=0, le=65535)
    zone: str = Field(default="default", min_length=1, max_length=64)
    capacity_bytes: int | None = Field(default=None, ge=0)


class ClusterSpec(BaseModel):
    """Persisted cluster policy and node layout under cluster.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    erasure: ErasureConfig = Field(default_factory=ErasureConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    nodes: tuple[NodeSpec, ...] = ()


class KeyVersionSecret(BaseModel):
    """Persisted encryption key version material for local CLI clusters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key_id: str = Field(min_length=1, max_length=128)
    key_version: int = Field(ge=1)
    key_hex: str = Field(min_length=64, max_length=64)
    status: KeyStatus = KeyStatus.ACTIVE


class KeyBundle(BaseModel):
    """Persisted encryption and addressing keys under keys.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active_key_id: str = Field(min_length=1, max_length=128)
    active_key_version: int = Field(ge=1)
    addressing_key_id: str = Field(default="addr-default", min_length=1, max_length=128)
    addressing_key_version: int = Field(default=1, ge=1)
    addressing_key_hex: str = Field(min_length=32, max_length=128)
    keys: tuple[KeyVersionSecret, ...]


class NodeRuntimeInfo(BaseModel):
    """PID and bound endpoint metadata for a running shard server process."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    pid: int = Field(gt=0)
    host: str = Field(min_length=1, max_length=255)
    port: int = Field(gt=0, le=65535)
    endpoint: str = Field(min_length=1, max_length=512)
    zone: str = Field(default="default", min_length=1, max_length=64)
    started_at: UtcDatetime = Field(default_factory=utc_now)


def cluster_config_path(data_dir: Path) -> Path:
    """Return path to cluster.json."""
    return data_dir / "cluster.json"


def keys_path(data_dir: Path) -> Path:
    """Return path to keys.json."""
    return data_dir / "keys.json"


def catalog_db_path(data_dir: Path) -> Path:
    """Return path to catalog.db."""
    return data_dir / "catalog.db"


def pids_dir(data_dir: Path) -> Path:
    """Return directory storing per-node PID metadata files."""
    return data_dir / "pids"


def logs_dir(data_dir: Path) -> Path:
    """Return directory storing detached shard node logs."""
    return data_dir / "logs"


def node_data_dir(data_dir: Path, node_id: str) -> Path:
    """Return on-disk shard directory for a node."""
    return data_dir / "nodes" / node_id


def node_pid_path(data_dir: Path, node_id: str) -> Path:
    """Return PID metadata file path for a node."""
    return pids_dir(data_dir) / f"{node_id}.json"


def _atomic_write_text(target: Path, content: str, *, mode: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        if mode is not None:
            os.chmod(tmp_path, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
        os.replace(tmp_path, target)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def is_initialized(data_dir: Path) -> bool:
    """Return True when cluster.json, keys.json, and catalog.db exist."""
    return (
        cluster_config_path(data_dir).is_file()
        and keys_path(data_dir).is_file()
        and catalog_db_path(data_dir).is_file()
    )


def require_initialized(data_dir: Path) -> ClusterSpec:
    """Load ClusterSpec or raise a user-facing ClusterError when uninitialized."""
    if not is_initialized(data_dir):
        raise ClusterError(
            f"cluster is not initialized at {data_dir}. "
            "Run 'parityfs cluster init' or 'parityfs cluster start' first."
        )
    return ClusterSpec.model_validate_json(cluster_config_path(data_dir).read_text("utf-8"))


def init_cluster(
    data_dir: Path,
    *,
    nodes: int = 6,
    data_shards: int = 4,
    parity_shards: int = 2,
    chunking_algorithm: str = "fastcdc",
    min_size: int = 4096,
    avg_size: int = 16384,
    max_size: int = 65536,
    host: str = "127.0.0.1",
    base_port: int = 0,
    zones: int = 3,
    capacity_bytes: int | None = None,
    force: bool = False,
) -> tuple[ClusterSpec, KeyBundle]:
    """Initialize cluster configuration, key material, and SQLite WAL catalog."""
    if nodes < 1:
        raise ClusterError("nodes must be >= 1")
    if zones < 1:
        raise ClusterError("zones must be >= 1")
    if base_port < 0 or (base_port > 0 and base_port + nodes - 1 > 65535):
        raise ClusterError("base_port range exceeds valid TCP port bounds")

    cfg_file = cluster_config_path(data_dir)
    if cfg_file.exists() and not force:
        raise ClusterError(
            f"cluster already initialized at {data_dir}; pass --force to overwrite configuration"
        )

    erasure = ErasureConfig(data_shards=data_shards, parity_shards=parity_shards)
    if nodes < erasure.total_shards:
        raise ClusterError(
            f"nodes ({nodes}) must be >= data_shards + parity_shards ({erasure.total_shards})"
        )
    chunking = ChunkingConfig(
        algorithm=chunking_algorithm,  # type: ignore[arg-type]
        min_size=min_size,
        avg_size=avg_size,
        max_size=max_size,
    )

    node_specs = tuple(
        NodeSpec(
            node_id=f"node-{idx}",
            host=host,
            port=(base_port + idx) if base_port > 0 else 0,
            zone=f"zone-{idx % zones}",
            capacity_bytes=capacity_bytes,
        )
        for idx in range(nodes)
    )
    spec = ClusterSpec(erasure=erasure, chunking=chunking, nodes=node_specs)

    data_dir.mkdir(parents=True, exist_ok=True)
    pids_dir(data_dir).mkdir(parents=True, exist_ok=True)
    logs_dir(data_dir).mkdir(parents=True, exist_ok=True)

    key_file = keys_path(data_dir)
    if key_file.is_file():
        bundle = KeyBundle.model_validate_json(key_file.read_text("utf-8"))
    else:
        bundle = KeyBundle(
            active_key_id="cluster-dek",
            active_key_version=1,
            addressing_key_id="cluster-addr",
            addressing_key_version=1,
            addressing_key_hex=generate_addressing_key().hex(),
            keys=(
                KeyVersionSecret(
                    key_id="cluster-dek",
                    key_version=1,
                    key_hex=generate_encryption_key().hex(),
                    status=KeyStatus.ACTIVE,
                ),
            ),
        )
        _atomic_write_text(key_file, bundle.model_dump_json(indent=2), mode=0o600)

    _atomic_write_text(cfg_file, spec.model_dump_json(indent=2))

    with MetadataCatalog(catalog_db_path(data_dir)) as catalog:
        existing_nodes = {n.node_id: n for n in catalog.list_nodes()}
        for node in node_specs:
            node_dir = node_data_dir(data_dir, node.node_id)
            node_dir.mkdir(parents=True, exist_ok=True)
            prev = existing_nodes.get(node.node_id)
            endpoint = prev.endpoint if prev is not None else f"http://{node.host}:{node.port}"
            status = prev.status if prev is not None else NodeStatus.OFFLINE
            catalog.register_node(
                NodeRecord(
                    node_id=node.node_id,
                    endpoint=endpoint,
                    status=status,
                    zone=node.zone,
                    capacity_bytes=node.capacity_bytes,
                    used_bytes=prev.used_bytes if prev is not None else 0,
                )
            )

    return spec, bundle


def load_keyring(data_dir: Path) -> KeyRing:
    """Reconstruct a KeyRing from keys.json in the cluster directory."""
    require_initialized(data_dir)
    bundle = KeyBundle.model_validate_json(keys_path(data_dir).read_text("utf-8"))
    active_entry = next(
        (
            k
            for k in bundle.keys
            if k.key_id == bundle.active_key_id and k.key_version == bundle.active_key_version
        ),
        None,
    )
    if active_entry is None:
        raise ClusterError("keys.json is missing its active key entry")

    ring = KeyRing(
        bytes.fromhex(active_entry.key_hex),
        key_id=active_entry.key_id,
        key_version=active_entry.key_version,
        addressing_key=bytes.fromhex(bundle.addressing_key_hex),
        addressing_key_id=bundle.addressing_key_id,
        addressing_key_version=bundle.addressing_key_version,
    )
    for item in bundle.keys:
        if item.key_id == active_entry.key_id and item.key_version == active_entry.key_version:
            continue
        ring.add_key(
            item.key_id,
            item.key_version,
            bytes.fromhex(item.key_hex),
            status=item.status,
            activate=False,
        )
    return ring


def is_pid_alive(pid: int) -> bool:
    """Return True if a process with PID currently exists (reaping local zombies)."""
    if pid <= 0:
        return False
    with contextlib.suppress(ChildProcessError):
        waited_pid, _ = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_node_runtime(data_dir: Path, node_id: str) -> NodeRuntimeInfo | None:
    """Read runtime metadata for a node if a PID file exists and is valid."""
    pid_file = node_pid_path(data_dir, node_id)
    if not pid_file.is_file():
        return None
    try:
        return NodeRuntimeInfo.model_validate_json(pid_file.read_text("utf-8"))
    except (OSError, ValueError):
        return None


def _probe_node_health(endpoint: str, expected_node_id: str, timeout: float = 0.75) -> NodeHealth | None:
    try:
        resp = httpx.get(f"{endpoint.rstrip('/')}/health", timeout=timeout)
        if resp.status_code != 200:
            return None
        health = NodeHealth.model_validate(resp.json())
        if health.node_id != expected_node_id:
            return None
        return health
    except (httpx.HTTPError, ValueError):
        return None


def _tail_log(log_file: Path, max_lines: int = 12) -> str:
    if not log_file.is_file():
        return ""
    lines = log_file.read_text("utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _select_target_nodes(
    spec: ClusterSpec,
    node_ids: Sequence[str] | None,
) -> list[NodeSpec]:
    by_id = {n.node_id: n for n in spec.nodes}
    if not node_ids:
        return list(spec.nodes)
    missing = [nid for nid in node_ids if nid not in by_id]
    if missing:
        raise ClusterError(f"unknown node_id(s): {', '.join(missing)}")
    seen: set[str] = set()
    selected: list[NodeSpec] = []
    for nid in node_ids:
        if nid not in seen:
            seen.add(nid)
            selected.append(by_id[nid])
    return selected


def start_nodes(
    data_dir: Path,
    *,
    node_ids: Sequence[str] | None = None,
    startup_timeout: float = 15.0,
) -> list[NodeRuntimeInfo]:
    """Start detached shard node processes and register them in MetadataCatalog."""
    spec = require_initialized(data_dir)
    targets = _select_target_nodes(spec, node_ids)
    if not targets:
        raise ClusterError("cluster has no configured shard nodes")

    pids_dir(data_dir).mkdir(parents=True, exist_ok=True)
    logs_dir(data_dir).mkdir(parents=True, exist_ok=True)

    active_info: dict[str, NodeRuntimeInfo] = {}
    spawned: list[tuple[NodeSpec, subprocess.Popen[bytes], Path, Path]] = []

    try:
        for node in targets:
            pid_file = node_pid_path(data_dir, node.node_id)
            existing = read_node_runtime(data_dir, node.node_id)
            if existing is not None and is_pid_alive(existing.pid):
                if _probe_node_health(existing.endpoint, node.node_id) is not None:
                    active_info[node.node_id] = existing
                    continue

            pid_file.unlink(missing_ok=True)
            log_file = logs_dir(data_dir) / f"{node.node_id}.log"
            cmd = [
                sys.executable,
                "-m",
                "parityfs.cli",
                "cluster",
                "serve-node",
                "--data-dir",
                str(data_dir),
                "--node-id",
                node.node_id,
                "--host",
                node.host,
                "--port",
                str(node.port),
                "--zone",
                node.zone,
                "--ready-file",
                str(pid_file),
                "--no-register",
            ]
            if node.capacity_bytes is not None:
                cmd.extend(["--capacity-bytes", str(node.capacity_bytes)])

            with log_file.open("ab") as log_handle:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            spawned.append((node, proc, pid_file, log_file))

        deadline = time.monotonic() + startup_timeout
        pending = list(spawned)
        while pending:
            if time.monotonic() > deadline:
                missing_ids = ", ".join(item[0].node_id for item in pending)
                raise ClusterError(f"timed out waiting for shard node(s): {missing_ids}")

            still_pending: list[tuple[NodeSpec, subprocess.Popen[bytes], Path, Path]] = []
            for node, proc, pid_file, log_file in pending:
                exit_code = proc.poll()
                if exit_code is not None:
                    tail = _tail_log(log_file)
                    detail = f"\n{tail}" if tail else ""
                    raise ClusterError(
                        f"shard node {node.node_id!r} exited with code {exit_code}{detail}"
                    )

                info = read_node_runtime(data_dir, node.node_id)
                if info is not None and _probe_node_health(info.endpoint, node.node_id) is not None:
                    active_info[node.node_id] = info
                else:
                    still_pending.append((node, proc, pid_file, log_file))

            pending = still_pending
            if pending:
                time.sleep(0.05)

    except Exception:
        for node, proc, pid_file, _ in spawned:
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=2.0)
                if proc.poll() is None:
                    with contextlib.suppress(OSError):
                        proc.kill()
            pid_file.unlink(missing_ok=True)
        raise

    with MetadataCatalog(catalog_db_path(data_dir)) as catalog:
        for node in targets:
            info = active_info[node.node_id]
            health = _probe_node_health(info.endpoint, node.node_id)
            catalog.register_node(
                NodeRecord(
                    node_id=node.node_id,
                    endpoint=info.endpoint,
                    status=health.status if health is not None else NodeStatus.ONLINE,
                    zone=node.zone,
                    capacity_bytes=node.capacity_bytes,
                    used_bytes=health.used_bytes if health is not None else 0,
                )
            )

    return [active_info[node.node_id] for node in targets]


def stop_nodes(
    data_dir: Path,
    *,
    node_ids: Sequence[str] | None = None,
    shutdown_timeout: float = 5.0,
) -> list[str]:
    """Stop managed background shard nodes and mark them offline in the catalog."""
    spec = require_initialized(data_dir)
    targets = _select_target_nodes(spec, node_ids)
    pending: list[tuple[str, int]] = []
    signaled_ids: list[str] = []

    for node in targets:
        info = read_node_runtime(data_dir, node.node_id)
        if info is not None and is_pid_alive(info.pid):
            with contextlib.suppress(OSError):
                os.kill(info.pid, signal.SIGTERM)
            pending.append((node.node_id, info.pid))
            signaled_ids.append(node.node_id)
        else:
            node_pid_path(data_dir, node.node_id).unlink(missing_ok=True)

    deadline = time.monotonic() + shutdown_timeout
    while pending and time.monotonic() < deadline:
        pending = [(nid, pid) for nid, pid in pending if is_pid_alive(pid)]
        if pending:
            time.sleep(0.05)

    for _, pid in pending:
        if is_pid_alive(pid):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
            is_pid_alive(pid)

    for node in targets:
        node_pid_path(data_dir, node.node_id).unlink(missing_ok=True)

    with MetadataCatalog(catalog_db_path(data_dir)) as catalog:
        for node in targets:
            with contextlib.suppress(NodeNotFoundError):
                catalog.update_node_status(node.node_id, NodeStatus.OFFLINE)

    return signaled_ids


def _build_runtime_info(server: ShardNodeServer) -> NodeRuntimeInfo:
    return NodeRuntimeInfo(
        node_id=server.node_id,
        pid=os.getpid(),
        host=server.config.host,
        port=server.port,
        endpoint=server.endpoint,
        zone=server.config.zone,
        started_at=utc_now(),
    )


async def serve_single_node(
    data_dir: Path,
    *,
    node_id: str,
    host: str = "127.0.0.1",
    port: int = 0,
    zone: str = "default",
    capacity_bytes: int | None = None,
    ready_file: Path | None = None,
    register: bool = True,
) -> None:
    """Run one ShardNodeServer until SIGINT or SIGTERM."""
    server = ShardNodeServer(
        ShardNodeConfig(
            node_id=node_id,
            data_dir=node_data_dir(data_dir, node_id),
            host=host,
            port=port,
            zone=zone,
            capacity_bytes=capacity_bytes,
        )
    )
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    await server.start()
    try:
        info = _build_runtime_info(server)
        if ready_file is not None:
            _atomic_write_text(ready_file, info.model_dump_json(indent=2))
        if register and catalog_db_path(data_dir).is_file():
            with MetadataCatalog(catalog_db_path(data_dir)) as catalog:
                catalog.register_node(server.to_node_record())
        await stop_event.wait()
    finally:
        if ready_file is not None:
            existing = read_node_runtime(data_dir, node_id) if ready_file == node_pid_path(data_dir, node_id) else None
            if existing is None or existing.pid == os.getpid():
                ready_file.unlink(missing_ok=True)
        await server.stop()
        if register and catalog_db_path(data_dir).is_file():
            with MetadataCatalog(catalog_db_path(data_dir)) as catalog:
                with contextlib.suppress(NodeNotFoundError):
                    catalog.update_node_status(node_id, NodeStatus.OFFLINE)


async def run_foreground_cluster(
    data_dir: Path,
    *,
    node_ids: Sequence[str] | None = None,
) -> list[NodeRuntimeInfo]:
    """Run selected cluster nodes inside the current process until interrupted."""
    spec = require_initialized(data_dir)
    targets = _select_target_nodes(spec, node_ids)
    servers = [
        ShardNodeServer(
            ShardNodeConfig(
                node_id=node.node_id,
                data_dir=node_data_dir(data_dir, node.node_id),
                host=node.host,
                port=node.port,
                zone=node.zone,
                capacity_bytes=node.capacity_bytes,
            )
        )
        for node in targets
    ]
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    await asyncio.gather(*(srv.start() for srv in servers))
    infos: list[NodeRuntimeInfo] = []
    try:
        with MetadataCatalog(catalog_db_path(data_dir)) as catalog:
            for srv in servers:
                info = _build_runtime_info(srv)
                infos.append(info)
                _atomic_write_text(node_pid_path(data_dir, srv.node_id), info.model_dump_json(indent=2))
                catalog.register_node(srv.to_node_record())
        await stop_event.wait()
        return infos
    finally:
        for srv in servers:
            node_pid_path(data_dir, srv.node_id).unlink(missing_ok=True)
        await asyncio.gather(*(srv.stop() for srv in servers if srv.is_running), return_exceptions=True)
        with MetadataCatalog(catalog_db_path(data_dir)) as catalog:
            for srv in servers:
                with contextlib.suppress(NodeNotFoundError):
                    catalog.update_node_status(srv.node_id, NodeStatus.OFFLINE)
