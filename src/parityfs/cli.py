"""Typer and Rich CLI for ParityFS cluster management, object operations, scrub, GC, and benchmarks."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Literal, NoReturn, TypeVar

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from parityfs import __version__
from parityfs._cli_state import (
    ClusterSpec,
    catalog_db_path,
    init_cluster,
    is_initialized,
    is_pid_alive,
    load_keyring,
    read_node_runtime,
    require_initialized,
    run_foreground_cluster,
    serve_single_node,
    start_nodes,
    stop_nodes,
)
from parityfs.bench import parse_rs_profile, run_storage_benchmarks
from parityfs.cluster.coordinator import ClusterCoordinator
from parityfs.cluster.node import NodeHealth
from parityfs.exceptions import ParityFSError
from parityfs.gc.reclaimer import MarkSweepReclaimer
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.models import ErasureConfig, NodeStatus
from parityfs.scrubber import BitRotScrubber

T = TypeVar("T")

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="parityfs",
    help="FastCDC-deduplicated, Reed-Solomon erasure-coded distributed object store.",
    no_args_is_help=True,
)
cluster_app = typer.Typer(
    name="cluster",
    help="Initialize, start, inspect, and stop local shard node clusters.",
    no_args_is_help=True,
)
app.add_typer(cluster_app, name="cluster")

DataDirOption = Annotated[
    Path | None,
    typer.Option(
        "--data-dir",
        "-d",
        envvar="PARITYFS_DATA_DIR",
        help="Cluster state directory [default: .parityfs]",
    ),
]


def _resolve_data_dir(ctx: typer.Context, data_dir: Path | None) -> Path:
    if data_dir is not None:
        return data_dir
    if isinstance(ctx.obj, dict) and ctx.obj.get("data_dir") is not None:
        return Path(ctx.obj["data_dir"])
    return Path(".parityfs")


def _fail(exc: BaseException | str) -> NoReturn:
    err_console.print(f"[red]Error:[/red] {exc}")
    raise typer.Exit(code=1)


def _run_checked(fn: Callable[[], T]) -> T:
    try:
        return fn()
    except typer.Exit:
        raise
    except (ParityFSError, ValidationError, ValueError, OSError) as exc:
        _fail(exc)


def _emit_json(payload: object) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{size} B"


def _parse_metadata(pairs: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in pairs or ():
        if "=" not in raw:
            raise ValueError(f"invalid metadata entry {raw!r}; expected KEY=VALUE")
        key, value = raw.split("=", 1)
        if not key:
            raise ValueError(f"invalid metadata entry {raw!r}; key cannot be empty")
        parsed[key] = value
    return parsed


def _load_runtime(data_dir: Path) -> tuple[ClusterSpec, MetadataCatalog]:
    spec = require_initialized(data_dir)
    catalog = MetadataCatalog(catalog_db_path(data_dir))
    return spec, catalog


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"parityfs {__version__}")
        raise typer.Exit(code=0)


@app.callback()
def root_callback(
    ctx: typer.Context,
    data_dir: DataDirOption = None,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show ParityFS version and exit.",
        ),
    ] = False,
) -> None:
    """ParityFS distributed object store CLI."""
    _ = version
    ctx.obj = {"data_dir": data_dir}


@cluster_app.command("init")
def cluster_init(
    ctx: typer.Context,
    data_dir: DataDirOption = None,
    nodes: Annotated[int, typer.Option("--nodes", "-n", min=1, help="Number of shard nodes.")] = 6,
    data_shards: Annotated[int, typer.Option("--data-shards", "-k", min=1, help="Reed-Solomon data shards.")] = 4,
    parity_shards: Annotated[int, typer.Option("--parity-shards", "-m", min=0, help="Reed-Solomon parity shards.")] = 2,
    chunking: Annotated[Literal["fastcdc", "fixed"], typer.Option("--chunking", help="Chunking algorithm.")] = "fastcdc",
    min_size: Annotated[int, typer.Option("--min-size", min=256, help="Minimum chunk size in bytes.")] = 4096,
    avg_size: Annotated[int, typer.Option("--avg-size", min=256, help="Target average chunk size in bytes.")] = 16384,
    max_size: Annotated[int, typer.Option("--max-size", min=256, help="Maximum chunk size in bytes.")] = 65536,
    host: Annotated[str, typer.Option("--host", help="Bind host for shard servers.")] = "127.0.0.1",
    base_port: Annotated[int, typer.Option("--base-port", min=0, max=65535, help="Starting port (0 for ephemeral).")] = 0,
    zones: Annotated[int, typer.Option("--zones", min=1, help="Number of failure zones.")] = 3,
    capacity_mb: Annotated[int | None, typer.Option("--capacity-mb", min=1, help="Per-node capacity limit in MiB.")] = None,
    force: Annotated[bool, typer.Option("--force", "-f", help="Overwrite existing cluster.json.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Initialize a cluster catalog, key ring, and node definitions."""
    target_dir = _resolve_data_dir(ctx, data_dir)
    cap_bytes = capacity_mb * 1024 * 1024 if capacity_mb is not None else None
    spec, bundle = _run_checked(
        lambda: init_cluster(
            target_dir,
            nodes=nodes,
            data_shards=data_shards,
            parity_shards=parity_shards,
            chunking_algorithm=chunking,
            min_size=min_size,
            avg_size=avg_size,
            max_size=max_size,
            host=host,
            base_port=base_port,
            zones=zones,
            capacity_bytes=cap_bytes,
            force=force,
        )
    )
    if json_output:
        _emit_json(
            {
                "data_dir": str(target_dir),
                "nodes": len(spec.nodes),
                "erasure": spec.erasure.model_dump(mode="json"),
                "chunking": spec.chunking.model_dump(mode="json"),
                "active_key_id": bundle.active_key_id,
            }
        )
        return

    console.print(
        f"Initialized ParityFS cluster in [cyan]{target_dir}[/cyan] "
        f"({len(spec.nodes)} nodes, RS({spec.erasure.data_shards},{spec.erasure.parity_shards}), "
        f"{spec.chunking.algorithm})."
    )


@cluster_app.command("start")
def cluster_start(
    ctx: typer.Context,
    data_dir: DataDirOption = None,
    node: Annotated[list[str] | None, typer.Option("--node", help="Start specific node ID(s) only.")] = None,
    nodes: Annotated[int, typer.Option("--nodes", "-n", min=1, help="Node count when auto-initializing.")] = 6,
    data_shards: Annotated[int, typer.Option("--data-shards", "-k", min=1, help="RS data shards when auto-initializing.")] = 4,
    parity_shards: Annotated[int, typer.Option("--parity-shards", "-m", min=0, help="RS parity shards when auto-initializing.")] = 2,
    host: Annotated[str, typer.Option("--host", help="Bind host when auto-initializing.")] = "127.0.0.1",
    base_port: Annotated[int, typer.Option("--base-port", min=0, max=65535, help="Base port when auto-initializing.")] = 0,
    foreground: Annotated[bool, typer.Option("--foreground", "-f", help="Run nodes in the foreground until interrupted.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Start local shard node servers (auto-initializing if needed)."""
    target_dir = _resolve_data_dir(ctx, data_dir)

    def _run() -> None:
        if not is_initialized(target_dir):
            init_cluster(
                target_dir,
                nodes=nodes,
                data_shards=data_shards,
                parity_shards=parity_shards,
                host=host,
                base_port=base_port,
            )
        if foreground:
            console.print(f"Starting ParityFS cluster in foreground ([cyan]{target_dir}[/cyan]); press Ctrl+C to stop.")
            asyncio.run(run_foreground_cluster(target_dir, node_ids=node))
            return

        started = start_nodes(target_dir, node_ids=node)
        if json_output:
            _emit_json([item.model_dump(mode="json") for item in started])
            return

        table = Table(title=f"Cluster Nodes ({target_dir})")
        table.add_column("Node ID", style="cyan", no_wrap=True)
        table.add_column("PID", justify="right")
        table.add_column("Endpoint", no_wrap=True)
        table.add_column("Zone")
        table.add_column("Status", style="green")
        for item in started:
            table.add_row(item.node_id, str(item.pid), item.endpoint, item.zone, "online")
        console.print(table)

    _run_checked(_run)


@cluster_app.command("stop")
def cluster_stop(
    ctx: typer.Context,
    data_dir: DataDirOption = None,
    node: Annotated[list[str] | None, typer.Option("--node", help="Stop specific node ID(s) only.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Stop detached shard node processes and mark them offline."""
    target_dir = _resolve_data_dir(ctx, data_dir)
    stopped = _run_checked(lambda: stop_nodes(target_dir, node_ids=node))
    if json_output:
        _emit_json({"stopped": stopped})
        return
    if stopped:
        console.print(f"Stopped shard node(s): {', '.join(stopped)}")
    else:
        console.print("No running shard nodes to stop.")


@cluster_app.command("status")
def cluster_status(
    ctx: typer.Context,
    data_dir: DataDirOption = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Probe registered shard nodes and display cluster health and catalog metrics."""
    target_dir = _resolve_data_dir(ctx, data_dir)

    async def _probe() -> tuple[dict[str, NodeHealth | None], list[dict[str, object]], dict[str, object]]:
        spec, catalog = _load_runtime(target_dir)
        keyring = load_keyring(target_dir)
        try:
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=spec.erasure,
                chunking=spec.chunking,
            ) as coord:
                health_map = await coord.health_check(update_catalog=True)
            records = catalog.list_nodes()
            stats = catalog.get_stats()
            node_rows: list[dict[str, object]] = []
            for rec in records:
                runtime = read_node_runtime(target_dir, rec.node_id)
                pid = runtime.pid if runtime is not None and is_pid_alive(runtime.pid) else None
                health = health_map.get(rec.node_id)
                node_rows.append(
                    {
                        "node_id": rec.node_id,
                        "endpoint": rec.endpoint,
                        "zone": rec.zone,
                        "status": rec.status.value,
                        "pid": pid,
                        "shard_count": health.shard_count if health is not None else None,
                        "used_bytes": rec.used_bytes,
                        "capacity_bytes": rec.capacity_bytes,
                    }
                )
            return health_map, node_rows, stats.model_dump(mode="json")
        finally:
            catalog.close()

    _, node_rows, stats_dict = _run_checked(lambda: asyncio.run(_probe()))
    if json_output:
        _emit_json({"data_dir": str(target_dir), "nodes": node_rows, "stats": stats_dict})
        return

    table = Table(title=f"ParityFS Cluster Status ({target_dir})")
    table.add_column("Node ID", style="cyan", no_wrap=True)
    table.add_column("Endpoint", no_wrap=True)
    table.add_column("Zone")
    table.add_column("Status")
    table.add_column("PID", justify="right")
    table.add_column("Shards", justify="right")
    table.add_column("Used", justify="right")
    for row in node_rows:
        status_str = str(row["status"])
        styled_status = (
            f"[green]{status_str}[/green]"
            if status_str == NodeStatus.ONLINE.value
            else f"[red]{status_str}[/red]"
        )
        shards_val = str(row["shard_count"]) if row["shard_count"] is not None else "-"
        pid_val = str(row["pid"]) if row["pid"] is not None else "-"
        table.add_row(
            str(row["node_id"]),
            str(row["endpoint"]),
            str(row["zone"]),
            styled_status,
            pid_val,
            shards_val,
            _format_bytes(int(row["used_bytes"])),
        )
    console.print(table)
    console.print(
        f"Epoch {stats_dict['current_epoch']} | "
        f"Active objects: {stats_dict['active_objects']} | "
        f"Unique chunks: {stats_dict['unique_chunks']} | "
        f"Logical: {_format_bytes(int(stats_dict['logical_bytes']))} | "
        f"Physical shards: {_format_bytes(int(stats_dict['physical_stored_bytes']))} | "
        f"Dedup ratio: {float(stats_dict['dedup_ratio']):.2f}x"
    )


@cluster_app.command("serve-node")
def cluster_serve_node(
    ctx: typer.Context,
    data_dir: DataDirOption = None,
    node_id: Annotated[str, typer.Option("--node-id", help="Node identifier.")] = "node-0",
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=0, max=65535, help="Bind port (0 for ephemeral).")] = 0,
    zone: Annotated[str, typer.Option("--zone", help="Failure zone label.")] = "default",
    capacity_bytes: Annotated[int | None, typer.Option("--capacity-bytes", min=0, help="Node capacity in bytes.")] = None,
    ready_file: Annotated[Path | None, typer.Option("--ready-file", help="Write bound endpoint JSON once listening.")] = None,
    register: Annotated[bool, typer.Option("--register/--no-register", help="Register node in catalog.db on start.")] = True,
) -> None:
    """Run a single FastAPI ShardNodeServer in the foreground."""
    target_dir = _resolve_data_dir(ctx, data_dir)
    _run_checked(
        lambda: asyncio.run(
            serve_single_node(
                target_dir,
                node_id=node_id,
                host=host,
                port=port,
                zone=zone,
                capacity_bytes=capacity_bytes,
                ready_file=ready_file,
                register=register,
            )
        )
    )


@app.command("put")
def put_object(
    ctx: typer.Context,
    source: Annotated[str, typer.Argument(help="Local file path or '-' for stdin.")],
    object_key: Annotated[str | None, typer.Argument(help="Target object key (defaults to file basename).")] = None,
    data_dir: DataDirOption = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", "-f", help="Overwrite an existing active object.")] = False,
    expected_version: Annotated[int | None, typer.Option("--expected-version", min=0, help="CAS expected active version.")] = None,
    content_type: Annotated[str, typer.Option("--content-type", help="Object MIME type.")] = "application/octet-stream",
    aad: Annotated[str, typer.Option("--aad", help="Additional authenticated data context.")] = "",
    meta: Annotated[list[str] | None, typer.Option("--meta", help="Metadata KEY=VALUE entry (repeatable).")] = None,
    allow_degraded: Annotated[bool, typer.Option("--allow-degraded", help="Allow writes with < k+m online nodes.")] = False,
    data_shards: Annotated[int | None, typer.Option("--data-shards", "-k", min=1, help="Override RS data shards.")] = None,
    parity_shards: Annotated[int | None, typer.Option("--parity-shards", "-m", min=0, help="Override RS parity shards.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Chunk, encrypt, erasure-code, and stripe an object into the cluster."""
    target_dir = _resolve_data_dir(ctx, data_dir)

    async def _run() -> dict[str, object]:
        if source == "-":
            if not object_key:
                raise ValueError("object_key is required when reading from stdin ('-')")
            raw = sys.stdin.buffer.read()
            resolved_key = object_key
        else:
            src_path = Path(source)
            if not src_path.is_file():
                raise ValueError(f"source file not found: {src_path}")
            raw = src_path.read_bytes()
            resolved_key = object_key or src_path.name

        parsed_meta = _parse_metadata(meta)
        spec, catalog = _load_runtime(target_dir)
        keyring = load_keyring(target_dir)
        erasure = spec.erasure
        if data_shards is not None or parity_shards is not None:
            erasure = ErasureConfig(
                data_shards=data_shards if data_shards is not None else spec.erasure.data_shards,
                parity_shards=parity_shards if parity_shards is not None else spec.erasure.parity_shards,
            )

        try:
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=erasure,
                chunking=spec.chunking,
                allow_degraded_writes=allow_degraded,
            ) as coord:
                await coord.health_check(update_catalog=True)
                manifest = await coord.put_object(
                    resolved_key,
                    raw,
                    erasure=erasure,
                    chunking=spec.chunking,
                    content_type=content_type,
                    metadata=parsed_meta,
                    aad_context=aad,
                    overwrite=overwrite,
                    expected_version=expected_version,
                )
            stats = catalog.get_stats()
            return {
                "object_key": manifest.object_key,
                "version_id": manifest.version_id,
                "epoch": manifest.epoch,
                "size_bytes": manifest.size_bytes,
                "chunk_count": len(manifest.chunks),
                "content_sha256": manifest.content_sha256,
                "dedup_ratio": stats.dedup_ratio,
            }
        finally:
            catalog.close()

    result = _run_checked(lambda: asyncio.run(_run()))
    if json_output:
        _emit_json(result)
        return

    console.print(
        f"Put [cyan]{result['object_key']}[/cyan] "
        f"(v{result['version_id']}, {_format_bytes(int(result['size_bytes']))}, "
        f"{result['chunk_count']} chunks, sha256={str(result['content_sha256'])[:12]}..., "
        f"cluster dedup {float(result['dedup_ratio']):.2f}x)"
    )


@app.command("get")
def get_object(
    ctx: typer.Context,
    object_key: Annotated[str, typer.Argument(help="Object key to retrieve.")],
    dest: Annotated[str | None, typer.Argument(help="Destination file path, or '-' / omitted for stdout.")] = None,
    data_dir: DataDirOption = None,
    version: Annotated[int | None, typer.Option("--version", "-v", min=1, help="Specific version ID to fetch.")] = None,
    include_tombstoned: Annotated[bool, typer.Option("--include-tombstoned", help="Allow reading tombstoned versions.")] = False,
    aad: Annotated[str | None, typer.Option("--aad", help="Verify expected AAD context.")] = None,
    read_repair: Annotated[bool, typer.Option("--read-repair/--no-read-repair", help="Heal degraded shards inline.")] = True,
    relocate: Annotated[bool, typer.Option("--relocate", help="Relocate shards off unreachable nodes during read-repair.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON summary when writing to a file.")] = False,
) -> None:
    """Fetch, RS-recover, verify, and reassemble an object from the cluster."""
    target_dir = _resolve_data_dir(ctx, data_dir)
    to_stdout = dest is None or dest == "-"
    if to_stdout and json_output:
        _fail("--json cannot be used when writing object bytes to stdout")

    async def _run() -> tuple[bytes, dict[str, object]]:
        spec, catalog = _load_runtime(target_dir)
        keyring = load_keyring(target_dir)
        try:
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=spec.erasure,
                chunking=spec.chunking,
                auto_read_repair=read_repair,
                relocate_on_read_repair=relocate,
            ) as coord:
                data, report = await coord.get_object_with_report(
                    object_key,
                    version_id=version,
                    include_tombstoned=include_tombstoned,
                    expected_aad_context=aad,
                    read_repair=read_repair,
                )
            summary = {
                "object_key": object_key,
                "dest": dest or "-",
                "bytes_written": len(data),
                "content_sha256": hashlib.sha256(data).hexdigest(),
                "read_repair": report.model_dump(mode="json"),
            }
            return data, summary
        finally:
            catalog.close()

    data, summary = _run_checked(lambda: asyncio.run(_run()))

    if to_stdout:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
        rr = summary["read_repair"]
        assert isinstance(rr, dict)
        if rr.get("shards_repaired", 0) or rr.get("shards_relocated", 0):
            err_console.print(
                f"Read-repair healed {rr['shards_repaired']} shard(s), "
                f"relocated {rr['shards_relocated']}."
            )
        return

    assert dest is not None
    out_path = Path(dest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)

    if json_output:
        _emit_json(summary)
        return

    rr = summary["read_repair"]
    assert isinstance(rr, dict)
    repaired_note = ""
    if rr.get("shards_repaired", 0) or rr.get("shards_relocated", 0):
        repaired_note = f", read-repaired={rr['shards_repaired']} relocated={rr['shards_relocated']}"
    console.print(
        f"Got [cyan]{object_key}[/cyan] -> [green]{out_path}[/green] "
        f"({_format_bytes(len(data))}, sha256={str(summary['content_sha256'])[:12]}...{repaired_note})"
    )


@app.command("ls")
def list_objects(
    ctx: typer.Context,
    prefix: Annotated[str | None, typer.Argument(help="Optional literal key prefix filter.")] = None,
    data_dir: DataDirOption = None,
    include_tombstoned: Annotated[bool, typer.Option("--all", "-a", help="Include tombstoned objects.")] = False,
    limit: Annotated[int, typer.Option("--limit", min=1, help="Maximum rows to list.")] = 100,
    offset: Annotated[int, typer.Option("--offset", min=0, help="Pagination offset.")] = 0,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """List object manifests tracked in the metadata catalog."""
    target_dir = _resolve_data_dir(ctx, data_dir)

    def _run() -> tuple[list[dict[str, object]], dict[str, object]]:
        _, catalog = _load_runtime(target_dir)
        try:
            items = catalog.list_objects(
                prefix=prefix,
                include_tombstoned=include_tombstoned,
                limit=limit,
                offset=offset,
            )
            stats = catalog.get_stats()
            return [item.model_dump(mode="json") for item in items], stats.model_dump(mode="json")
        finally:
            catalog.close()

    rows, stats = _run_checked(_run)
    if json_output:
        _emit_json(rows)
        return

    if not rows:
        console.print("No objects found.")
        return

    table = Table(title=f"Objects ({len(rows)})")
    table.add_column("Key", style="cyan", no_wrap=True)
    table.add_column("Ver", justify="right")
    table.add_column("Epoch", justify="right")
    table.add_column("Status")
    table.add_column("Size", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("SHA-256")
    for row in rows:
        status_str = str(row["status"])
        styled_status = f"[green]{status_str}[/green]" if status_str == "active" else f"[yellow]{status_str}[/yellow]"
        table.add_row(
            str(row["object_key"]),
            str(row["version_id"]),
            str(row["epoch"]),
            styled_status,
            _format_bytes(int(row["size_bytes"])),
            str(row["chunk_count"]),
            str(row["content_sha256"])[:12] + "...",
        )
    console.print(table)
    console.print(
        f"Logical: {_format_bytes(int(stats['logical_bytes']))} | "
        f"Unique chunks: {stats['unique_chunks']} | "
        f"Dedup ratio: {float(stats['dedup_ratio']):.2f}x"
    )


@app.command("rm")
def remove_object(
    ctx: typer.Context,
    object_key: Annotated[str, typer.Argument(help="Object key to tombstone.")],
    data_dir: DataDirOption = None,
    expected_version: Annotated[int | None, typer.Option("--expected-version", min=1, help="CAS expected active version.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Soft-delete an active object manifest (reclaimed by gc after grace epochs)."""
    target_dir = _resolve_data_dir(ctx, data_dir)

    async def _run() -> dict[str, object]:
        spec, catalog = _load_runtime(target_dir)
        keyring = load_keyring(target_dir)
        try:
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=spec.erasure,
                chunking=spec.chunking,
            ) as coord:
                tombstoned = await coord.delete_object(
                    object_key,
                    expected_version=expected_version,
                )
            return {
                "object_key": tombstoned.object_key,
                "version_id": tombstoned.version_id,
                "status": tombstoned.status.value,
                "deleted_epoch": tombstoned.deleted_epoch,
                "deleted_at": tombstoned.deleted_at,
            }
        finally:
            catalog.close()

    result = _run_checked(lambda: asyncio.run(_run()))
    if json_output:
        _emit_json(result)
        return

    console.print(
        f"Tombstoned [yellow]{result['object_key']}[/yellow] "
        f"(v{result['version_id']}, deleted_epoch={result['deleted_epoch']}). "
        "Run 'parityfs gc' after grace epochs to reclaim shards."
    )


@app.command("scrub")
def scrub_cluster(
    ctx: typer.Context,
    object_key: Annotated[str | None, typer.Argument(help="Optional object key to scrub instead of all chunks.")] = None,
    data_dir: DataDirOption = None,
    stale_seconds: Annotated[float | None, typer.Option("--stale-seconds", min=0.0, help="Only scrub chunks older than N seconds.")] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=0, help="Maximum chunks to scan.")] = None,
    repair: Annotated[bool, typer.Option("--repair/--no-repair", help="Repair corrupt or missing shards.")] = True,
    relocate: Annotated[bool, typer.Option("--relocate/--no-relocate", help="Relocate shards off unreachable nodes.")] = True,
    verify_aead: Annotated[bool, typer.Option("--verify-aead/--no-verify-aead", help="Verify AEAD tags and keyed addresses.")] = True,
    include_tombstoned: Annotated[bool, typer.Option("--include-tombstoned", help="Allow scrubbing a tombstoned object.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Verify shard checksums, detect silent bit-rot, and heal degraded stripes."""
    target_dir = _resolve_data_dir(ctx, data_dir)

    async def _run() -> dict[str, object]:
        spec, catalog = _load_runtime(target_dir)
        keyring = load_keyring(target_dir)
        try:
            async with ClusterCoordinator(
                catalog,
                keyring,
                erasure=spec.erasure,
                chunking=spec.chunking,
            ) as coord:
                await coord.health_check(update_catalog=True)

            async with BitRotScrubber(
                catalog,
                keyring=keyring,
                auto_repair=repair,
                relocate_on_failure=relocate,
                verify_aead=verify_aead,
            ) as scrubber:
                if object_key is not None:
                    report = await scrubber.scrub_object(
                        object_key,
                        include_tombstoned=include_tombstoned,
                        repair=repair,
                        relocate=relocate,
                    )
                else:
                    stale_after = timedelta(seconds=stale_seconds) if stale_seconds is not None else None
                    report = await scrubber.run_once(
                        stale_after=stale_after,
                        limit=limit,
                        repair=repair,
                        relocate=relocate,
                    )
            return report.model_dump(mode="json")
        finally:
            catalog.close()

    report_dict = _run_checked(lambda: asyncio.run(_run()))
    if json_output:
        _emit_json(report_dict)
    else:
        table = Table(title="Bit-Rot Scrub Report")
        table.add_column("Metric", style="cyan")
        table.add_column("Count", justify="right")
        for label, key in (
            ("Chunks scanned", "chunks_scanned"),
            ("Healthy", "chunks_healthy"),
            ("Repaired", "chunks_repaired"),
            ("Degraded", "chunks_degraded"),
            ("Unrecoverable", "chunks_unrecoverable"),
            ("Shards verified", "shards_verified"),
            ("Corrupt found", "corrupt_shards_found"),
            ("Missing found", "missing_shards_found"),
            ("Unreachable found", "unreachable_shards_found"),
            ("Shards repaired", "shards_repaired"),
            ("Shards relocated", "shards_relocated"),
            ("Repair failures", "repair_failures"),
        ):
            table.add_row(label, str(report_dict[key]))
        console.print(table)

    if int(report_dict["chunks_unrecoverable"]) > 0 or int(report_dict["repair_failures"]) > 0:
        raise typer.Exit(code=1)


@app.command("gc")
def run_gc(
    ctx: typer.Context,
    data_dir: DataDirOption = None,
    grace_epochs: Annotated[int, typer.Option("--grace-epochs", "-g", min=0, help="Epochs to retain tombstones before purge.")] = 1,
    before_epoch: Annotated[int | None, typer.Option("--before-epoch", min=1, help="Explicit epoch cutoff.")] = None,
    advance_epoch: Annotated[bool, typer.Option("--advance-epoch", help="Advance catalog epoch before collecting.")] = False,
    max_chunks: Annotated[int | None, typer.Option("--max-chunks", min=1, help="Maximum candidate chunks to mark.")] = None,
    orphans: Annotated[bool, typer.Option("--orphans/--no-orphans", help="Sweep uncatalogued orphan shards on nodes.")] = False,
    orphan_min_age: Annotated[float, typer.Option("--orphan-min-age", min=0.0, help="Minimum age in seconds before orphan deletion.")] = 5.0,
    ignore_unreachable: Annotated[bool, typer.Option("--ignore-unreachable", help="Drop unreachable shards instead of deferring.")] = False,
    mark_only: Annotated[bool, typer.Option("--mark-only", help="Run Phase 1 (Mark) only.")] = False,
    sweep_only: Annotated[bool, typer.Option("--sweep-only", help="Run Phase 2 (Sweep) only.")] = False,
    run_id: Annotated[str | None, typer.Option("--run-id", help="Specific GC run ID for --sweep-only.")] = None,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run two-phase mark-and-sweep garbage collection with tombstone grace epochs."""
    if mark_only and sweep_only:
        _fail("--mark-only and --sweep-only cannot be combined")
    target_dir = _resolve_data_dir(ctx, data_dir)

    async def _run() -> dict[str, object]:
        _, catalog = _load_runtime(target_dir)
        try:
            if advance_epoch and not sweep_only:
                catalog.advance_epoch()

            async with MarkSweepReclaimer(
                catalog,
                grace_epochs=grace_epochs,
                ignore_unreachable_nodes=ignore_unreachable,
            ) as reclaimer:
                if mark_only:
                    res = await reclaimer.mark(
                        before_epoch=before_epoch,
                        grace_epochs=grace_epochs,
                        max_chunks=max_chunks,
                    )
                    return res.model_dump(mode="json")
                if sweep_only:
                    res = await reclaimer.sweep(
                        run_id=run_id,
                        ignore_unreachable_nodes=ignore_unreachable,
                    )
                    return res.model_dump(mode="json")

                report = await reclaimer.collect(
                    before_epoch=before_epoch,
                    grace_epochs=grace_epochs,
                    max_chunks=max_chunks,
                    sweep_orphans=orphans,
                    orphan_min_age_seconds=orphan_min_age,
                    ignore_unreachable_nodes=ignore_unreachable,
                )
                return report.model_dump(mode="json")
        finally:
            catalog.close()

    report_dict = _run_checked(lambda: asyncio.run(_run()))
    if json_output:
        _emit_json(report_dict)
        return

    if mark_only:
        console.print(
            f"GC Mark run [cyan]{report_dict['run_id']}[/cyan]: "
            f"tombstones_purged={report_dict['tombstones_purged']}, "
            f"chunks_marked={report_dict['chunks_marked']}"
        )
        return
    if sweep_only:
        console.print(
            f"GC Sweep: runs_completed={report_dict['runs_completed']}, "
            f"chunks_swept={report_dict['chunks_swept']}, "
            f"shards_deleted={report_dict['shards_deleted']}, "
            f"reclaimed={_format_bytes(int(report_dict['bytes_reclaimed']))}"
        )
        return

    mark_info = report_dict["mark"]
    sweep_info = report_dict["sweep"]
    orphan_info = report_dict.get("orphan_sweep")
    assert isinstance(mark_info, dict) and isinstance(sweep_info, dict)
    console.print(
        f"GC Complete: tombstones_purged={mark_info['tombstones_purged']}, "
        f"chunks_swept={sweep_info['chunks_swept']}, "
        f"shards_deleted={sweep_info['shards_deleted']}, "
        f"reclaimed={_format_bytes(int(sweep_info['bytes_reclaimed']))}"
        + (
            f", orphans_deleted={orphan_info['orphans_deleted']}"
            if isinstance(orphan_info, dict)
            else ""
        )
    )


@app.command("bench")
def run_bench(
    payload_kb: Annotated[int, typer.Option("--payload-kb", min=1, help="Base FastCDC payload size in KiB.")] = 2048,
    rs_kb: Annotated[int, typer.Option("--rs-kb", min=1, help="Reed-Solomon block size in KiB.")] = 256,
    rs_iterations: Annotated[int, typer.Option("--rs-iterations", min=1, help="Iterations per RS profile.")] = 15,
    profile: Annotated[list[str] | None, typer.Option("--profile", "-p", help="RS profile as K:M (repeatable).")] = None,
    seed: Annotated[int, typer.Option("--seed", help="PRNG seed for synthetic payloads.")] = 2026,
    quick: Annotated[bool, typer.Option("--quick", help="Run smaller fast smoke sizes.")] = False,
    json_output: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Measure FastCDC deduplication ratio and Cauchy Reed-Solomon throughput."""
    def _run() -> dict[str, list[dict[str, object]]]:
        parsed_profiles = [parse_rs_profile(p) for p in profile] if profile else None
        report = run_storage_benchmarks(
            payload_kb=payload_kb,
            rs_kb=rs_kb,
            rs_iterations=rs_iterations,
            profiles=parsed_profiles,
            seed=seed,
            quick=quick,
        )
        return report.to_dict()

    payload = _run_checked(_run)
    if json_output:
        _emit_json(payload)
        return

    dedup_table = Table(title="FastCDC vs Fixed-Size Deduplication")
    dedup_table.add_column("Scenario", style="cyan", no_wrap=True)
    dedup_table.add_column("Chunker", no_wrap=True)
    dedup_table.add_column("Logical", justify="right")
    dedup_table.add_column("Physical", justify="right")
    dedup_table.add_column("Ratio", justify="right")
    dedup_table.add_column("Reuse", justify="right")
    dedup_table.add_column("MB/s", justify="right")
    for row in payload["fastcdc_dedup"]:
        dedup_table.add_row(
            str(row["scenario"]),
            str(row["chunker_name"]),
            str(row["logical_bytes"]),
            str(row["physical_bytes"]),
            f"{float(row['dedup_ratio']):.2f}x",
            f"{float(row['reuse_fraction']) * 100:.1f}%",
            f"{float(row['throughput_mb_s']):.2f}",
        )
    console.print(dedup_table)

    rs_table = Table(title="Cauchy Reed-Solomon Throughput (1 MB = 1,000,000 bytes)")
    rs_table.add_column("Profile", style="cyan")
    rs_table.add_column("Block", justify="right")
    rs_table.add_column("Iters", justify="right")
    rs_table.add_column("Encode MB/s", justify="right")
    rs_table.add_column("Decode MB/s", justify="right")
    rs_table.add_column("Rebuild MB/s", justify="right")
    for row in payload["reed_solomon"]:
        rs_table.add_row(
            f"({row['data_shards']},{row['parity_shards']})",
            str(row["block_bytes"]),
            str(row["iterations"]),
            f"{float(row['encode_mb_s']):.2f}",
            f"{float(row['decode_mb_s']):.2f}",
            f"{float(row['reconstruct_mb_s']):.2f}",
        )
    console.print(rs_table)


def main() -> None:
    """CLI entrypoint for ParityFS."""
    app()


if __name__ == "__main__":
    main()
