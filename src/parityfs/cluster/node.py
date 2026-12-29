"""Async FastAPI shard server and local disk shard store."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import re
import socket
import tempfile
import threading
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias

import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from parityfs.exceptions import (
    CapacityExceededError,
    ClusterError,
    ShardConflictError,
    ShardCorruptError,
    ShardNotFoundError,
)
from parityfs.models import (
    HexDigest,
    NodeRecord,
    NodeStatus,
    Sha256Hex,
    UtcDatetime,
    utc_now,
)

BufferLike: TypeAlias = bytes | bytearray | memoryview

_HEX_DIGEST_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _normalize_chunk_id(chunk_id: str) -> str:
    if not isinstance(chunk_id, str) or not _HEX_DIGEST_RE.fullmatch(chunk_id) or len(chunk_id) % 2 != 0:
        raise ClusterError("chunk_id must be an even-length hex string between 32 and 128 chars")
    return chunk_id.lower()


def _validate_shard_index(shard_index: int) -> int:
    if isinstance(shard_index, bool) or not isinstance(shard_index, int) or not (0 <= shard_index < 255):
        raise ClusterError(f"shard_index must be an integer in [0, 254], got {shard_index!r}")
    return shard_index


def _validate_sha256_hex(digest: str) -> str:
    if not isinstance(digest, str) or not _SHA256_HEX_RE.fullmatch(digest):
        raise ShardCorruptError("expected_sha256 must be a 64-character hex string")
    return digest.lower()


def _to_bytes(data: BufferLike) -> bytes:
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    if isinstance(data, memoryview):
        view = data.cast("B") if data.format != "B" else data
        return view.tobytes()
    raise TypeError(f"expected bytes-like payload, got {type(data).__name__}")


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
        os.replace(tmp_path, target)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


class ShardNodeConfig(BaseModel):
    """Configuration for a ParityFS FastAPI shard server."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    data_dir: Path
    host: str = Field(default="127.0.0.1", min_length=1, max_length=255)
    port: int = Field(default=0, ge=0, le=65535)
    zone: str = Field(default="default", min_length=1, max_length=64)
    capacity_bytes: int | None = Field(default=None, ge=0)
    verify_on_read: bool = True


class ShardMetadata(BaseModel):
    """Metadata describing one stored erasure shard on a node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    chunk_id: HexDigest
    shard_index: int = Field(ge=0, lt=255)
    shard_hash: Sha256Hex
    size_bytes: int = Field(ge=0)
    stored_at: UtcDatetime = Field(default_factory=utc_now)


class NodeHealth(BaseModel):
    """Health and storage utilization snapshot reported by a shard node."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    status: NodeStatus
    zone: str = Field(min_length=1, max_length=64)
    shard_count: int = Field(ge=0)
    used_bytes: int = Field(ge=0)
    capacity_bytes: int | None = Field(default=None, ge=0)


class ShardStore:
    """Thread-safe local disk storage engine for erasure-coded shards."""

    def __init__(
        self,
        node_id: str,
        data_dir: str | Path,
        *,
        zone: str = "default",
        capacity_bytes: int | None = None,
        verify_on_read: bool = True,
    ) -> None:
        if not node_id or not node_id.strip():
            raise ClusterError("node_id must be a non-empty string")
        if capacity_bytes is not None and capacity_bytes < 0:
            raise ClusterError("capacity_bytes must be non-negative")

        self.node_id = node_id
        self.data_dir = Path(data_dir)
        self.zone = zone
        self.capacity_bytes = capacity_bytes
        self.verify_on_read = verify_on_read

        self._shards_root = self.data_dir / "shards"
        self._shards_root.mkdir(parents=True, exist_ok=True)
        self._resolved_root = self._shards_root.resolve()
        self._lock = threading.RLock()
        self._shard_count = 0
        self._used_bytes = 0
        self._scan_existing_shards()

    def _scan_existing_shards(self) -> None:
        count = 0
        total_bytes = 0
        for bin_file in self._shards_root.glob("*/*/*.bin"):
            if bin_file.is_file():
                count += 1
                total_bytes += bin_file.stat().st_size
        self._shard_count = count
        self._used_bytes = total_bytes

    def _resolve_shard_dir(self, chunk_id: str) -> Path:
        cid = _normalize_chunk_id(chunk_id)
        target_dir = (self._shards_root / cid[:2] / cid).resolve()
        if not target_dir.is_relative_to(self._resolved_root):
            raise ClusterError("invalid shard path outside storage root")
        return target_dir

    def shard_path(self, chunk_id: str, shard_index: int) -> Path:
        """Return the on-disk path for a shard's binary payload."""
        idx = _validate_shard_index(shard_index)
        return self._resolve_shard_dir(chunk_id) / f"{idx}.bin"

    def meta_path(self, chunk_id: str, shard_index: int) -> Path:
        """Return the on-disk path for a shard's JSON sidecar metadata."""
        idx = _validate_shard_index(shard_index)
        return self._resolve_shard_dir(chunk_id) / f"{idx}.meta.json"

    def put_shard(
        self,
        chunk_id: str,
        shard_index: int,
        data: BufferLike,
        *,
        expected_sha256: str | None = None,
    ) -> ShardMetadata:
        """Persist a shard payload atomically with optional SHA-256 verification."""
        cid = _normalize_chunk_id(chunk_id)
        idx = _validate_shard_index(shard_index)
        raw = _to_bytes(data)
        actual_hash = hashlib.sha256(raw).hexdigest()

        if expected_sha256 is not None:
            expected_norm = _validate_sha256_hex(expected_sha256)
            if actual_hash != expected_norm:
                raise ShardCorruptError(
                    f"shard ({cid}, {idx}) checksum mismatch: expected {expected_norm}, got {actual_hash}"
                )

        bin_file = self.shard_path(cid, idx)
        meta_file = self.meta_path(cid, idx)

        with self._lock:
            existed = bin_file.exists()
            prev_size = bin_file.stat().st_size if existed else 0
            next_used = self._used_bytes - prev_size + len(raw)
            if self.capacity_bytes is not None and next_used > self.capacity_bytes:
                raise CapacityExceededError(
                    f"node {self.node_id!r} capacity {self.capacity_bytes} exceeded "
                    f"(requested used_bytes={next_used})"
                )

            meta = ShardMetadata(
                node_id=self.node_id,
                chunk_id=cid,
                shard_index=idx,
                shard_hash=actual_hash,
                size_bytes=len(raw),
                stored_at=utc_now(),
            )
            _atomic_write_bytes(bin_file, raw)
            _atomic_write_bytes(meta_file, meta.model_dump_json().encode("utf-8"))
            self._used_bytes = next_used
            if not existed:
                self._shard_count += 1
            return meta

    def get_shard(self, chunk_id: str, shard_index: int) -> tuple[bytes, ShardMetadata]:
        """Read a shard payload from disk and verify against its stored metadata."""
        cid = _normalize_chunk_id(chunk_id)
        idx = _validate_shard_index(shard_index)
        bin_file = self.shard_path(cid, idx)
        meta_file = self.meta_path(cid, idx)

        with self._lock:
            if not bin_file.is_file():
                raise ShardNotFoundError(f"shard ({cid}, {idx}) not found on {self.node_id!r}")
            raw = bin_file.read_bytes()
            actual_hash = hashlib.sha256(raw).hexdigest()

            if meta_file.is_file():
                meta = self._read_meta_file(meta_file, cid, idx)
                if self.verify_on_read and (
                    actual_hash != meta.shard_hash or len(raw) != meta.size_bytes
                ):
                    raise ShardCorruptError(
                        f"on-disk bit-rot detected for shard ({cid}, {idx}) on {self.node_id!r}"
                    )
            else:
                mtime = datetime.fromtimestamp(bin_file.stat().st_mtime, tz=timezone.utc)
                meta = ShardMetadata(
                    node_id=self.node_id,
                    chunk_id=cid,
                    shard_index=idx,
                    shard_hash=actual_hash,
                    size_bytes=len(raw),
                    stored_at=mtime,
                )
            return raw, meta

    def stat_shard(self, chunk_id: str, shard_index: int) -> ShardMetadata:
        """Return metadata for a stored shard without returning payload bytes."""
        cid = _normalize_chunk_id(chunk_id)
        idx = _validate_shard_index(shard_index)
        bin_file = self.shard_path(cid, idx)
        meta_file = self.meta_path(cid, idx)

        with self._lock:
            if not bin_file.is_file():
                raise ShardNotFoundError(f"shard ({cid}, {idx}) not found on {self.node_id!r}")
            if meta_file.is_file():
                return self._read_meta_file(meta_file, cid, idx)
            raw = bin_file.read_bytes()
            mtime = datetime.fromtimestamp(bin_file.stat().st_mtime, tz=timezone.utc)
            return ShardMetadata(
                node_id=self.node_id,
                chunk_id=cid,
                shard_index=idx,
                shard_hash=hashlib.sha256(raw).hexdigest(),
                size_bytes=len(raw),
                stored_at=mtime,
            )

    def delete_shard(
        self,
        chunk_id: str,
        shard_index: int,
        *,
        expected_sha256: str | None = None,
    ) -> bool:
        """Delete a stored shard and prune empty parent directories."""
        cid = _normalize_chunk_id(chunk_id)
        idx = _validate_shard_index(shard_index)
        expected_norm = (
            _validate_sha256_hex(expected_sha256) if expected_sha256 is not None else None
        )
        bin_file = self.shard_path(cid, idx)
        meta_file = self.meta_path(cid, idx)

        with self._lock:
            existed = bin_file.is_file()
            prev_size = bin_file.stat().st_size if existed else 0
            has_meta = meta_file.is_file()
            if not existed and not has_meta:
                return False

            if expected_norm is not None:
                recorded_hash: str | None = None
                if has_meta:
                    with contextlib.suppress(ShardCorruptError):
                        recorded_hash = self._read_meta_file(meta_file, cid, idx).shard_hash
                if recorded_hash is None and existed:
                    recorded_hash = hashlib.sha256(bin_file.read_bytes()).hexdigest()
                if recorded_hash is not None and recorded_hash != expected_norm:
                    raise ShardConflictError(
                        f"shard ({cid}, {idx}) hash mismatch: expected {expected_norm}, "
                        f"found {recorded_hash}"
                    )

            bin_file.unlink(missing_ok=True)
            meta_file.unlink(missing_ok=True)
            self._prune_empty_dirs(bin_file.parent)

            if existed:
                self._shard_count = max(0, self._shard_count - 1)
                self._used_bytes = max(0, self._used_bytes - prev_size)
            return existed

    def list_shards(self) -> list[ShardMetadata]:
        """List metadata for all shards currently stored on this node."""
        with self._lock:
            items: list[ShardMetadata] = []
            for bin_file in sorted(self._shards_root.glob("*/*/*.bin")):
                if not bin_file.is_file():
                    continue
                try:
                    cid = _normalize_chunk_id(bin_file.parent.name)
                    idx = _validate_shard_index(int(bin_file.stem))
                except (ClusterError, ValueError):
                    continue
                meta_file = bin_file.with_suffix(".meta.json")
                if meta_file.is_file():
                    try:
                        items.append(self._read_meta_file(meta_file, cid, idx))
                        continue
                    except ShardCorruptError:
                        pass
                raw = bin_file.read_bytes()
                mtime = datetime.fromtimestamp(bin_file.stat().st_mtime, tz=timezone.utc)
                items.append(
                    ShardMetadata(
                        node_id=self.node_id,
                        chunk_id=cid,
                        shard_index=idx,
                        shard_hash=hashlib.sha256(raw).hexdigest(),
                        size_bytes=len(raw),
                        stored_at=mtime,
                    )
                )
            return items

    def health(self, status: NodeStatus = NodeStatus.ONLINE) -> NodeHealth:
        """Return a snapshot of node health and byte utilization."""
        with self._lock:
            return NodeHealth(
                node_id=self.node_id,
                status=status,
                zone=self.zone,
                shard_count=self._shard_count,
                used_bytes=self._used_bytes,
                capacity_bytes=self.capacity_bytes,
            )

    def _read_meta_file(self, meta_file: Path, chunk_id: str, shard_index: int) -> ShardMetadata:
        try:
            meta = ShardMetadata.model_validate_json(meta_file.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            raise ShardCorruptError(
                f"corrupt metadata sidecar for shard ({chunk_id}, {shard_index}): {exc}"
            ) from exc
        if meta.chunk_id != chunk_id or meta.shard_index != shard_index:
            raise ShardCorruptError(
                f"metadata sidecar mismatch for shard ({chunk_id}, {shard_index})"
            )
        return meta

    def _prune_empty_dirs(self, chunk_dir: Path) -> None:
        prefix_dir = chunk_dir.parent
        for directory in (chunk_dir, prefix_dir):
            if directory == self._shards_root:
                break
            try:
                directory.rmdir()
            except OSError:
                break


def _raise_http_for_cluster_error(exc: ClusterError) -> None:
    if isinstance(exc, ShardNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, ShardConflictError):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, CapacityExceededError):
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    if isinstance(exc, ShardCorruptError):
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    raise HTTPException(status_code=422, detail=str(exc)) from exc


def create_node_app(
    store: ShardStore,
    *,
    status_provider: Callable[[], NodeStatus] | None = None,
) -> FastAPI:
    """Create the FastAPI shard server application backed by a ShardStore."""
    app = FastAPI(title=f"ParityFS Shard Node ({store.node_id})", version="0.1.0")
    app.state.store = store

    def _current_status() -> NodeStatus:
        return status_provider() if status_provider is not None else NodeStatus.ONLINE

    def _require_available() -> None:
        if _current_status() == NodeStatus.OFFLINE:
            raise HTTPException(status_code=503, detail=f"node {store.node_id!r} is offline")

    @app.get("/health", response_model=NodeHealth)
    async def get_health() -> Response:
        status = _current_status()
        snapshot = await asyncio.to_thread(store.health, status)
        code = 503 if status == NodeStatus.OFFLINE else 200
        return JSONResponse(status_code=code, content=snapshot.model_dump(mode="json"))

    @app.get("/shards", response_model=list[ShardMetadata])
    async def list_shards() -> list[ShardMetadata]:
        _require_available()
        return await asyncio.to_thread(store.list_shards)

    @app.put("/shards/{chunk_id}/{shard_index}", response_model=ShardMetadata)
    async def put_shard(chunk_id: str, shard_index: int, request: Request) -> ShardMetadata:
        _require_available()
        body = await request.body()
        expected_sha256 = request.headers.get("x-shard-sha256")
        try:
            return await asyncio.to_thread(
                store.put_shard,
                chunk_id,
                shard_index,
                body,
                expected_sha256=expected_sha256,
            )
        except ShardCorruptError as exc:
            # Expected checksum header mismatch on PUT is a client validation error (422).
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ClusterError as exc:
            _raise_http_for_cluster_error(exc)

    @app.get("/shards/{chunk_id}/{shard_index}")
    async def get_shard(chunk_id: str, shard_index: int) -> Response:
        _require_available()
        try:
            raw, meta = await asyncio.to_thread(store.get_shard, chunk_id, shard_index)
        except ClusterError as exc:
            _raise_http_for_cluster_error(exc)
        return Response(
            content=raw,
            media_type="application/octet-stream",
            headers={
                "X-Shard-Sha256": meta.shard_hash,
                "X-Shard-Size": str(meta.size_bytes),
                "X-Node-Id": store.node_id,
            },
        )

    @app.head("/shards/{chunk_id}/{shard_index}")
    async def head_shard(chunk_id: str, shard_index: int) -> Response:
        _require_available()
        try:
            meta = await asyncio.to_thread(store.stat_shard, chunk_id, shard_index)
        except ClusterError as exc:
            _raise_http_for_cluster_error(exc)
        return Response(
            status_code=200,
            media_type="application/octet-stream",
            headers={
                "Content-Length": str(meta.size_bytes),
                "X-Shard-Sha256": meta.shard_hash,
                "X-Shard-Size": str(meta.size_bytes),
                "X-Node-Id": store.node_id,
            },
        )

    @app.delete("/shards/{chunk_id}/{shard_index}")
    async def delete_shard(
        chunk_id: str,
        shard_index: int,
        request: Request,
        expected_sha256: str | None = None,
    ) -> dict[str, object]:
        _require_available()
        expected = expected_sha256 or request.headers.get("x-shard-sha256")
        try:
            cid = _normalize_chunk_id(chunk_id)
            deleted = await asyncio.to_thread(
                store.delete_shard,
                cid,
                shard_index,
                expected_sha256=expected,
            )
        except ShardCorruptError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ClusterError as exc:
            _raise_http_for_cluster_error(exc)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"shard ({cid}, {shard_index}) not found")
        return {"deleted": True, "chunk_id": cid, "shard_index": shard_index}

    return app


class _EmbeddedUvicornServer(uvicorn.Server):
    """Uvicorn server that avoids overwriting process-wide signal handlers."""

    @contextlib.contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


class ShardNodeServer:
    """Async lifecycle manager running a FastAPI shard node on Uvicorn."""

    def __init__(self, config: ShardNodeConfig) -> None:
        self.config = config
        self.store = ShardStore(
            node_id=config.node_id,
            data_dir=config.data_dir,
            zone=config.zone,
            capacity_bytes=config.capacity_bytes,
            verify_on_read=config.verify_on_read,
        )
        self._status = NodeStatus.ONLINE
        self.app = create_node_app(self.store, status_provider=lambda: self._status)
        self._bound_port: int | None = config.port if config.port > 0 else None
        self._socket: socket.socket | None = None
        self._server: _EmbeddedUvicornServer | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def node_id(self) -> str:
        """Identifier of this storage node."""
        return self.config.node_id

    @property
    def port(self) -> int:
        """Bound TCP port (0 if not started with a fixed port)."""
        return self._bound_port or 0

    @property
    def endpoint(self) -> str:
        """Base HTTP URL for this node."""
        host = self.config.host
        formatted_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
        return f"http://{formatted_host}:{self.port}"

    @property
    def is_running(self) -> bool:
        """True while the Uvicorn task is running."""
        return self._task is not None and not self._task.done()

    def set_status(self, status: NodeStatus) -> None:
        """Update the reported operational status without stopping the socket."""
        self._status = status

    def to_node_record(self, status: NodeStatus | None = None) -> NodeRecord:
        """Build a NodeRecord suitable for registering in MetadataCatalog."""
        health = self.store.health(status or self._status)
        return NodeRecord(
            node_id=self.config.node_id,
            endpoint=self.endpoint,
            status=health.status,
            zone=self.config.zone,
            capacity_bytes=self.config.capacity_bytes,
            used_bytes=health.used_bytes,
        )

    async def __aenter__(self) -> ShardNodeServer:
        return await self.start()

    async def __aexit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        await self.stop()

    async def start(self) -> ShardNodeServer:
        """Bind the TCP socket and start serving HTTP shard requests."""
        if self.is_running:
            return self

        target_port = self._bound_port if self._bound_port is not None else self.config.port
        family = socket.AF_INET6 if ":" in self.config.host else socket.AF_INET
        sock = socket.socket(family=family, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((self.config.host, target_port))
            sock.listen(128)
            sock.setblocking(False)
            self._bound_port = int(sock.getsockname()[1])
        except Exception:
            sock.close()
            raise

        uvi_config = uvicorn.Config(
            self.app,
            host=self.config.host,
            port=self._bound_port,
            log_level="warning",
            access_log=False,
            timeout_graceful_shutdown=2,
        )
        server = _EmbeddedUvicornServer(uvi_config)
        task = asyncio.create_task(server.serve(sockets=[sock]))

        self._socket = sock
        self._server = server
        self._task = task

        while not server.started:
            if task.done():
                self._cleanup_handles()
                await task
                raise ClusterError(f"shard node {self.node_id!r} exited before startup completed")
            await asyncio.sleep(0.01)

        return self

    async def stop(self) -> None:
        """Gracefully stop the Uvicorn server and release its socket."""
        server = self._server
        task = self._task
        if server is not None:
            server.should_exit = True
        if task is not None:
            try:
                await task
            finally:
                self._cleanup_handles()
        else:
            self._cleanup_handles()

    def _cleanup_handles(self) -> None:
        if self._socket is not None:
            with contextlib.suppress(OSError):
                self._socket.close()
        self._socket = None
        self._server = None
        self._task = None
