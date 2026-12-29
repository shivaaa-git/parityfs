"""SQLite WAL metadata catalog for ParityFS manifests, chunks, shards, and nodes."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from parityfs.exceptions import (
    CatalogError,
    ChunkConflictError,
    MissingChunkMetadataError,
    NodeNotFoundError,
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    VersionConflictError,
)
from parityfs.models import (
    CatalogStats,
    ChunkDescriptor,
    ChunkingConfig,
    EncryptionEnvelopeMeta,
    ErasureConfig,
    GCCandidateRecord,
    GCCandidateShard,
    GCCandidateState,
    GCRunPhase,
    GCRunRecord,
    ManifestChunkEntry,
    ManifestInspection,
    NodeRecord,
    NodeStatus,
    ObjectManifest,
    ObjectStatus,
    ObjectSummary,
    ShardPlacement,
    ShardStatus,
    normalize_utc,
    utc_now,
)

SCHEMA_VERSION = 2

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS catalog_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS nodes (
        node_id TEXT PRIMARY KEY,
        endpoint TEXT NOT NULL,
        status TEXT NOT NULL,
        zone TEXT NOT NULL,
        capacity_bytes INTEGER,
        used_bytes INTEGER NOT NULL DEFAULT 0 CHECK (used_bytes >= 0),
        last_heartbeat_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        chunk_id TEXT PRIMARY KEY,
        raw_size INTEGER NOT NULL CHECK (raw_size > 0),
        stored_size INTEGER NOT NULL CHECK (stored_size > 0),
        data_shards INTEGER NOT NULL CHECK (data_shards >= 1),
        parity_shards INTEGER NOT NULL CHECK (parity_shards >= 0),
        matrix_type TEXT NOT NULL,
        encryption_json TEXT,
        ref_count INTEGER NOT NULL DEFAULT 0 CHECK (ref_count >= 0),
        created_at TEXT NOT NULL,
        last_scrubbed_at TEXT,
        gc_state TEXT NOT NULL DEFAULT 'live' CHECK (gc_state IN ('live', 'sweeping')),
        gc_run_id TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS shard_placements (
        chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
        shard_index INTEGER NOT NULL CHECK (shard_index >= 0),
        is_parity INTEGER NOT NULL CHECK (is_parity IN (0, 1)),
        node_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE RESTRICT,
        shard_hash TEXT NOT NULL,
        size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
        status TEXT NOT NULL,
        verified_at TEXT,
        PRIMARY KEY (chunk_id, shard_index)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS manifests (
        object_key TEXT NOT NULL,
        version_id INTEGER NOT NULL CHECK (version_id >= 1),
        manifest_version INTEGER NOT NULL CHECK (manifest_version >= 1),
        epoch INTEGER NOT NULL CHECK (epoch >= 1),
        status TEXT NOT NULL,
        is_latest INTEGER NOT NULL CHECK (is_latest IN (0, 1)),
        size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
        content_sha256 TEXT NOT NULL,
        content_type TEXT NOT NULL,
        erasure_json TEXT NOT NULL,
        chunking_json TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        deleted_at TEXT,
        deleted_epoch INTEGER,
        PRIMARY KEY (object_key, version_id)
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_manifests_latest
        ON manifests (object_key)
        WHERE is_latest = 1
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_manifests_status_epoch
        ON manifests (status, deleted_epoch)
    """,
    """
    CREATE TABLE IF NOT EXISTS manifest_chunks (
        object_key TEXT NOT NULL,
        version_id INTEGER NOT NULL,
        seq_index INTEGER NOT NULL CHECK (seq_index >= 0),
        chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE RESTRICT,
        offset_bytes INTEGER NOT NULL CHECK (offset_bytes >= 0),
        length_bytes INTEGER NOT NULL CHECK (length_bytes > 0),
        raw_digest TEXT,
        PRIMARY KEY (object_key, version_id, seq_index),
        FOREIGN KEY (object_key, version_id)
            REFERENCES manifests(object_key, version_id)
            ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_manifest_chunks_chunk_id
        ON manifest_chunks (chunk_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_shard_placements_node_id
        ON shard_placements (node_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS gc_runs (
        run_id TEXT PRIMARY KEY,
        phase TEXT NOT NULL CHECK (phase IN ('marking', 'sweeping', 'completed')),
        cutoff_epoch INTEGER NOT NULL CHECK (cutoff_epoch >= 1),
        grace_epochs INTEGER NOT NULL CHECK (grace_epochs >= 0),
        started_at TEXT NOT NULL,
        mark_completed_at TEXT,
        completed_at TEXT,
        tombstones_purged INTEGER NOT NULL DEFAULT 0,
        chunks_marked INTEGER NOT NULL DEFAULT 0,
        chunks_swept INTEGER NOT NULL DEFAULT 0,
        chunks_superseded INTEGER NOT NULL DEFAULT 0,
        shards_deleted INTEGER NOT NULL DEFAULT 0,
        bytes_reclaimed INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS gc_candidates (
        run_id TEXT NOT NULL REFERENCES gc_runs(run_id) ON DELETE CASCADE,
        chunk_id TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('marked', 'shards_deleted', 'reclaimed', 'superseded')),
        shards_json TEXT NOT NULL,
        shards_deleted INTEGER NOT NULL DEFAULT 0,
        bytes_reclaimed INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (run_id, chunk_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_gc_candidates_chunk_id
        ON gc_candidates (chunk_id)
    """,
)


def _format_dt(dt: datetime) -> str:
    return normalize_utc(dt).isoformat()


def _parse_dt(raw: str) -> datetime:
    return normalize_utc(datetime.fromisoformat(raw))


class MetadataCatalog:
    """Thread-safe SQLite WAL metadata catalog for objects, chunks, and shards."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        busy_timeout_ms: int = 5000,
        synchronous: Literal["NORMAL", "FULL"] = "NORMAL",
    ) -> None:
        self._raw_path = str(db_path)
        self._is_memory = self._raw_path == ":memory:"
        self._db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        self._busy_timeout_ms = busy_timeout_ms
        self._synchronous = synchronous
        self._lock = threading.RLock()

        if not self._is_memory:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = self._open_connection()
        self._journal_mode = self._configure_pragmas()
        self._initialize_schema()

    def __enter__(self) -> MetadataCatalog:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    @property
    def db_path(self) -> Path:
        """Filesystem path (or ':memory:') backing this catalog."""
        return self._db_path

    @property
    def journal_mode(self) -> str:
        """Active SQLite journal mode (expected 'wal' for file-backed catalogs)."""
        return self._journal_mode

    @property
    def schema_version(self) -> int:
        """Latest applied catalog schema version."""
        with self._lock:
            row = self._conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._raw_path,
            isolation_level=None,
            check_same_thread=False,
            timeout=self._busy_timeout_ms / 1000.0,
        )
        conn.row_factory = sqlite3.Row
        return conn

    def _configure_pragmas(self) -> str:
        with self._lock:
            self._conn.execute(f"PRAGMA busy_timeout = {int(self._busy_timeout_ms)}")
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute(f"PRAGMA synchronous = {self._synchronous}")
            self._conn.execute("PRAGMA temp_store = MEMORY")
            row = self._conn.execute("PRAGMA journal_mode = WAL").fetchone()
            mode = str(row[0]).lower() if row is not None else ""
            if not self._is_memory and mode != "wal":
                raise CatalogError(f"failed to enable SQLite WAL mode (got {mode!r})")
            return mode

    def _initialize_schema(self) -> None:
        with self._write_tx() as conn:
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
            }
            if "gc_state" not in cols:
                conn.execute(
                    "ALTER TABLE chunks ADD COLUMN gc_state TEXT NOT NULL DEFAULT 'live' "
                    "CHECK (gc_state IN ('live', 'sweeping'))"
                )
            if "gc_run_id" not in cols:
                conn.execute("ALTER TABLE chunks ADD COLUMN gc_run_id TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_gc_state ON chunks (gc_state, ref_count)"
            )
            existing = conn.execute(
                "SELECT 1 FROM schema_migrations WHERE version = ?",
                (SCHEMA_VERSION,),
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (SCHEMA_VERSION, _format_dt(utc_now())),
                )
            conn.execute(
                "INSERT OR IGNORE INTO catalog_meta (key, value) VALUES ('current_epoch', '1')"
            )

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except Exception:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT")

    @contextmanager
    def _read_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                yield self._conn
            finally:
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT")

    def _bump_epoch_in_tx(self, conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT value FROM catalog_meta WHERE key = 'current_epoch'"
        ).fetchone()
        next_epoch = (int(row["value"]) if row is not None else 0) + 1
        conn.execute(
            "INSERT OR REPLACE INTO catalog_meta (key, value) VALUES ('current_epoch', ?)",
            (str(next_epoch),),
        )
        return next_epoch

    def current_epoch(self) -> int:
        """Return the current monotonic catalog epoch."""
        with self._read_tx() as conn:
            row = conn.execute(
                "SELECT value FROM catalog_meta WHERE key = 'current_epoch'"
            ).fetchone()
            return int(row["value"]) if row is not None else 1

    def advance_epoch(self) -> int:
        """Atomically advance and return the catalog epoch."""
        with self._write_tx() as conn:
            return self._bump_epoch_in_tx(conn)

    def register_node(self, node: NodeRecord) -> NodeRecord:
        """Register or update a shard storage node."""
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO nodes (
                    node_id, endpoint, status, zone, capacity_bytes, used_bytes, last_heartbeat_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(node_id) DO UPDATE SET
                    endpoint = excluded.endpoint,
                    status = excluded.status,
                    zone = excluded.zone,
                    capacity_bytes = excluded.capacity_bytes,
                    used_bytes = excluded.used_bytes,
                    last_heartbeat_at = excluded.last_heartbeat_at
                """,
                (
                    node.node_id,
                    node.endpoint,
                    node.status.value,
                    node.zone,
                    node.capacity_bytes,
                    node.used_bytes,
                    _format_dt(node.last_heartbeat_at),
                ),
            )
        return node

    def get_node(self, node_id: str) -> NodeRecord:
        """Fetch a registered storage node by ID."""
        with self._read_tx() as conn:
            row = conn.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            if row is None:
                raise NodeNotFoundError(f"node {node_id!r} is not registered")
            return self._row_to_node(row)

    def list_nodes(self, status: NodeStatus | None = None) -> list[NodeRecord]:
        """List registered storage nodes, optionally filtered by status."""
        with self._read_tx() as conn:
            if status is None:
                rows = conn.execute("SELECT * FROM nodes ORDER BY node_id ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM nodes WHERE status = ? ORDER BY node_id ASC",
                    (status.value,),
                ).fetchall()
            return [self._row_to_node(row) for row in rows]

    def update_node_status(
        self,
        node_id: str,
        status: NodeStatus,
        *,
        used_bytes: int | None = None,
        heartbeat_at: datetime | None = None,
    ) -> NodeRecord:
        """Update operational status, heartbeat, and optional usage for a node."""
        now = normalize_utc(heartbeat_at) if heartbeat_at is not None else utc_now()
        with self._write_tx() as conn:
            row = conn.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            if row is None:
                raise NodeNotFoundError(f"node {node_id!r} is not registered")
            next_used = int(row["used_bytes"]) if used_bytes is None else used_bytes
            if next_used < 0:
                raise CatalogError("used_bytes must be non-negative")
            conn.execute(
                """
                UPDATE nodes
                SET status = ?, used_bytes = ?, last_heartbeat_at = ?
                WHERE node_id = ?
                """,
                (status.value, next_used, _format_dt(now), node_id),
            )
            updated = conn.execute("SELECT * FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
            assert updated is not None
            return self._row_to_node(updated)

    def put_manifest(
        self,
        manifest: ObjectManifest,
        chunks: Sequence[ChunkDescriptor] = (),
        *,
        overwrite: bool = False,
        expected_version: int | None = None,
    ) -> ObjectManifest:
        """Atomically persist an object manifest and deduplicate its chunks."""
        provided_chunks = {chunk.chunk_id: chunk for chunk in chunks}
        now = utc_now()

        with self._write_tx() as conn:
            latest_row = conn.execute(
                "SELECT version_id, status FROM manifests WHERE object_key = ? AND is_latest = 1",
                (manifest.object_key,),
            ).fetchone()
            self._check_write_preconditions(
                manifest.object_key,
                latest_row,
                overwrite=overwrite,
                expected_version=expected_version,
            )

            self._ensure_chunks_registered(conn, manifest, provided_chunks)

            max_ver_row = conn.execute(
                "SELECT COALESCE(MAX(version_id), 0) AS max_ver FROM manifests WHERE object_key = ?",
                (manifest.object_key,),
            ).fetchone()
            next_version = int(max_ver_row["max_ver"]) + 1 if max_ver_row is not None else 1
            new_epoch = self._bump_epoch_in_tx(conn)

            if latest_row is not None:
                if latest_row["status"] == ObjectStatus.ACTIVE.value:
                    conn.execute(
                        """
                        UPDATE manifests
                        SET is_latest = 0, status = ?, deleted_at = ?, deleted_epoch = ?
                        WHERE object_key = ? AND is_latest = 1
                        """,
                        (
                            ObjectStatus.TOMBSTONED.value,
                            _format_dt(now),
                            new_epoch,
                            manifest.object_key,
                        ),
                    )
                else:
                    conn.execute(
                        "UPDATE manifests SET is_latest = 0 WHERE object_key = ? AND is_latest = 1",
                        (manifest.object_key,),
                    )

            committed = manifest.model_copy(
                update={
                    "version_id": next_version,
                    "epoch": new_epoch,
                    "status": ObjectStatus.ACTIVE,
                    "created_at": now,
                    "deleted_at": None,
                    "deleted_epoch": None,
                }
            )
            self._insert_manifest_rows(conn, committed)
            return committed

    def _check_write_preconditions(
        self,
        object_key: str,
        latest_row: sqlite3.Row | None,
        *,
        overwrite: bool,
        expected_version: int | None,
    ) -> None:
        is_active = latest_row is not None and latest_row["status"] == ObjectStatus.ACTIVE.value
        active_version = int(latest_row["version_id"]) if is_active else 0

        if expected_version is not None:
            if active_version != expected_version:
                raise VersionConflictError(
                    f"expected active version {expected_version} for {object_key!r}, "
                    f"found {active_version}"
                )
            return

        if is_active and not overwrite:
            raise ObjectAlreadyExistsError(
                f"active object {object_key!r} already exists at version {active_version}"
            )

    def _ensure_chunks_registered(
        self,
        conn: sqlite3.Connection,
        manifest: ObjectManifest,
        provided_chunks: dict[str, ChunkDescriptor],
    ) -> None:
        for descriptor in provided_chunks.values():
            self._upsert_chunk_in_tx(conn, descriptor)

        for entry in manifest.chunks:
            row = conn.execute(
                "SELECT raw_size, data_shards, parity_shards, matrix_type FROM chunks WHERE chunk_id = ?",
                (entry.chunk_id,),
            ).fetchone()
            if row is None:
                raise MissingChunkMetadataError(
                    f"chunk {entry.chunk_id} referenced by {manifest.object_key!r} is missing"
                )
            if int(row["raw_size"]) != entry.length:
                raise ChunkConflictError(
                    f"chunk {entry.chunk_id} length {entry.length} does not match catalog raw_size "
                    f"{row['raw_size']}"
                )
            if (
                int(row["data_shards"]) != manifest.erasure.data_shards
                or int(row["parity_shards"]) != manifest.erasure.parity_shards
                or str(row["matrix_type"]) != manifest.erasure.matrix_type
            ):
                raise ChunkConflictError(
                    f"chunk {entry.chunk_id} erasure policy does not match manifest policy"
                )

    def _upsert_chunk_in_tx(self, conn: sqlite3.Connection, descriptor: ChunkDescriptor) -> None:
        existing = conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?",
            (descriptor.chunk_id,),
        ).fetchone()

        if existing is None:
            conn.execute(
                """
                INSERT INTO chunks (
                    chunk_id, raw_size, stored_size, data_shards, parity_shards,
                    matrix_type, encryption_json, ref_count, created_at, last_scrubbed_at,
                    gc_state, gc_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, 'live', NULL)
                """,
                (
                    descriptor.chunk_id,
                    descriptor.raw_size,
                    descriptor.stored_size,
                    descriptor.erasure.data_shards,
                    descriptor.erasure.parity_shards,
                    descriptor.erasure.matrix_type,
                    descriptor.encryption.model_dump_json() if descriptor.encryption else None,
                    _format_dt(descriptor.created_at),
                    _format_dt(descriptor.last_scrubbed_at) if descriptor.last_scrubbed_at else None,
                ),
            )
        elif str(existing["gc_state"]) == "sweeping" and int(existing["ref_count"]) == 0:
            conn.execute(
                "DELETE FROM shard_placements WHERE chunk_id = ?",
                (descriptor.chunk_id,),
            )
            conn.execute(
                """
                UPDATE chunks
                SET raw_size = ?, stored_size = ?, data_shards = ?, parity_shards = ?,
                    matrix_type = ?, encryption_json = ?, created_at = ?,
                    last_scrubbed_at = ?, gc_state = 'live', gc_run_id = NULL
                WHERE chunk_id = ?
                """,
                (
                    descriptor.raw_size,
                    descriptor.stored_size,
                    descriptor.erasure.data_shards,
                    descriptor.erasure.parity_shards,
                    descriptor.erasure.matrix_type,
                    descriptor.encryption.model_dump_json() if descriptor.encryption else None,
                    _format_dt(descriptor.created_at),
                    _format_dt(descriptor.last_scrubbed_at) if descriptor.last_scrubbed_at else None,
                    descriptor.chunk_id,
                ),
            )
        else:
            self._validate_existing_chunk_match(existing, descriptor)

        self._insert_shard_placements(conn, descriptor.chunk_id, descriptor.shards)

    def _validate_existing_chunk_match(
        self, existing: sqlite3.Row, descriptor: ChunkDescriptor
    ) -> None:
        existing_encryption = (
            EncryptionEnvelopeMeta.model_validate_json(str(existing["encryption_json"]))
            if existing["encryption_json"] is not None
            else None
        )
        if (
            int(existing["raw_size"]) != descriptor.raw_size
            or int(existing["stored_size"]) != descriptor.stored_size
            or int(existing["data_shards"]) != descriptor.erasure.data_shards
            or int(existing["parity_shards"]) != descriptor.erasure.parity_shards
            or str(existing["matrix_type"]) != descriptor.erasure.matrix_type
            or existing_encryption != descriptor.encryption
        ):
            raise ChunkConflictError(
                f"chunk {descriptor.chunk_id} conflicts with existing catalog metadata"
            )

    def _insert_shard_placements(
        self,
        conn: sqlite3.Connection,
        chunk_id: str,
        shards: Sequence[ShardPlacement],
    ) -> None:
        for shard in shards:
            node_row = conn.execute(
                "SELECT 1 FROM nodes WHERE node_id = ?",
                (shard.node_id,),
            ).fetchone()
            if node_row is None:
                raise NodeNotFoundError(
                    f"shard {shard.shard_index} of chunk {chunk_id} references unregistered "
                    f"node {shard.node_id!r}"
                )

            existing = conn.execute(
                """
                SELECT node_id, shard_hash, size_bytes
                FROM shard_placements
                WHERE chunk_id = ? AND shard_index = ?
                """,
                (chunk_id, shard.shard_index),
            ).fetchone()
            if existing is not None:
                if (
                    existing["node_id"] != shard.node_id
                    or existing["shard_hash"] != shard.shard_hash
                    or int(existing["size_bytes"]) != shard.size_bytes
                ):
                    raise ChunkConflictError(
                        f"conflicting placement for chunk {chunk_id} shard {shard.shard_index}"
                    )
                continue

            conn.execute(
                """
                INSERT INTO shard_placements (
                    chunk_id, shard_index, is_parity, node_id, shard_hash,
                    size_bytes, status, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    shard.shard_index,
                    1 if shard.is_parity else 0,
                    shard.node_id,
                    shard.shard_hash,
                    shard.size_bytes,
                    shard.status.value,
                    _format_dt(shard.verified_at) if shard.verified_at else None,
                ),
            )

    def _insert_manifest_rows(self, conn: sqlite3.Connection, manifest: ObjectManifest) -> None:
        conn.execute(
            """
            INSERT INTO manifests (
                object_key, version_id, manifest_version, epoch, status, is_latest,
                size_bytes, content_sha256, content_type, erasure_json, chunking_json,
                metadata_json, created_at, deleted_at, deleted_epoch
            ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)
            """,
            (
                manifest.object_key,
                manifest.version_id,
                manifest.manifest_version,
                manifest.epoch,
                manifest.status.value,
                manifest.size_bytes,
                manifest.content_sha256,
                manifest.content_type,
                manifest.erasure.model_dump_json(),
                manifest.chunking.model_dump_json(),
                json.dumps(manifest.metadata, sort_keys=True),
                _format_dt(manifest.created_at),
            ),
        )

        for entry in manifest.chunks:
            conn.execute(
                """
                INSERT INTO manifest_chunks (
                    object_key, version_id, seq_index, chunk_id,
                    offset_bytes, length_bytes, raw_digest
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.object_key,
                    manifest.version_id,
                    entry.seq_index,
                    entry.chunk_id,
                    entry.offset,
                    entry.length,
                    entry.raw_digest,
                ),
            )
            conn.execute(
                "UPDATE chunks SET ref_count = ref_count + 1 WHERE chunk_id = ?",
                (entry.chunk_id,),
            )

    def get_manifest(
        self,
        object_key: str,
        *,
        version_id: int | None = None,
        include_tombstoned: bool = False,
    ) -> ObjectManifest:
        """Retrieve the latest (or specific) ObjectManifest for an object key."""
        with self._read_tx() as conn:
            row = self._select_manifest_row(
                conn,
                object_key,
                version_id=version_id,
                include_tombstoned=include_tombstoned,
            )
            return self._hydrate_manifest(conn, row)

    def inspect_manifest(
        self,
        object_key: str,
        *,
        version_id: int | None = None,
        include_tombstoned: bool = False,
    ) -> ManifestInspection:
        """Retrieve a manifest together with all unique chunk & shard descriptors."""
        with self._read_tx() as conn:
            row = self._select_manifest_row(
                conn,
                object_key,
                version_id=version_id,
                include_tombstoned=include_tombstoned,
            )
            manifest = self._hydrate_manifest(conn, row)
            chunks: dict[str, ChunkDescriptor] = {}
            for entry in manifest.chunks:
                if entry.chunk_id not in chunks:
                    desc = self._load_chunk(conn, entry.chunk_id)
                    if desc is None:
                        raise MissingChunkMetadataError(
                            f"catalog integrity error: chunk {entry.chunk_id} missing"
                        )
                    chunks[entry.chunk_id] = desc

            unique_raw_bytes = sum(desc.raw_size for desc in chunks.values())
            return ManifestInspection(
                manifest=manifest,
                chunks=chunks,
                unique_chunk_count=len(chunks),
                total_chunk_refs=len(manifest.chunks),
                unique_raw_bytes=unique_raw_bytes,
                manifest_digest=manifest.manifest_digest(),
            )

    def list_objects(
        self,
        *,
        prefix: str | None = None,
        include_tombstoned: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ObjectSummary]:
        """List latest object manifests matching optional literal prefix."""
        if limit < 0 or offset < 0:
            raise CatalogError("limit and offset must be non-negative")

        clauses = ["m.is_latest = 1"]
        params: list[object] = []
        if not include_tombstoned:
            clauses.append("m.status = ?")
            params.append(ObjectStatus.ACTIVE.value)
        if prefix is not None and prefix != "":
            clauses.append("substr(m.object_key, 1, ?) = ?")
            params.extend([len(prefix), prefix])

        where_sql = " AND ".join(clauses)
        params.extend([limit, offset])

        with self._read_tx() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    m.object_key,
                    m.version_id,
                    m.epoch,
                    m.status,
                    m.size_bytes,
                    m.content_sha256,
                    m.content_type,
                    m.created_at,
                    m.deleted_at,
                    m.deleted_epoch,
                    COUNT(mc.seq_index) AS chunk_count
                FROM manifests m
                LEFT JOIN manifest_chunks mc
                    ON mc.object_key = m.object_key AND mc.version_id = m.version_id
                WHERE {where_sql}
                GROUP BY m.object_key, m.version_id
                ORDER BY m.object_key ASC
                LIMIT ? OFFSET ?
                """,
                params,
            ).fetchall()

            return [
                ObjectSummary(
                    object_key=str(row["object_key"]),
                    version_id=int(row["version_id"]),
                    epoch=int(row["epoch"]),
                    status=ObjectStatus(row["status"]),
                    size_bytes=int(row["size_bytes"]),
                    chunk_count=int(row["chunk_count"]),
                    content_sha256=str(row["content_sha256"]),
                    content_type=str(row["content_type"]),
                    created_at=_parse_dt(str(row["created_at"])),
                    deleted_at=_parse_dt(str(row["deleted_at"])) if row["deleted_at"] else None,
                    deleted_epoch=(
                        int(row["deleted_epoch"]) if row["deleted_epoch"] is not None else None
                    ),
                )
                for row in rows
            ]

    def delete_object(
        self,
        object_key: str,
        *,
        expected_version: int | None = None,
    ) -> ObjectManifest:
        """Soft-delete an active object by marking its latest version tombstoned."""
        now = utc_now()
        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT * FROM manifests
                WHERE object_key = ? AND is_latest = 1 AND status = ?
                """,
                (object_key, ObjectStatus.ACTIVE.value),
            ).fetchone()
            if row is None:
                raise ObjectNotFoundError(f"active object {object_key!r} not found")

            active_version = int(row["version_id"])
            if expected_version is not None and active_version != expected_version:
                raise VersionConflictError(
                    f"expected active version {expected_version} for {object_key!r}, "
                    f"found {active_version}"
                )

            new_epoch = self._bump_epoch_in_tx(conn)
            conn.execute(
                """
                UPDATE manifests
                SET status = ?, deleted_at = ?, deleted_epoch = ?
                WHERE object_key = ? AND version_id = ?
                """,
                (
                    ObjectStatus.TOMBSTONED.value,
                    _format_dt(now),
                    new_epoch,
                    object_key,
                    active_version,
                ),
            )
            updated = conn.execute(
                "SELECT * FROM manifests WHERE object_key = ? AND version_id = ?",
                (object_key, active_version),
            ).fetchone()
            assert updated is not None
            return self._hydrate_manifest(conn, updated)

    def _purge_expired_tombstones_in_tx(
        self,
        conn: sqlite3.Connection,
        *,
        before_epoch: int,
        reconcile_ref_counts: bool = False,
    ) -> int:
        expired = conn.execute(
            """
            SELECT object_key, version_id
            FROM manifests
            WHERE status = ? AND deleted_epoch < ?
            """,
            (ObjectStatus.TOMBSTONED.value, before_epoch),
        ).fetchall()
        if expired:
            if not reconcile_ref_counts:
                for row in expired:
                    obj_key = str(row["object_key"])
                    ver_id = int(row["version_id"])
                    chunk_counts = conn.execute(
                        """
                        SELECT chunk_id, COUNT(*) AS refs
                        FROM manifest_chunks
                        WHERE object_key = ? AND version_id = ?
                        GROUP BY chunk_id
                        """,
                        (obj_key, ver_id),
                    ).fetchall()
                    for ref_row in chunk_counts:
                        conn.execute(
                            "UPDATE chunks SET ref_count = ref_count - ? WHERE chunk_id = ?",
                            (int(ref_row["refs"]), str(ref_row["chunk_id"])),
                        )
            conn.execute(
                "DELETE FROM manifests WHERE status = ? AND deleted_epoch < ?",
                (ObjectStatus.TOMBSTONED.value, before_epoch),
            )

        if reconcile_ref_counts:
            conn.execute(
                """
                UPDATE chunks
                SET ref_count = (
                    SELECT COUNT(*)
                    FROM manifest_chunks mc
                    WHERE mc.chunk_id = chunks.chunk_id
                )
                """
            )
        return len(expired)

    def purge_tombstones(self, *, before_epoch: int) -> int:
        """Delete tombstoned manifests whose deleted_epoch < before_epoch and decrement refcounts."""
        if before_epoch < 1:
            raise CatalogError("before_epoch must be >= 1")

        with self._write_tx() as conn:
            return self._purge_expired_tombstones_in_tx(
                conn,
                before_epoch=before_epoch,
                reconcile_ref_counts=False,
            )

    def get_chunk(
        self,
        chunk_id: str,
        *,
        include_sweeping: bool = False,
    ) -> ChunkDescriptor | None:
        """Retrieve a ChunkDescriptor and its shard placements by chunk_id."""
        with self._read_tx() as conn:
            return self._load_chunk(conn, chunk_id.lower(), include_sweeping=include_sweeping)

    def list_chunks(
        self,
        *,
        limit: int = 1000,
        after_chunk_id: str | None = None,
        stale_before: datetime | None = None,
        include_unhealthy: bool = True,
        include_unreferenced: bool = False,
    ) -> list[ChunkDescriptor]:
        """List live chunk descriptors with optional cursor and scrub-staleness filters."""
        if limit < 0:
            raise CatalogError("limit must be non-negative")

        clauses = ["c.gc_state = 'live'"]
        params: list[object] = []
        if not include_unreferenced:
            clauses.append("c.ref_count > 0")
        if after_chunk_id is not None:
            clauses.append("c.chunk_id > ?")
            params.append(after_chunk_id.lower())
        if stale_before is not None:
            ts_str = _format_dt(stale_before)
            if include_unhealthy:
                clauses.append(
                    "(c.last_scrubbed_at IS NULL OR c.last_scrubbed_at < ? OR EXISTS ("
                    "SELECT 1 FROM shard_placements sp "
                    "WHERE sp.chunk_id = c.chunk_id AND sp.status != ?"
                    "))"
                )
                params.extend([ts_str, ShardStatus.HEALTHY.value])
            else:
                clauses.append("(c.last_scrubbed_at IS NULL OR c.last_scrubbed_at < ?)")
                params.append(ts_str)

        where_sql = " AND ".join(clauses)
        params.append(limit)

        with self._read_tx() as conn:
            rows = conn.execute(
                f"SELECT c.chunk_id FROM chunks c WHERE {where_sql} ORDER BY c.chunk_id ASC LIMIT ?",
                params,
            ).fetchall()
            result: list[ChunkDescriptor] = []
            for row in rows:
                desc = self._load_chunk(conn, str(row["chunk_id"]), include_sweeping=False)
                if desc is not None:
                    result.append(desc)
            return result

    def mark_chunk_scrubbed(
        self,
        chunk_id: str,
        *,
        scrubbed_at: datetime | None = None,
    ) -> bool:
        """Record the latest successful scrub timestamp for a live chunk."""
        normalized_id = chunk_id.lower()
        ts = normalize_utc(scrubbed_at) if scrubbed_at is not None else utc_now()
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                UPDATE chunks
                SET last_scrubbed_at = ?
                WHERE chunk_id = ? AND gc_state = 'live'
                """,
                (_format_dt(ts), normalized_id),
            )
            return cur.rowcount > 0

    def update_shard_placement(
        self,
        chunk_id: str,
        shard_index: int,
        *,
        node_id: str | None = None,
        shard_hash: str | None = None,
        size_bytes: int | None = None,
        status: ShardStatus = ShardStatus.HEALTHY,
        verified_at: datetime | None = None,
    ) -> ShardPlacement:
        """Atomically update or relocate a shard placement for a chunk."""
        normalized_id = chunk_id.lower()
        ts = normalize_utc(verified_at) if verified_at is not None else utc_now()
        with self._write_tx() as conn:
            existing = conn.execute(
                """
                SELECT * FROM shard_placements
                WHERE chunk_id = ? AND shard_index = ?
                """,
                (normalized_id, shard_index),
            ).fetchone()
            if existing is None:
                raise CatalogError(
                    f"shard placement ({normalized_id}, {shard_index}) does not exist"
                )

            target_node = str(existing["node_id"]) if node_id is None else node_id
            if node_id is not None:
                node_row = conn.execute(
                    "SELECT 1 FROM nodes WHERE node_id = ?",
                    (target_node,),
                ).fetchone()
                if node_row is None:
                    raise NodeNotFoundError(
                        f"target repair node {target_node!r} is not registered"
                    )

            next_hash = str(existing["shard_hash"]) if shard_hash is None else shard_hash.lower()
            next_size = int(existing["size_bytes"]) if size_bytes is None else size_bytes
            if next_size < 0:
                raise CatalogError("size_bytes must be non-negative")

            conn.execute(
                """
                UPDATE shard_placements
                SET node_id = ?, shard_hash = ?, size_bytes = ?, status = ?, verified_at = ?
                WHERE chunk_id = ? AND shard_index = ?
                """,
                (
                    target_node,
                    next_hash,
                    next_size,
                    status.value,
                    _format_dt(ts),
                    normalized_id,
                    shard_index,
                ),
            )
            if status == ShardStatus.HEALTHY:
                conn.execute(
                    "UPDATE chunks SET last_scrubbed_at = ? WHERE chunk_id = ?",
                    (_format_dt(ts), normalized_id),
                )
            updated = conn.execute(
                "SELECT * FROM shard_placements WHERE chunk_id = ? AND shard_index = ?",
                (normalized_id, shard_index),
            ).fetchone()
            assert updated is not None
            return self._row_to_shard(updated)

    def list_node_placed_shards(self, node_id: str) -> set[tuple[str, int]]:
        """Return all (chunk_id, shard_index) pairs currently assigned to node_id."""
        with self._read_tx() as conn:
            rows = conn.execute(
                "SELECT chunk_id, shard_index FROM shard_placements WHERE node_id = ?",
                (node_id,),
            ).fetchall()
            active = {(str(row["chunk_id"]), int(row["shard_index"])) for row in rows}
            cand_rows = conn.execute(
                "SELECT chunk_id, shards_json FROM gc_candidates WHERE state IN ('marked', 'shards_deleted')"
            ).fetchall()
            for row in cand_rows:
                cid = str(row["chunk_id"])
                for item in json.loads(str(row["shards_json"])):
                    if item["node_id"] == node_id:
                        active.add((cid, int(item["shard_index"])))
            return active

    def begin_gc_mark(
        self,
        *,
        grace_epochs: int = 1,
        before_epoch: int | None = None,
        max_chunks: int | None = None,
        reconcile_ref_counts: bool = True,
    ) -> tuple[GCRunRecord, tuple[str, ...]]:
        """Execute Phase 1 (Mark): purge expired tombstones and checkpoint sweep candidates."""
        if grace_epochs < 0:
            raise CatalogError("grace_epochs must be >= 0")
        if before_epoch is not None and before_epoch < 1:
            raise CatalogError("before_epoch must be >= 1")
        if max_chunks is not None and max_chunks < 1:
            raise CatalogError("max_chunks must be >= 1")

        now = utc_now()
        now_str = _format_dt(now)
        run_id = uuid.uuid4().hex

        with self._write_tx() as conn:
            epoch_row = conn.execute(
                "SELECT value FROM catalog_meta WHERE key = 'current_epoch'"
            ).fetchone()
            current_epoch = int(epoch_row["value"]) if epoch_row is not None else 1
            cutoff_epoch = (
                before_epoch
                if before_epoch is not None
                else max(1, current_epoch - grace_epochs + 1)
            )

            tombstones_purged = self._purge_expired_tombstones_in_tx(
                conn,
                before_epoch=cutoff_epoch,
                reconcile_ref_counts=reconcile_ref_counts,
            )

            if max_chunks is not None:
                cand_rows = conn.execute(
                    """
                    SELECT chunk_id FROM chunks
                    WHERE ref_count = 0 AND gc_state = 'live'
                    ORDER BY created_at ASC, chunk_id ASC
                    LIMIT ?
                    """,
                    (max_chunks,),
                ).fetchall()
            else:
                cand_rows = conn.execute(
                    """
                    SELECT chunk_id FROM chunks
                    WHERE ref_count = 0 AND gc_state = 'live'
                    ORDER BY created_at ASC, chunk_id ASC
                    """
                ).fetchall()

            marked_ids = tuple(str(row["chunk_id"]) for row in cand_rows)
            phase = GCRunPhase.SWEEPING if marked_ids else GCRunPhase.COMPLETED
            completed_at = None if marked_ids else now_str

            conn.execute(
                """
                INSERT INTO gc_runs (
                    run_id, phase, cutoff_epoch, grace_epochs, started_at,
                    mark_completed_at, completed_at, tombstones_purged, chunks_marked
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    phase.value,
                    cutoff_epoch,
                    grace_epochs,
                    now_str,
                    now_str,
                    completed_at,
                    tombstones_purged,
                    len(marked_ids),
                ),
            )

            for cid in marked_ids:
                shard_rows = conn.execute(
                    """
                    SELECT shard_index, node_id, shard_hash, size_bytes
                    FROM shard_placements
                    WHERE chunk_id = ?
                    ORDER BY shard_index ASC
                    """,
                    (cid,),
                ).fetchall()
                shard_payload = [
                    {
                        "shard_index": int(s["shard_index"]),
                        "node_id": str(s["node_id"]),
                        "shard_hash": str(s["shard_hash"]),
                        "size_bytes": int(s["size_bytes"]),
                    }
                    for s in shard_rows
                ]
                conn.execute(
                    """
                    UPDATE chunks
                    SET gc_state = 'sweeping', gc_run_id = ?
                    WHERE chunk_id = ? AND ref_count = 0 AND gc_state = 'live'
                    """,
                    (run_id, cid),
                )
                conn.execute(
                    """
                    INSERT INTO gc_candidates (
                        run_id, chunk_id, state, shards_json, shards_deleted, bytes_reclaimed
                    ) VALUES (?, ?, ?, ?, 0, 0)
                    """,
                    (
                        run_id,
                        cid,
                        GCCandidateState.MARKED.value,
                        json.dumps(shard_payload, separators=(",", ":")),
                    ),
                )

            run_row = conn.execute(
                "SELECT * FROM gc_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            assert run_row is not None
            return self._row_to_gc_run(run_row), marked_ids

    def list_gc_runs(
        self,
        *,
        phase: GCRunPhase | None = None,
        limit: int = 100,
    ) -> list[GCRunRecord]:
        """List persisted GC runs ordered oldest first."""
        if limit < 0:
            raise CatalogError("limit must be non-negative")
        with self._read_tx() as conn:
            if phase is None:
                rows = conn.execute(
                    "SELECT * FROM gc_runs ORDER BY started_at ASC, run_id ASC LIMIT ?",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM gc_runs WHERE phase = ? ORDER BY started_at ASC, run_id ASC LIMIT ?",
                    (phase.value, limit),
                ).fetchall()
            return [self._row_to_gc_run(row) for row in rows]

    def get_gc_run(self, run_id: str) -> GCRunRecord | None:
        """Retrieve a single persisted GC run checkpoint by ID."""
        with self._read_tx() as conn:
            row = conn.execute("SELECT * FROM gc_runs WHERE run_id = ?", (run_id,)).fetchone()
            return self._row_to_gc_run(row) if row is not None else None

    def list_gc_candidates(
        self,
        run_id: str,
        *,
        states: Sequence[GCCandidateState] | None = None,
    ) -> list[GCCandidateRecord]:
        """List per-chunk candidates for a GC run."""
        with self._read_tx() as conn:
            if states:
                placeholders = ",".join("?" for _ in states)
                params: list[object] = [run_id, *(s.value for s in states)]
                rows = conn.execute(
                    f"""
                    SELECT * FROM gc_candidates
                    WHERE run_id = ? AND state IN ({placeholders})
                    ORDER BY chunk_id ASC
                    """,
                    params,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM gc_candidates WHERE run_id = ? ORDER BY chunk_id ASC",
                    (run_id,),
                ).fetchall()
            return [self._row_to_gc_candidate(row) for row in rows]

    def is_chunk_owned_by_gc_run(self, run_id: str, chunk_id: str) -> bool:
        """Return True if chunk_id is currently marked for sweeping by run_id with zero refs."""
        with self._read_tx() as conn:
            row = conn.execute(
                "SELECT ref_count, gc_state, gc_run_id FROM chunks WHERE chunk_id = ?",
                (chunk_id.lower(),),
            ).fetchone()
            if row is None:
                return False
            return (
                int(row["ref_count"]) == 0
                and str(row["gc_state"]) == "sweeping"
                and row["gc_run_id"] == run_id
            )

    def record_gc_candidate_progress(
        self,
        run_id: str,
        chunk_id: str,
        *,
        pending_shards: Sequence[GCCandidateShard],
        shards_deleted_delta: int,
        bytes_reclaimed_delta: int,
    ) -> GCCandidateRecord:
        """Checkpoint shard deletion progress for a GC candidate mid-sweep."""
        cid = chunk_id.lower()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM gc_candidates WHERE run_id = ? AND chunk_id = ?",
                (run_id, cid),
            ).fetchone()
            if row is None:
                raise CatalogError(f"GC candidate ({run_id}, {cid}) does not exist")

            current_state = GCCandidateState(row["state"])
            if current_state in (GCCandidateState.RECLAIMED, GCCandidateState.SUPERSEDED):
                return self._row_to_gc_candidate(row)

            next_state = (
                GCCandidateState.SHARDS_DELETED
                if len(pending_shards) == 0
                else GCCandidateState.MARKED
            )
            serialized = json.dumps(
                [s.model_dump(mode="json") for s in pending_shards],
                separators=(",", ":"),
            )
            conn.execute(
                """
                UPDATE gc_candidates
                SET state = ?, shards_json = ?,
                    shards_deleted = shards_deleted + ?,
                    bytes_reclaimed = bytes_reclaimed + ?
                WHERE run_id = ? AND chunk_id = ?
                """,
                (
                    next_state.value,
                    serialized,
                    shards_deleted_delta,
                    bytes_reclaimed_delta,
                    run_id,
                    cid,
                ),
            )
            if shards_deleted_delta or bytes_reclaimed_delta:
                conn.execute(
                    """
                    UPDATE gc_runs
                    SET shards_deleted = shards_deleted + ?,
                        bytes_reclaimed = bytes_reclaimed + ?
                    WHERE run_id = ?
                    """,
                    (shards_deleted_delta, bytes_reclaimed_delta, run_id),
                )
            updated = conn.execute(
                "SELECT * FROM gc_candidates WHERE run_id = ? AND chunk_id = ?",
                (run_id, cid),
            ).fetchone()
            assert updated is not None
            return self._row_to_gc_candidate(updated)

    def finalize_swept_chunk(self, run_id: str, chunk_id: str) -> GCCandidateState:
        """Delete a swept chunk row if still unreferenced and owned by run_id."""
        cid = chunk_id.lower()
        with self._write_tx() as conn:
            cand_row = conn.execute(
                "SELECT state FROM gc_candidates WHERE run_id = ? AND chunk_id = ?",
                (run_id, cid),
            ).fetchone()
            if cand_row is None:
                raise CatalogError(f"GC candidate ({run_id}, {cid}) does not exist")

            existing_state = GCCandidateState(cand_row["state"])
            if existing_state in (GCCandidateState.RECLAIMED, GCCandidateState.SUPERSEDED):
                return existing_state

            cur = conn.execute(
                """
                DELETE FROM chunks
                WHERE chunk_id = ? AND ref_count = 0 AND gc_state = 'sweeping' AND gc_run_id = ?
                """,
                (cid, run_id),
            )
            if cur.rowcount == 1:
                conn.execute(
                    "UPDATE gc_candidates SET state = ? WHERE run_id = ? AND chunk_id = ?",
                    (GCCandidateState.RECLAIMED.value, run_id, cid),
                )
                conn.execute(
                    "UPDATE gc_runs SET chunks_swept = chunks_swept + 1 WHERE run_id = ?",
                    (run_id,),
                )
                return GCCandidateState.RECLAIMED

            chunk_row = conn.execute(
                "SELECT ref_count, gc_state, gc_run_id FROM chunks WHERE chunk_id = ?",
                (cid,),
            ).fetchone()
            if chunk_row is None:
                conn.execute(
                    "UPDATE gc_candidates SET state = ? WHERE run_id = ? AND chunk_id = ?",
                    (GCCandidateState.RECLAIMED.value, run_id, cid),
                )
                conn.execute(
                    "UPDATE gc_runs SET chunks_swept = chunks_swept + 1 WHERE run_id = ?",
                    (run_id,),
                )
                return GCCandidateState.RECLAIMED

            conn.execute(
                "UPDATE gc_candidates SET state = ? WHERE run_id = ? AND chunk_id = ?",
                (GCCandidateState.SUPERSEDED.value, run_id, cid),
            )
            conn.execute(
                "UPDATE gc_runs SET chunks_superseded = chunks_superseded + 1 WHERE run_id = ?",
                (run_id,),
            )
            return GCCandidateState.SUPERSEDED

    def complete_gc_run_if_done(self, run_id: str) -> GCRunRecord:
        """Transition a GC run to COMPLETED once no candidates remain pending."""
        now_str = _format_dt(utc_now())
        with self._write_tx() as conn:
            remaining_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM gc_candidates
                WHERE run_id = ? AND state IN ('marked', 'shards_deleted')
                """,
                (run_id,),
            ).fetchone()
            remaining = int(remaining_row["cnt"]) if remaining_row is not None else 0
            if remaining == 0:
                conn.execute(
                    """
                    UPDATE gc_runs
                    SET phase = ?, completed_at = COALESCE(completed_at, ?)
                    WHERE run_id = ?
                    """,
                    (GCRunPhase.COMPLETED.value, now_str, run_id),
                )
            run_row = conn.execute(
                "SELECT * FROM gc_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if run_row is None:
                raise CatalogError(f"GC run {run_id!r} does not exist")
            return self._row_to_gc_run(run_row)

    def get_chunk_ref_count(self, chunk_id: str) -> int:
        """Return the current reference count of a chunk (0 if missing)."""
        with self._read_tx() as conn:
            row = conn.execute(
                "SELECT ref_count FROM chunks WHERE chunk_id = ?",
                (chunk_id.lower(),),
            ).fetchone()
            return int(row["ref_count"]) if row is not None else 0

    def list_unreferenced_chunks(self, limit: int = 1000) -> list[ChunkDescriptor]:
        """Return chunk descriptors whose ref_count has reached zero."""
        if limit < 0:
            raise CatalogError("limit must be non-negative")
        with self._read_tx() as conn:
            rows = conn.execute(
                "SELECT chunk_id FROM chunks WHERE ref_count = 0 ORDER BY created_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
            result: list[ChunkDescriptor] = []
            for row in rows:
                desc = self._load_chunk(conn, str(row["chunk_id"]))
                if desc is not None:
                    result.append(desc)
            return result

    def delete_unreferenced_chunks(self, chunk_ids: Sequence[str]) -> int:
        """Delete chunk records only if their ref_count is currently zero."""
        if not chunk_ids:
            return 0
        deleted = 0
        with self._write_tx() as conn:
            for cid in chunk_ids:
                cur = conn.execute(
                    "DELETE FROM chunks WHERE chunk_id = ? AND ref_count = 0",
                    (cid.lower(),),
                )
                deleted += cur.rowcount
        return deleted

    def update_shard_status(
        self,
        chunk_id: str,
        shard_index: int,
        status: ShardStatus,
        *,
        verified_at: datetime | None = None,
    ) -> ShardPlacement:
        """Update integrity status and verification timestamp for a specific shard."""
        normalized_id = chunk_id.lower()
        ts = normalize_utc(verified_at) if verified_at is not None else utc_now()
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                UPDATE shard_placements
                SET status = ?, verified_at = ?
                WHERE chunk_id = ? AND shard_index = ?
                """,
                (status.value, _format_dt(ts), normalized_id, shard_index),
            )
            if cur.rowcount == 0:
                raise CatalogError(
                    f"shard placement ({normalized_id}, {shard_index}) does not exist"
                )
            if status == ShardStatus.HEALTHY:
                conn.execute(
                    "UPDATE chunks SET last_scrubbed_at = ? WHERE chunk_id = ?",
                    (_format_dt(ts), normalized_id),
                )
            row = conn.execute(
                "SELECT * FROM shard_placements WHERE chunk_id = ? AND shard_index = ?",
                (normalized_id, shard_index),
            ).fetchone()
            assert row is not None
            return self._row_to_shard(row)

    def get_stats(self) -> CatalogStats:
        """Compute aggregate object, chunk, shard, and deduplication statistics."""
        with self._read_tx() as conn:
            epoch_row = conn.execute(
                "SELECT value FROM catalog_meta WHERE key = 'current_epoch'"
            ).fetchone()
            current_epoch = int(epoch_row["value"]) if epoch_row is not None else 1

            manifest_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_manifests,
                    COALESCE(SUM(CASE WHEN is_latest = 1 AND status = 'active' THEN 1 ELSE 0 END), 0)
                        AS active_objects,
                    COALESCE(SUM(CASE WHEN status = 'tombstoned' THEN 1 ELSE 0 END), 0)
                        AS tombstoned_manifests,
                    COALESCE(SUM(CASE WHEN is_latest = 1 AND status = 'active' THEN size_bytes ELSE 0 END), 0)
                        AS logical_bytes
                FROM manifests
                """
            ).fetchone()

            chunk_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS unique_chunks,
                    COALESCE(SUM(CASE WHEN ref_count = 0 THEN 1 ELSE 0 END), 0)
                        AS reclaimable_chunks
                FROM chunks
                """
            ).fetchone()

            active_chunk_row = conn.execute(
                """
                SELECT COALESCE(SUM(c.raw_size), 0) AS active_unique_raw_bytes
                FROM chunks c
                WHERE EXISTS (
                    SELECT 1
                    FROM manifest_chunks mc
                    JOIN manifests m
                        ON m.object_key = mc.object_key AND m.version_id = mc.version_id
                    WHERE mc.chunk_id = c.chunk_id
                      AND m.is_latest = 1
                      AND m.status = 'active'
                )
                """
            ).fetchone()

            shard_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_shards,
                    COALESCE(SUM(size_bytes), 0) AS physical_stored_bytes
                FROM shard_placements
                """
            ).fetchone()

            node_row = conn.execute(
                "SELECT COUNT(*) AS online_nodes FROM nodes WHERE status = 'online'"
            ).fetchone()

            logical_bytes = int(manifest_row["logical_bytes"])
            unique_raw_bytes = int(active_chunk_row["active_unique_raw_bytes"])
            dedup_ratio = (logical_bytes / unique_raw_bytes) if unique_raw_bytes > 0 else 1.0

            return CatalogStats(
                current_epoch=current_epoch,
                total_manifests=int(manifest_row["total_manifests"]),
                active_objects=int(manifest_row["active_objects"]),
                tombstoned_manifests=int(manifest_row["tombstoned_manifests"]),
                unique_chunks=int(chunk_row["unique_chunks"]),
                reclaimable_chunks=int(chunk_row["reclaimable_chunks"]),
                total_shard_placements=int(shard_row["total_shards"]),
                logical_bytes=logical_bytes,
                unique_raw_chunk_bytes=unique_raw_bytes,
                physical_stored_bytes=int(shard_row["physical_stored_bytes"]),
                dedup_ratio=dedup_ratio,
                online_nodes=int(node_row["online_nodes"]),
            )

    def _select_manifest_row(
        self,
        conn: sqlite3.Connection,
        object_key: str,
        *,
        version_id: int | None,
        include_tombstoned: bool,
    ) -> sqlite3.Row:
        if version_id is not None:
            row = conn.execute(
                "SELECT * FROM manifests WHERE object_key = ? AND version_id = ?",
                (object_key, version_id),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM manifests WHERE object_key = ? AND is_latest = 1",
                (object_key,),
            ).fetchone()

        if row is None:
            raise ObjectNotFoundError(f"object {object_key!r} not found")
        if not include_tombstoned and row["status"] != ObjectStatus.ACTIVE.value:
            raise ObjectNotFoundError(f"object {object_key!r} is tombstoned")
        return row

    def _hydrate_manifest(self, conn: sqlite3.Connection, row: sqlite3.Row) -> ObjectManifest:
        chunk_rows = conn.execute(
            """
            SELECT seq_index, chunk_id, offset_bytes, length_bytes, raw_digest
            FROM manifest_chunks
            WHERE object_key = ? AND version_id = ?
            ORDER BY seq_index ASC
            """,
            (row["object_key"], row["version_id"]),
        ).fetchall()

        entries = tuple(
            ManifestChunkEntry(
                seq_index=int(c["seq_index"]),
                chunk_id=str(c["chunk_id"]),
                offset=int(c["offset_bytes"]),
                length=int(c["length_bytes"]),
                raw_digest=str(c["raw_digest"]) if c["raw_digest"] is not None else None,
            )
            for c in chunk_rows
        )

        return ObjectManifest(
            manifest_version=int(row["manifest_version"]),
            object_key=str(row["object_key"]),
            version_id=int(row["version_id"]),
            epoch=int(row["epoch"]),
            status=ObjectStatus(row["status"]),
            size_bytes=int(row["size_bytes"]),
            content_sha256=str(row["content_sha256"]),
            content_type=str(row["content_type"]),
            erasure=ErasureConfig.model_validate_json(str(row["erasure_json"])),
            chunking=ChunkingConfig.model_validate_json(str(row["chunking_json"])),
            chunks=entries,
            metadata=json.loads(str(row["metadata_json"])),
            created_at=_parse_dt(str(row["created_at"])),
            deleted_at=_parse_dt(str(row["deleted_at"])) if row["deleted_at"] else None,
            deleted_epoch=int(row["deleted_epoch"]) if row["deleted_epoch"] is not None else None,
        )

    def _load_chunk(
        self,
        conn: sqlite3.Connection,
        chunk_id: str,
        *,
        include_sweeping: bool = True,
    ) -> ChunkDescriptor | None:
        row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
        if row is None:
            return None
        if not include_sweeping and str(row["gc_state"]) != "live":
            return None

        shard_rows = conn.execute(
            "SELECT * FROM shard_placements WHERE chunk_id = ? ORDER BY shard_index ASC",
            (chunk_id,),
        ).fetchall()
        shards = tuple(self._row_to_shard(s) for s in shard_rows)

        encryption = (
            EncryptionEnvelopeMeta.model_validate_json(str(row["encryption_json"]))
            if row["encryption_json"] is not None
            else None
        )
        return ChunkDescriptor(
            chunk_id=str(row["chunk_id"]),
            raw_size=int(row["raw_size"]),
            stored_size=int(row["stored_size"]),
            erasure=ErasureConfig(
                data_shards=int(row["data_shards"]),
                parity_shards=int(row["parity_shards"]),
                matrix_type=str(row["matrix_type"]),
            ),
            encryption=encryption,
            shards=shards,
            created_at=_parse_dt(str(row["created_at"])),
            last_scrubbed_at=(
                _parse_dt(str(row["last_scrubbed_at"])) if row["last_scrubbed_at"] else None
            ),
        )

    @staticmethod
    def _row_to_node(row: sqlite3.Row) -> NodeRecord:
        return NodeRecord(
            node_id=str(row["node_id"]),
            endpoint=str(row["endpoint"]),
            status=NodeStatus(row["status"]),
            zone=str(row["zone"]),
            capacity_bytes=int(row["capacity_bytes"]) if row["capacity_bytes"] is not None else None,
            used_bytes=int(row["used_bytes"]),
            last_heartbeat_at=_parse_dt(str(row["last_heartbeat_at"])),
        )

    @staticmethod
    def _row_to_shard(row: sqlite3.Row) -> ShardPlacement:
        return ShardPlacement(
            shard_index=int(row["shard_index"]),
            is_parity=bool(row["is_parity"]),
            node_id=str(row["node_id"]),
            shard_hash=str(row["shard_hash"]),
            size_bytes=int(row["size_bytes"]),
            status=ShardStatus(row["status"]),
            verified_at=_parse_dt(str(row["verified_at"])) if row["verified_at"] else None,
        )

    @staticmethod
    def _row_to_gc_run(row: sqlite3.Row) -> GCRunRecord:
        return GCRunRecord(
            run_id=str(row["run_id"]),
            phase=GCRunPhase(row["phase"]),
            cutoff_epoch=int(row["cutoff_epoch"]),
            grace_epochs=int(row["grace_epochs"]),
            started_at=_parse_dt(str(row["started_at"])),
            mark_completed_at=(
                _parse_dt(str(row["mark_completed_at"])) if row["mark_completed_at"] else None
            ),
            completed_at=_parse_dt(str(row["completed_at"])) if row["completed_at"] else None,
            tombstones_purged=int(row["tombstones_purged"]),
            chunks_marked=int(row["chunks_marked"]),
            chunks_swept=int(row["chunks_swept"]),
            chunks_superseded=int(row["chunks_superseded"]),
            shards_deleted=int(row["shards_deleted"]),
            bytes_reclaimed=int(row["bytes_reclaimed"]),
        )

    @staticmethod
    def _row_to_gc_candidate(row: sqlite3.Row) -> GCCandidateRecord:
        pending = tuple(
            GCCandidateShard.model_validate(item)
            for item in json.loads(str(row["shards_json"]))
        )
        return GCCandidateRecord(
            run_id=str(row["run_id"]),
            chunk_id=str(row["chunk_id"]),
            state=GCCandidateState(row["state"]),
            pending_shards=pending,
            shards_deleted=int(row["shards_deleted"]),
            bytes_reclaimed=int(row["bytes_reclaimed"]),
        )
