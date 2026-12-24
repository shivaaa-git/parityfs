# ParityFS

> FastCDC-deduplicated, GF(2^8) Reed-Solomon erasure-coded distributed object store with SQLite WAL metadata cataloging.

## Current Milestone (Milestone 1 — Core Domain & Metadata Catalog)

Implemented modules in this milestone:

- **`parityfs.models`** — Strict frozen Pydantic v2 domain models (`ObjectManifest`, `ManifestChunkEntry`, `ChunkDescriptor`, `ErasureConfig`, `ChunkingConfig`, `EncryptionEnvelopeMeta`, `ShardPlacement`, `NodeRecord`, `CatalogStats`) with UTC timestamp, object key, nonce, and hex digest validation.
- **`parityfs.metadata.manifest`** — Manifest slice assembly (`build_manifest`, `ChunkInput`), chunk-to-policy verification (`verify_manifest_integrity`), and canonical JSON round-tripping (`serialize_manifest`, `deserialize_manifest`).
- **`parityfs.metadata.catalog`** — Thread-safe SQLite WAL metadata catalog (`MetadataCatalog`) supporting monotonic epoch tracking, storage node registration, optimistic-concurrency versioned object manifests, chunk deduplication reference counting, shard placement/status tracking, tombstoning, and unreferenced chunk reclamation.
- **`parityfs.exceptions`** — Typed error hierarchy rooted at `ParityFSError` (`CatalogError`, `InvalidManifestError`, `ObjectAlreadyExistsError`, `ObjectNotFoundError`, `VersionConflictError`, `ChunkConflictError`, `MissingChunkMetadataError`, `NodeNotFoundError`).

Planned upcoming milestones will add the FastCDC Gear chunker, Cauchy GF(2^8) Reed-Solomon codec, ChaCha20-Poly1305 AEAD envelope, multi-node FastAPI shard cluster, background bit-rot scrubber & GC reclaimer, chaos fault-injection suite, and CLI.

## Architecture

```mermaid
flowchart LR
    Client["Caller / Manifest Builder"] --> Slice["build_manifest() & ChunkInput"]
    Slice --> Verify["verify_manifest_integrity()"]
    Verify --> Catalog["MetadataCatalog (SQLite WAL)"]
    Catalog --> Meta[(manifests & manifest_chunks)]
    Catalog --> Chunks[(chunks & ref_count)]
    Catalog --> Shards[(shard_placements)]
    Catalog --> Nodes[(nodes registry)]
```

## Quick Start

### Setup & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python -m compileall -q src tests
pytest -q
```

### Usage Example (Manifest Slice & WAL Catalog)

```python
import hashlib
from pathlib import Path

from parityfs import (
    ChunkInput,
    ErasureConfig,
    MetadataCatalog,
    NodeRecord,
    NodeStatus,
    ShardPlacement,
    build_manifest,
    verify_manifest_integrity,
)

chunk_bytes = b"parityfs-sample-chunk" * 16
chunk_id = hashlib.sha256(chunk_bytes).hexdigest()
erasure = ErasureConfig(data_shards=2, parity_shards=1)

shards = tuple(
    ShardPlacement(
        shard_index=i,
        is_parity=(i >= 2),
        node_id=f"node-{i}",
        shard_hash=hashlib.sha256(f"shard-{i}".encode()).hexdigest(),
        size_bytes=256,
    )
    for i in range(3)
)

manifest, descriptors = build_manifest(
    object_key="datasets/sample.bin",
    chunk_inputs=[ChunkInput(chunk_id=chunk_id, raw_size=len(chunk_bytes), shards=shards)],
    content_sha256=chunk_id,
    erasure=erasure,
)
verify_manifest_integrity(manifest, {d.chunk_id: d for d in descriptors})

with MetadataCatalog(Path("catalog.db")) as catalog:
    for i in range(3):
        catalog.register_node(
            NodeRecord(node_id=f"node-{i}", endpoint=f"http://127.0.0.1:{9100 + i}", status=NodeStatus.ONLINE)
        )
    committed = catalog.put_manifest(manifest, descriptors)
    print(committed.object_key, committed.version_id, catalog.get_stats().dedup_ratio)
```
