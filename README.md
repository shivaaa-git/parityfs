# ParityFS

FastCDC-deduplicated, GF(2^8) Reed-Solomon erasure-coded distributed object store with SQLite WAL metadata cataloging (work in progress).

## Implemented Modules

- **`parityfs.chunking.fastcdc`**: Content-defined chunking via a 64-bit Gear rolling hash (`FastCDCChunker`, `fastcdc_chunk`, `GEAR_TABLE`) with normalized two-phase min/avg/max threshold splitting (`mask_s`, `mask_l`, solved `normal_size`), bounded-memory binary stream chunking (`chunk_stream`), baseline fixed-size chunking (`FixedChunker`, `fixed_chunk`), and policy dispatch (`chunk_data`, `iter_chunk_data`).
- **`parityfs.models`**: Strict frozen Pydantic v2 domain models (`ObjectManifest`, `ManifestChunkEntry`, `ChunkDescriptor`, `ErasureConfig`, `ChunkingConfig`, `EncryptionEnvelopeMeta`, `ShardPlacement`, `NodeRecord`, `CatalogStats`) with UTC timestamp, object key, nonce, and hex digest validation.
- **`parityfs.metadata.manifest`**: Manifest slice assembly (`build_manifest`, `ChunkInput`), chunk-to-policy verification (`verify_manifest_integrity`), and canonical JSON round-tripping (`serialize_manifest`, `deserialize_manifest`).
- **`parityfs.metadata.catalog`**: Thread-safe SQLite WAL metadata catalog (`MetadataCatalog`) supporting monotonic epoch tracking, storage node registration, optimistic-concurrency versioned object manifests, chunk deduplication reference counting, shard placement/status tracking, tombstoning, and unreferenced chunk reclamation.
- **`parityfs.exceptions`**: Typed error hierarchy rooted at `ParityFSError` (`ChunkingError`, `CatalogError`, `InvalidManifestError`, `ObjectAlreadyExistsError`, `ObjectNotFoundError`, `VersionConflictError`, `ChunkConflictError`, `MissingChunkMetadataError`, `NodeNotFoundError`).

Next components in progress: Cauchy GF(2^8) Reed-Solomon codec, ChaCha20-Poly1305 AEAD envelope, multi-node FastAPI shard cluster, background bit-rot scrubber and GC reclaimer, chaos fault-injection suite, and CLI.

## Architecture

```mermaid
flowchart LR
    Client["Caller / Byte Stream"] --> Chunker["FastCDCChunker (64-bit Gear + Normalized Split)"]
    Chunker --> Slice["build_manifest() & ChunkInput"]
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

### Usage Example (FastCDC Chunking & WAL Catalog)

```python
import hashlib
import os
from pathlib import Path

from parityfs import (
    ChunkInput,
    ChunkingConfig,
    ErasureConfig,
    MetadataCatalog,
    NodeRecord,
    NodeStatus,
    ShardPlacement,
    build_manifest,
    chunk_data,
    verify_manifest_integrity,
)

payload = os.urandom(128 * 1024)
chunking = ChunkingConfig(algorithm="fastcdc", min_size=4096, avg_size=16384, max_size=65536)
erasure = ErasureConfig(data_shards=2, parity_shards=1)

chunks = chunk_data(payload, chunking)
chunk_inputs = [
    ChunkInput(
        chunk_id=hashlib.sha256(chunk.data).hexdigest(),
        raw_size=chunk.length,
        raw_digest=hashlib.sha256(chunk.data).hexdigest(),
        shards=tuple(
            ShardPlacement(
                shard_index=i,
                is_parity=(i >= 2),
                node_id=f"node-{i}",
                shard_hash=hashlib.sha256(f"{chunk.offset}:{i}".encode()).hexdigest(),
                size_bytes=chunk.length,
            )
            for i in range(3)
        ),
    )
    for chunk in chunks
]

manifest, descriptors = build_manifest(
    object_key="datasets/sample.bin",
    chunk_inputs=chunk_inputs,
    content_sha256=hashlib.sha256(payload).hexdigest(),
    erasure=erasure,
    chunking=chunking,
)
verify_manifest_integrity(manifest, {d.chunk_id: d for d in descriptors})

with MetadataCatalog(Path("catalog.db")) as catalog:
    for i in range(3):
        catalog.register_node(
            NodeRecord(node_id=f"node-{i}", endpoint=f"http://127.0.0.1:{9100 + i}", status=NodeStatus.ONLINE)
        )
    committed = catalog.put_manifest(manifest, descriptors)
    print(committed.object_key, len(committed.chunks), catalog.get_stats().dedup_ratio)
```
