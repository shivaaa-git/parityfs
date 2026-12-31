# ParityFS

FastCDC-deduplicated, GF(2^8) Reed-Solomon erasure-coded, AEAD-encrypted distributed object store with SQLite WAL metadata cataloging.

## Implemented Modules

- **`parityfs.chunking.fastcdc`**: Content-defined chunking via a 64-bit Gear rolling hash (`FastCDCChunker`, `fastcdc_chunk`, `GEAR_TABLE`) with normalized two-phase min/avg/max threshold splitting (`mask_s`, `mask_l`, solved `normal_size`), bounded-memory binary stream chunking (`chunk_stream`), baseline fixed-size chunking (`FixedChunker`, `fixed_chunk`), and policy dispatch (`chunk_data`, `iter_chunk_data`).
- **`parityfs.crypto.envelope`**: ChaCha20-Poly1305 AEAD chunk sealing and opening (`seal_chunk`, `open_chunk`, self-contained `PFSE` v1 binary envelopes via `seal_envelope`/`open_envelope`), length-prefixed AAD metadata binding (`build_aad`), HKDF-SHA256 subkey derivation (`derive_subkey`), keyed BLAKE2b chunk addressing (`compute_chunk_address`, `verify_chunk_address`), and thread-safe key-rotation management (`KeyRing`, `KeyRotationMetadata`, `KeyVersionRecord`, `KeyStatus`).
- **`parityfs.erasure.gf256`**: GF(2^8) finite-field arithmetic over primitive polynomial `0x11D` (`add`, `sub`, `mul`, `div`, `inv`, `pow`, precomputed `EXP_TABLE`/`LOG_TABLE`/`MUL_TABLE`), vectorized byte-region operations (`xor_into`, `mul_region`, `mul_add_into`), and Gauss-Jordan matrix inversion (`invert_matrix`, `matmul`).
- **`parityfs.erasure.reed_solomon`**: Systematic Cauchy Reed-Solomon `(k, m)` codec (`ReedSolomonCodec`, `build_cauchy_matrix`, `build_encoding_matrix`, `rs_encode`, `rs_decode`, `rs_reconstruct`) supporting arbitrary `k + m <= 255` profiles, zero-padded chunk encoding, and Gaussian elimination recovery for any up to `m` missing data or parity shards.
- **`parityfs.models`**: Strict frozen Pydantic v2 domain models (`ObjectManifest`, `ManifestChunkEntry`, `ChunkDescriptor`, `ErasureConfig`, `ChunkingConfig`, `EncryptionEnvelopeMeta`, `ShardPlacement`, `NodeRecord`, `CatalogStats`, `GCRunRecord`, `GCCandidateRecord`, `GCCandidateShard`) with UTC timestamp, object key, nonce, and hex digest validation.
- **`parityfs.metadata.manifest`**: Manifest slice assembly (`build_manifest`, `ChunkInput`), chunk-to-policy verification (`verify_manifest_integrity`), and canonical JSON round-tripping (`serialize_manifest`, `deserialize_manifest`).
- **`parityfs.metadata.catalog`**: Thread-safe SQLite WAL metadata catalog (`MetadataCatalog`) supporting monotonic epoch tracking, storage node registration, optimistic-concurrency versioned object manifests, chunk deduplication reference counting, shard placement/status tracking, tombstoning, scrub staleness queries, and persisted two-phase GC checkpoints.
- **`parityfs.cluster.node`**: FastAPI shard server (`ShardNodeServer`, `ShardNodeConfig`, `ShardStore`, `create_node_app`, `ShardMetadata`, `NodeHealth`) providing atomic on-disk shard persistence, `X-Shard-Sha256` validation, conditional hash-guarded deletes, capacity tracking, and on-read bit-rot checks.
- **`parityfs.cluster.coordinator`**: Async striped cluster coordinator (`ClusterCoordinator`, `ReadRepairReport`) combining FastCDC chunking, keyed BLAKE2b deduplication, ChaCha20-Poly1305 AEAD sealing, Cauchy RS `(k, m)` encoding, zone-aware Rendezvous Hashing placement, parallel `httpx` shard PUT/GET, degraded-mode recovery across up to `m` unavailable or corrupt nodes, and automatic inline read-repair.
- **`parityfs.scrubber`**: Deep bit-rot scrubber (`BitRotScrubber`, `ScrubReport`, `ChunkScrubResult`, `ShardCheckResult`, `ScrubStatus`) verifying shard payloads against catalog SHA-256 digests, repairing corrupt or missing shards in-place after RS/AEAD verification, relocating shards off dead nodes onto spare nodes, and running optional periodic background passes.
- **`parityfs.gc.reclaimer`**: Two-phase crash-safe garbage collector (`MarkSweepReclaimer`, `GCReport`, `MarkResult`, `SweepResult`, `OrphanSweepResult`) enforcing tombstone grace epochs, reconciling manifest reachability, deleting physical shards idempotently across nodes with hash guards, recovering interrupted sweeps, and cleaning orphaned node shards.
- **`parityfs.chaos`**: Deterministic chaos fault-injection suite (`ChaosSuite`, `ChaosHttpTransport`, `ChaosConfig`, `ChaosRunReport`, `ChaosCampaignReport`, `KillTrigger`, `WireBitFlipRule`, `flip_bytes`, `flip_shard_bytes`, `corrupt_object_shards`) killing up to `m` shard servers mid-transfer, flipping random disk/silent/wire shard bytes, verifying over-budget failure safety, and checking post-fault recovery.
- **`parityfs.bench`**: Storage benchmark module (`run_storage_benchmarks`, `benchmark_fastcdc_dedup`, `benchmark_reed_solomon`) measuring FastCDC vs fixed-size deduplication ratios and Cauchy Reed-Solomon encode/decode/reconstruct throughput.
- **`parityfs.cli`**: Typer and Rich CLI (`parityfs`) exposing `cluster` (`init`, `start`, `stop`, `status`, `serve-node`), `put`, `get`, `ls`, `rm`, `scrub`, `gc`, and `bench`.
- **`parityfs.exceptions`**: Typed error hierarchy rooted at `ParityFSError` (`ChunkingError`, `CryptoError`, `InvalidKeyError`, `KeyNotFoundError`, `EnvelopeFormatError`, `AuthenticationError`, `ErasureError`, `InsufficientShardsError`, `SingularMatrixError`, `GF256ZeroDivisionError`, `CatalogError`, `InvalidManifestError`, `ObjectAlreadyExistsError`, `ObjectNotFoundError`, `VersionConflictError`, `ChunkConflictError`, `MissingChunkMetadataError`, `NodeNotFoundError`, `ClusterError`, `ShardNotFoundError`, `ShardCorruptError`, `ShardConflictError`, `CapacityExceededError`, `NodeUnavailableError`, `InsufficientNodesError`, `ScrubberError`, `GCError`, `ChaosError`).

## Architecture

```mermaid
flowchart LR
    CLI["parityfs CLI (Typer + Rich)"] --> Coord["ClusterCoordinator (Striped PUT/GET + Read-Repair)"]
    CLI --> Scrubber["BitRotScrubber (Deep Verify & Heal)"]
    CLI --> GC["MarkSweepReclaimer (Two-Phase GC)"]
    CLI --> Bench["parityfs.bench (FastCDC & RS Benchmarks)"]
    Coord --> Chunker["FastCDCChunker (64-bit Gear + Normalized Split)"]
    Chunker --> Crypto["KeyRing (Keyed BLAKE2b + ChaCha20-Poly1305 AEAD)"]
    Crypto --> Codec["ReedSolomonCodec (Cauchy GF(2^8) k+m)"]
    Codec --> Slice["build_manifest() & verify_manifest_integrity()"]
    Slice --> Catalog["MetadataCatalog (SQLite WAL)"]
    Coord -->|Parallel httpx| Nodes["ShardNodeServer Cluster (FastAPI + ShardStore)"]
    Scrubber --> Catalog
    Scrubber -->|Verify & Repair| Nodes
    GC --> Catalog
    GC -->|Guarded DELETE| Nodes
    Chaos["ChaosSuite (Mid-Transfer Kills & Bit-Flips)"] -->|Fault Injection| Coord
    Chaos -->|Server Kills & Corruptions| Nodes
    Catalog --> Meta[(manifests & manifest_chunks)]
    Catalog --> Chunks[(chunks & ref_count)]
    Catalog --> Shards[(shard_placements)]
    Catalog --> NodeReg[(nodes registry)]
    Catalog --> GCRuns[(gc_runs & gc_candidates)]
```

## Quick Start

### Setup & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python -m compileall -q .
pytest -q
parityfs --help
```

### CLI Workflow

```bash
# Initialize and start a 6-node RS(4, 2) cluster under ./cluster-data
parityfs cluster init -d ./cluster-data --nodes 6 --data-shards 4 --parity-shards 2
parityfs cluster start -d ./cluster-data
parityfs cluster status -d ./cluster-data

# Upload, list, and retrieve an object (supports '-' for stdin/stdout)
parityfs put -d ./cluster-data ./sample.bin datasets/sample.bin
parityfs ls -d ./cluster-data
parityfs get -d ./cluster-data datasets/sample.bin ./restored.bin

# Simulate 2 dead nodes (== m), verify degraded retrieval, restart, and scrub
parityfs cluster stop -d ./cluster-data --node node-0 --node node-4
parityfs get -d ./cluster-data datasets/sample.bin ./degraded.bin
parityfs cluster start -d ./cluster-data --node node-0 --node node-4
parityfs scrub -d ./cluster-data

# Soft-delete and reclaim chunks via two-phase GC after grace epoch
parityfs rm -d ./cluster-data datasets/sample.bin
parityfs gc -d ./cluster-data --advance-epoch --grace-epochs 1
parityfs cluster stop -d ./cluster-data
```

## Observed Benchmarks

Measured with `parityfs bench` (`seed=2026`, `2 MiB` base payload for FastCDC vs 16 KiB fixed chunking, and `256 KiB` blocks over `15` iterations for Cauchy Reed-Solomon with `m` simultaneous erasures) on macOS arm64 (Python 3.11.18):

### FastCDC vs Fixed-Size Deduplication

| Scenario | Chunker | Logical Bytes | Physical Bytes | Dedup Ratio | Byte Reuse | Throughput (MB/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `prepend_256b` | `fastcdc_16k` | 4,194,560 | 2,112,009 | 1.99x | 99.3% | 16.73 |
| `insert_127b_20pct` | `fastcdc_16k` | 4,194,431 | 2,104,659 | 1.99x | 99.6% | 16.71 |
| `delete_97b_25pct` | `fastcdc_16k` | 4,194,207 | 2,117,109 | 1.98x | 99.0% | 16.76 |
| `prepend_256b` | `fixed_16k` | 4,194,560 | 4,194,560 | 1.00x | 0.0% | 7019.22 |
| `insert_127b_20pct` | `fixed_16k` | 4,194,431 | 3,784,831 | 1.11x | 19.5% | 7270.44 |
| `delete_97b_25pct` | `fixed_16k` | 4,194,207 | 3,669,919 | 1.14x | 25.0% | 9354.24 |

### Cauchy Reed-Solomon Throughput (1 MB = 1,000,000 bytes)

| Profile `(k, m)` | Block Size | Iterations | Encode (MB/s) | Decode (MB/s) | Rebuild (MB/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(4, 2)` | 262,144 | 15 | 244.58 | 245.31 | 246.91 |
| `(8, 4)` | 262,144 | 15 | 118.18 | 118.98 | 119.05 |

Reproduce locally:

```bash
parityfs bench
python benchmarks/benchmark_storage.py
```

## Python API Examples

### Chaos Fault-Injection Suite

```python
import asyncio
import os
from pathlib import Path

from parityfs import (
    ChaosConfig,
    ChaosSuite,
    ChunkingConfig,
    ErasureConfig,
    KeyRing,
    MetadataCatalog,
    ShardNodeConfig,
    ShardNodeServer,
)


async def run_chaos_demo(root: Path) -> None:
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=512, avg_size=1024, max_size=4096)
    keyring = KeyRing.generate(key_id="chaos-dek")
    servers = [
        ShardNodeServer(ShardNodeConfig(node_id=f"node-{i}", data_dir=root / f"node-{i}"))
        for i in range(erasure.total_shards + 2)
    ]

    await asyncio.gather(*(s.start() for s in servers))
    try:
        with MetadataCatalog(root / "catalog.db") as catalog:
            for server in servers:
                catalog.register_node(server.to_node_record())

            suite = ChaosSuite(catalog, servers, keyring, erasure=erasure, chunking=chunking, seed=42)
            report = await suite.run_scenario(
                "chaos/sample.bin",
                os.urandom(32 * 1024),
                config=ChaosConfig(seed=42, max_killed_nodes=2, bitflip_shards_per_chunk=1),
            )
            assert report.put_succeeded and report.get_succeeded and report.data_verified
    finally:
        await asyncio.gather(*(s.stop() for s in servers if s.is_running))


asyncio.run(run_chaos_demo(Path("chaos-data")))
```

### FastCDC, AEAD Envelope, Cauchy RS & WAL Catalog

```python
import hashlib
import os
from pathlib import Path

from parityfs import (
    ChunkInput,
    ChunkingConfig,
    ErasureConfig,
    KeyRing,
    MetadataCatalog,
    NodeRecord,
    NodeStatus,
    ReedSolomonCodec,
    ShardPlacement,
    build_manifest,
    chunk_data,
    verify_manifest_integrity,
)

payload = os.urandom(128 * 1024)
chunking = ChunkingConfig(algorithm="fastcdc", min_size=4096, avg_size=16384, max_size=65536)
erasure = ErasureConfig(data_shards=4, parity_shards=2)
codec = ReedSolomonCodec.from_config(erasure)
keyring = KeyRing.generate(key_id="cluster-dek")

chunks = chunk_data(payload, chunking)
sealed_by_id = {}
shards_by_id = {}
chunk_inputs = []

for chunk in chunks:
    cid = keyring.compute_address(chunk.data)
    if cid not in sealed_by_id:
        sealed = keyring.seal_chunk(chunk.data, aad_context="dataset=sample")
        sealed_by_id[cid] = sealed
        shards_by_id[cid] = codec.encode(sealed.ciphertext)
    sealed = sealed_by_id[cid]
    chunk_inputs.append(
        ChunkInput(
            chunk_id=cid,
            raw_size=chunk.length,
            stored_size=sealed.stored_size,
            encryption=sealed.meta,
            shards=tuple(
                ShardPlacement(
                    shard_index=i,
                    is_parity=(i >= erasure.data_shards),
                    node_id=f"node-{i}",
                    shard_hash=hashlib.sha256(shard).hexdigest(),
                    size_bytes=len(shard),
                )
                for i, shard in enumerate(shards_by_id[cid])
            ),
        )
    )

manifest, descriptors = build_manifest(
    object_key="datasets/sample.bin",
    chunk_inputs=chunk_inputs,
    content_sha256=hashlib.sha256(payload).hexdigest(),
    erasure=erasure,
    chunking=chunking,
)
verify_manifest_integrity(manifest, {d.chunk_id: d for d in descriptors})

# Recover and authenticate a chunk even with 2 shards lost
first_desc = descriptors[0]
degraded = [None if i in (0, 4) else s for i, s in enumerate(shards_by_id[first_desc.chunk_id])]
recovered_ciphertext = codec.decode(degraded, original_size=first_desc.stored_size)
recovered_chunk = keyring.open_chunk(
    recovered_ciphertext,
    first_desc.encryption,
    chunk_id=first_desc.chunk_id,
    expected_aad_context="dataset=sample",
)
assert recovered_chunk == chunks[0].data

with MetadataCatalog(Path("catalog.db")) as catalog:
    for i in range(erasure.total_shards):
        catalog.register_node(
            NodeRecord(node_id=f"node-{i}", endpoint=f"http://127.0.0.1:{9100 + i}", status=NodeStatus.ONLINE)
        )
    committed = catalog.put_manifest(manifest, descriptors)
    print(committed.object_key, len(committed.chunks), catalog.get_stats().dedup_ratio)
```

### Async Multi-Node Cluster

```python
import asyncio
import os
from pathlib import Path

from parityfs import (
    BitRotScrubber,
    ChunkingConfig,
    ClusterCoordinator,
    ErasureConfig,
    KeyRing,
    MarkSweepReclaimer,
    MetadataCatalog,
    ShardNodeConfig,
    ShardNodeServer,
)


async def run_cluster_demo(root: Path) -> None:
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=1024, avg_size=4096, max_size=16384)
    keyring = KeyRing.generate(key_id="cluster-dek")
    servers = [
        ShardNodeServer(ShardNodeConfig(node_id=f"node-{i}", data_dir=root / f"node-{i}"))
        for i in range(erasure.total_shards)
    ]

    await asyncio.gather(*(s.start() for s in servers))
    try:
        with MetadataCatalog(root / "catalog.db") as catalog:
            for server in servers:
                catalog.register_node(server.to_node_record())

            payload = os.urandom(64 * 1024)
            async with ClusterCoordinator(
                catalog, keyring, erasure=erasure, chunking=chunking
            ) as coord:
                await coord.put_object("datasets/sample.bin", payload)

                # Simulate 2 dead nodes (== parity_shards) and verify degraded GET recovery
                await servers[0].stop()
                await servers[4].stop()
                recovered = await coord.get_object("datasets/sample.bin")
                assert recovered == payload

                # Restart nodes, run deep scrubber, then delete and reclaim via two-phase GC
                await servers[0].start()
                await servers[4].start()
                async with BitRotScrubber(catalog, keyring=keyring) as scrubber:
                    scrub_report = await scrubber.run_once()
                    assert scrub_report.repair_failures == 0

                await coord.delete_object("datasets/sample.bin")
                catalog.advance_epoch()
                async with MarkSweepReclaimer(catalog, grace_epochs=1) as reclaimer:
                    gc_report = await reclaimer.collect()
                    assert gc_report.tombstones_purged == 1
    finally:
        await asyncio.gather(*(s.stop() for s in servers if s.is_running))


asyncio.run(run_cluster_demo(Path("cluster-data")))
```
