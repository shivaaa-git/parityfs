# ParityFS

Experimental local-cluster object store prototype combining FastCDC content-defined chunking, keyed BLAKE2b deduplication, ChaCha20-Poly1305 AEAD envelopes, systematic Cauchy Reed-Solomon `(k, m)` erasure coding, async FastAPI shard servers, periodic bit-rot scrubbing, two-phase mark-and-sweep GC, and seeded fault injection.

> **Current Scope:** ParityFS runs end-to-end across in-process or local-host `ShardNodeServer` FastAPI instances, backed by a **single centralized SQLite WAL catalog (`MetadataCatalog`)**. There is no distributed consensus (Raft/Paxos), gossip membership, multi-coordinator locking, or CLI entrypoint on this branch.

## Setup, Tests & Benchmarks

Requires Python 3.11+.

```bash
git clone https://github.com/shivaaa-git/parityfs.git
cd parityfs
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest -q
python benchmarks/benchmark_storage.py
```

### Observed Local Benchmark Snapshot

Run via `python benchmarks/benchmark_storage.py` on `Darwin arm64` (`Python 3.11.18`):
- **FastCDC 16 KiB** (`prepend_256b` / `insert_127b` / `delete_97b`): `1.98x-1.99x` dedup ratio (`99.0%-99.6%` chunk reuse) at `~15.0 MB/s` in pure Python (vs. `1.00x-1.14x` / `0%-25%` reuse for fixed 16 KiB chunking at `4,191-5,591 MB/s`).
- **Cauchy Reed-Solomon**: `(4, 2)` at `~224 MB/s` encode / `~225 MB/s` decode / `~222 MB/s` rebuild; `(8, 4)` at `~108-109 MB/s` across 256 KiB blocks.

## Architecture & Module Map

```mermaid
flowchart LR
    Client["ClusterCoordinator"] --> Chunk["FastCDC + KeyRing AEAD"]
    Chunk --> RS["Cauchy RS (k, m)"]
    RS --> Nodes["ShardNodeServer (FastAPI)"]
    Client --> Catalog["MetadataCatalog (SQLite WAL)"]
    Scrub["BitRotScrubber / MarkSweepReclaimer"] --> Catalog
    Scrub --> Nodes
```

| Package | What It Implements |
| --- | --- |
| `parityfs.chunking.fastcdc` | 64-bit Gear rolling-hash chunker (`FastCDCChunker`), bounded-memory stream chunking, fixed baseline |
| `parityfs.crypto.envelope` | ChaCha20-Poly1305 AEAD sealing (`PFSE` v1 envelope), HKDF subkeys, keyed BLAKE2b dedup addressing, `KeyRing` rotation |
| `parityfs.erasure` | GF(2^8) table arithmetic (`0x11D`) and systematic Cauchy Reed-Solomon `(k, m)` encoding/decoding |
| `parityfs.metadata` | SQLite WAL `MetadataCatalog` (manifests, ref-counted chunks, shard placements, GC checkpoints) & canonical manifest verification |
| `parityfs.cluster` | Async FastAPI `ShardNodeServer` stores + `ClusterCoordinator` HRW placement, parallel `httpx` striping, and read-repair |
| `parityfs.scrubber` & `parityfs.gc` | Background SHA-256 bit-rot verification/healing, dead-node evacuation, and two-phase grace-epoch GC (`MarkSweepReclaimer`) |
| `parityfs.chaos` | `ChaosSuite` & `ChaosHttpTransport` injecting mid-transfer `PUT`/`GET` kills and disk/silent/wire bit-flips |

## Cluster Smoke Example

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

                # Stop 2 nodes (== parity_shards) and verify degraded RS reconstruction
                await servers[0].stop()
                await servers[4].stop()
                assert await coord.get_object("datasets/sample.bin") == payload

                # Restart nodes, scrub/heal, then delete and reclaim via two-phase GC
                await servers[0].start()
                await servers[4].start()
                async with BitRotScrubber(catalog, keyring=keyring) as scrubber:
                    assert (await scrubber.run_once()).repair_failures == 0

                await coord.delete_object("datasets/sample.bin")
                catalog.advance_epoch()
                async with MarkSweepReclaimer(catalog, grace_epochs=1) as reclaimer:
                    assert (await reclaimer.collect()).tombstones_purged == 1
    finally:
        await asyncio.gather(*(s.stop() for s in servers if s.is_running))


asyncio.run(run_cluster_demo(Path("cluster-data")))
```

## Explicit Non-Guarantees

- **Centralized Metadata SPOF:** All manifests, reference counts, and placements sit in a single local SQLite WAL file (`MetadataCatalog`); concurrent multi-coordinator writers or distributed metadata replication are unsupported.
- **No Consensus or Auto-Discovery:** Nodes must be registered explicitly in `MetadataCatalog`.
- **Pure-Python FastCDC Overhead:** Gear-hash rolling operates in Python (`~15 MB/s`), not C/Rust.

MIT License. See [LICENSE](LICENSE).
