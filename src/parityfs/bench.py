"""Storage benchmarks measuring FastCDC deduplication and Cauchy Reed-Solomon throughput."""

from __future__ import annotations

import hashlib
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from parityfs.chunking.fastcdc import Chunk, FastCDCChunker, FixedChunker
from parityfs.erasure.reed_solomon import ReedSolomonCodec


@dataclass(frozen=True, slots=True)
class DedupBenchmarkResult:
    """Measured FastCDC or fixed-size deduplication ratio and throughput."""

    scenario: str
    chunker_name: str
    logical_bytes: int
    physical_bytes: int
    dedup_ratio: float
    reuse_fraction: float
    throughput_mb_s: float
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class RSBenchmarkResult:
    """Measured Cauchy Reed-Solomon encode, decode, and reconstruct throughput."""

    data_shards: int
    parity_shards: int
    block_bytes: int
    iterations: int
    encode_mb_s: float
    decode_mb_s: float
    reconstruct_mb_s: float
    encode_ms: float
    decode_ms: float
    reconstruct_ms: float


@dataclass(frozen=True, slots=True)
class StorageBenchmarkReport:
    """Combined storage deduplication and Reed-Solomon benchmark results."""

    fastcdc_dedup: tuple[DedupBenchmarkResult, ...]
    reed_solomon: tuple[RSBenchmarkResult, ...]

    def to_dict(self) -> dict[str, list[dict[str, object]]]:
        """Convert benchmark results into JSON-serializable dictionaries."""
        return {
            "fastcdc_dedup": [asdict(r) for r in self.fastcdc_dedup],
            "reed_solomon": [asdict(r) for r in self.reed_solomon],
        }


def parse_rs_profile(raw: str) -> tuple[int, int]:
    """Parse a 'K:M' erasure profile string into validated (data, parity) counts."""
    parts = raw.split(":")
    if len(parts) != 2:
        raise ValueError(f"profile must be K:M, got {raw!r}")
    k, m = int(parts[0]), int(parts[1])
    if k < 1 or m < 1 or k + m > 255:
        raise ValueError(f"invalid RS profile ({k}, {m})")
    return k, m


def _chunk_metrics(original: list[Chunk], modified: list[Chunk]) -> tuple[float, float, int, int]:
    orig_digests = {hashlib.blake2b(c.data, digest_size=16).digest() for c in original}
    reused_bytes = sum(
        c.length
        for c in modified
        if hashlib.blake2b(c.data, digest_size=16).digest() in orig_digests
    )
    mod_total = sum(c.length for c in modified)
    reuse_fraction = reused_bytes / mod_total if mod_total else 1.0

    unique_sizes: dict[bytes, int] = {}
    logical_bytes = 0
    for chunk in (*original, *modified):
        logical_bytes += chunk.length
        digest = hashlib.blake2b(chunk.data, digest_size=16).digest()
        unique_sizes.setdefault(digest, chunk.length)
    physical_bytes = sum(unique_sizes.values())
    dedup_ratio = logical_bytes / physical_bytes if physical_bytes else 1.0
    return dedup_ratio, reuse_fraction, logical_bytes, physical_bytes


def benchmark_fastcdc_dedup(
    *,
    payload_bytes: int = 2 * 1024 * 1024,
    seed: int = 2026,
) -> list[DedupBenchmarkResult]:
    """Measure deduplication ratio and throughput for FastCDC vs fixed chunking."""
    if payload_bytes < 1:
        raise ValueError("payload_bytes must be >= 1")

    rng = random.Random(seed)
    base = rng.randbytes(payload_bytes)
    edits: list[tuple[str, bytes]] = [
        ("prepend_256b", rng.randbytes(256) + base),
        (
            "insert_127b_20pct",
            base[: payload_bytes // 5] + rng.randbytes(127) + base[payload_bytes // 5 :],
        ),
        (
            "delete_97b_25pct",
            base[: payload_bytes // 4] + base[payload_bytes // 4 + 97 :],
        ),
    ]

    chunkers: list[tuple[str, FastCDCChunker | FixedChunker]] = [
        ("fastcdc_16k", FastCDCChunker(min_size=4096, avg_size=16384, max_size=65536)),
        ("fixed_16k", FixedChunker(chunk_size=16384)),
    ]

    results: list[DedupBenchmarkResult] = []
    for chunker_name, chunker in chunkers:
        chunker.chunk(base[: min(len(base), 65536)])
        t0 = time.perf_counter()
        orig_chunks = chunker.chunk(base)
        base_elapsed = time.perf_counter() - t0
        if b"".join(c.data for c in orig_chunks) != base:
            raise AssertionError("lossless chunking verification failed on base payload")

        for scenario, modified in edits:
            t1 = time.perf_counter()
            mod_chunks = chunker.chunk(modified)
            mod_elapsed = time.perf_counter() - t1
            if b"".join(c.data for c in mod_chunks) != modified:
                raise AssertionError(f"lossless chunking verification failed on {scenario}")

            dedup_ratio, reuse_fraction, logical_bytes, physical_bytes = _chunk_metrics(
                orig_chunks, mod_chunks
            )
            elapsed = max(base_elapsed + mod_elapsed, 1e-9)
            throughput_mb_s = (logical_bytes / 1_000_000.0) / elapsed
            results.append(
                DedupBenchmarkResult(
                    scenario=scenario,
                    chunker_name=chunker_name,
                    logical_bytes=logical_bytes,
                    physical_bytes=physical_bytes,
                    dedup_ratio=dedup_ratio,
                    reuse_fraction=reuse_fraction,
                    throughput_mb_s=throughput_mb_s,
                    elapsed_seconds=elapsed,
                )
            )

    return results


def benchmark_reed_solomon(
    profiles: Sequence[tuple[int, int]] | None = None,
    *,
    block_bytes: int = 256 * 1024,
    iterations: int = 15,
    seed: int = 2026,
) -> list[RSBenchmarkResult]:
    """Measure Cauchy Reed-Solomon encode, m-erasure decode, and reconstruct MB/s."""
    if block_bytes < 1:
        raise ValueError("block_bytes must be >= 1")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    active_profiles = list(profiles) if profiles else [(4, 2), (8, 4)]
    payload = random.Random(seed).randbytes(block_bytes)
    results: list[RSBenchmarkResult] = []

    for k, m in active_profiles:
        codec = ReedSolomonCodec(data_shards=k, parity_shards=m)
        shards = codec.encode(payload)
        erased: list[bytes | None] = [
            None if idx < m else shard for idx, shard in enumerate(shards)
        ]

        if codec.decode(erased, original_size=block_bytes) != payload:
            raise AssertionError(f"RS({k}, {m}) decode verification failed")
        if codec.reconstruct(erased) != shards:
            raise AssertionError(f"RS({k}, {m}) reconstruct verification failed")

        t0 = time.perf_counter()
        for _ in range(iterations):
            encoded = codec.encode(payload)
            if len(encoded) != k + m:
                raise AssertionError("unexpected shard count")
        encode_elapsed = max(time.perf_counter() - t0, 1e-9)

        t1 = time.perf_counter()
        for _ in range(iterations):
            decoded = codec.decode(erased, original_size=block_bytes)
            if len(decoded) != block_bytes:
                raise AssertionError("unexpected decoded length")
        decode_elapsed = max(time.perf_counter() - t1, 1e-9)

        t2 = time.perf_counter()
        for _ in range(iterations):
            rebuilt = codec.reconstruct(erased)
            if len(rebuilt) != k + m:
                raise AssertionError("unexpected reconstructed shard count")
        reconstruct_elapsed = max(time.perf_counter() - t2, 1e-9)

        total_mb = (block_bytes * iterations) / 1_000_000.0
        results.append(
            RSBenchmarkResult(
                data_shards=k,
                parity_shards=m,
                block_bytes=block_bytes,
                iterations=iterations,
                encode_mb_s=total_mb / encode_elapsed,
                decode_mb_s=total_mb / decode_elapsed,
                reconstruct_mb_s=total_mb / reconstruct_elapsed,
                encode_ms=(encode_elapsed * 1000.0) / iterations,
                decode_ms=(decode_elapsed * 1000.0) / iterations,
                reconstruct_ms=(reconstruct_elapsed * 1000.0) / iterations,
            )
        )

    return results


def run_storage_benchmarks(
    *,
    payload_kb: int = 2048,
    rs_kb: int = 256,
    rs_iterations: int = 15,
    profiles: Sequence[tuple[int, int]] | None = None,
    seed: int = 2026,
    quick: bool = False,
) -> StorageBenchmarkReport:
    """Run FastCDC deduplication and Cauchy Reed-Solomon benchmarks."""
    eff_payload_kb = 512 if quick else payload_kb
    eff_rs_kb = 64 if quick else rs_kb
    eff_iters = 5 if quick else rs_iterations
    if eff_payload_kb < 1:
        raise ValueError("payload_kb must be >= 1")
    if eff_rs_kb < 1:
        raise ValueError("rs_kb must be >= 1")
    if eff_iters < 1:
        raise ValueError("rs_iterations must be >= 1")

    dedup = tuple(benchmark_fastcdc_dedup(payload_bytes=eff_payload_kb * 1024, seed=seed))
    rs = tuple(
        benchmark_reed_solomon(
            profiles,
            block_bytes=eff_rs_kb * 1024,
            iterations=eff_iters,
            seed=seed,
        )
    )
    return StorageBenchmarkReport(fastcdc_dedup=dedup, reed_solomon=rs)
