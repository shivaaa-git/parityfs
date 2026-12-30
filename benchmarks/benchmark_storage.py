"""Storage benchmarks measuring FastCDC dedup ratio and RS encode/decode throughput."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    from parityfs.chunking.fastcdc import Chunk, FastCDCChunker, FixedChunker
    from parityfs.erasure.reed_solomon import ReedSolomonCodec
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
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
        # Warmup once before timing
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
    profiles: list[tuple[int, int]] | None = None,
    *,
    block_bytes: int = 256 * 1024,
    iterations: int = 15,
    seed: int = 2026,
) -> list[RSBenchmarkResult]:
    """Measure Cauchy Reed-Solomon encode, m-erasure decode, and reconstruct MB/s."""
    active_profiles = profiles or [(4, 2), (8, 4)]
    payload = random.Random(seed).randbytes(block_bytes)
    results: list[RSBenchmarkResult] = []

    for k, m in active_profiles:
        codec = ReedSolomonCodec(data_shards=k, parity_shards=m)
        shards = codec.encode(payload)
        erased: list[bytes | None] = [
            None if idx < m else shard for idx, shard in enumerate(shards)
        ]

        # Warmup and correctness validation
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


def _parse_profile(raw: str) -> tuple[int, int]:
    parts = raw.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"profile must be K:M, got {raw!r}")
    k, m = int(parts[0]), int(parts[1])
    if k < 1 or m < 1 or k + m > 255:
        raise argparse.ArgumentTypeError(f"invalid RS profile ({k}, {m})")
    return k, m


def _print_report(
    dedup_results: list[DedupBenchmarkResult],
    rs_results: list[RSBenchmarkResult],
) -> None:
    print("FastCDC vs Fixed-Size Deduplication")
    print(
        f"{'Scenario':<20} {'Chunker':<13} {'Logical':>10} {'Physical':>10} "
        f"{'Ratio':>8} {'Reuse':>8} {'MB/s':>9}"
    )
    print("-" * 84)
    for row in dedup_results:
        print(
            f"{row.scenario:<20} {row.chunker_name:<13} {row.logical_bytes:>10} "
            f"{row.physical_bytes:>10} {row.dedup_ratio:>7.2f}x {row.reuse_fraction * 100:>6.1f}% "
            f"{row.throughput_mb_s:>8.2f}"
        )

    print()
    print("Cauchy Reed-Solomon Throughput (1 MB = 1,000,000 bytes)")
    print(
        f"{'Profile':<10} {'Block':>10} {'Iters':>6} "
        f"{'Encode MB/s':>13} {'Decode MB/s':>13} {'Rebuild MB/s':>14}"
    )
    print("-" * 72)
    for row in rs_results:
        profile = f"({row.data_shards},{row.parity_shards})"
        print(
            f"{profile:<10} {row.block_bytes:>10} {row.iterations:>6} "
            f"{row.encode_mb_s:>13.2f} {row.decode_mb_s:>13.2f} {row.reconstruct_mb_s:>14.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint running storage deduplication and erasure benchmarks."""
    parser = argparse.ArgumentParser(description="ParityFS storage and erasure coding benchmarks")
    parser.add_argument("--payload-kb", type=int, default=2048, help="Base FastCDC payload size in KiB")
    parser.add_argument("--rs-kb", type=int, default=256, help="Reed-Solomon block size in KiB")
    parser.add_argument("--rs-iterations", type=int, default=15, help="Iterations per RS benchmark")
    parser.add_argument(
        "--profiles",
        nargs="+",
        type=_parse_profile,
        default=[(4, 2), (8, 4)],
        help="Reed-Solomon profiles as K:M pairs",
    )
    parser.add_argument("--seed", type=int, default=2026, help="PRNG seed for synthetic payloads")
    parser.add_argument("--quick", action="store_true", help="Run smaller fast smoke sizes")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    payload_kb = 512 if args.quick else args.payload_kb
    rs_kb = 64 if args.quick else args.rs_kb
    rs_iters = 5 if args.quick else args.rs_iterations
    if payload_kb < 1:
        parser.error("--payload-kb must be >= 1")
    if rs_kb < 1:
        parser.error("--rs-kb must be >= 1")
    if rs_iters < 1:
        parser.error("--rs-iterations must be >= 1")

    dedup_results = benchmark_fastcdc_dedup(
        payload_bytes=payload_kb * 1024,
        seed=args.seed,
    )
    rs_results = benchmark_reed_solomon(
        args.profiles,
        block_bytes=rs_kb * 1024,
        iterations=rs_iters,
        seed=args.seed,
    )

    if args.json:
        payload = {
            "fastcdc_dedup": [asdict(r) for r in dedup_results],
            "reed_solomon": [asdict(r) for r in rs_results],
        }
        print(json.dumps(payload, indent=2))
    else:
        _print_report(dedup_results, rs_results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
