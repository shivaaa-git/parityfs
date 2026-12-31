"""Storage benchmarks measuring FastCDC dedup ratio and RS encode/decode throughput."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from parityfs.bench import (
        DedupBenchmarkResult,
        RSBenchmarkResult,
        benchmark_fastcdc_dedup,
        benchmark_reed_solomon,
        parse_rs_profile,
        run_storage_benchmarks,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from parityfs.bench import (
        DedupBenchmarkResult,
        RSBenchmarkResult,
        benchmark_fastcdc_dedup,
        benchmark_reed_solomon,
        parse_rs_profile,
        run_storage_benchmarks,
    )


def _parse_profile(raw: str) -> tuple[int, int]:
    try:
        return parse_rs_profile(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _print_report(
    dedup_results: list[DedupBenchmarkResult] | tuple[DedupBenchmarkResult, ...],
    rs_results: list[RSBenchmarkResult] | tuple[RSBenchmarkResult, ...],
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

    try:
        report = run_storage_benchmarks(
            payload_kb=args.payload_kb,
            rs_kb=args.rs_kb,
            rs_iterations=args.rs_iterations,
            profiles=args.profiles,
            seed=args.seed,
            quick=args.quick,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        _print_report(report.fastcdc_dedup, report.reed_solomon)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
