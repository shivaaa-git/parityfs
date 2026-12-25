from __future__ import annotations

import hashlib
import io
import random
import statistics
from pathlib import Path

import pytest

from parityfs.chunking.fastcdc import (
    GEAR_TABLE,
    Chunk,
    FastCDCChunker,
    FixedChunker,
    chunk_data,
    fastcdc_chunk,
    fixed_chunk,
    iter_chunk_data,
)
from parityfs.exceptions import ChunkingError, ParityFSError
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.metadata.manifest import ChunkInput, build_manifest, verify_manifest_integrity
from parityfs.models import ChunkingConfig, ErasureConfig, NodeRecord, NodeStatus


def _sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dedup_metrics(original: list[Chunk], modified: list[Chunk]) -> tuple[float, float]:
    """Return (reused_byte_fraction_of_modified, combined_dedup_ratio)."""
    orig_digests = {_sha256_bytes(chunk.data) for chunk in original}
    reused_bytes = sum(
        chunk.length for chunk in modified if _sha256_bytes(chunk.data) in orig_digests
    )
    total_mod_bytes = sum(chunk.length for chunk in modified)
    reuse_fraction = reused_bytes / total_mod_bytes if total_mod_bytes else 1.0

    unique_sizes: dict[bytes, int] = {}
    logical_bytes = 0
    for chunk in (*original, *modified):
        logical_bytes += chunk.length
        unique_sizes.setdefault(_sha256_bytes(chunk.data), chunk.length)
    physical_bytes = sum(unique_sizes.values())
    dedup_ratio = logical_bytes / physical_bytes if physical_bytes else 1.0
    return reuse_fraction, dedup_ratio


def _assert_contiguous_lossless(chunks: list[Chunk], expected: bytes) -> None:
    assert b"".join(chunk.data for chunk in chunks) == expected
    expected_offset = 0
    for chunk in chunks:
        assert chunk.offset == expected_offset
        assert chunk.length == len(chunk.data)
        assert chunk.end == chunk.offset + chunk.length
        expected_offset += chunk.length
    assert expected_offset == len(expected)


def test_gear_table_has_256_valid_non_degenerate_64bit_entries() -> None:
    assert len(GEAR_TABLE) == 256
    assert len(set(GEAR_TABLE)) == 256
    mask64 = (1 << 64) - 1
    for value in GEAR_TABLE:
        assert isinstance(value, int)
        assert 0 < value <= mask64
        # Guard against constant-byte fixed points across top >= 8 bits
        assert (((-value) & mask64) >> 56) != 0


def test_chunker_configuration_validation_and_errors() -> None:
    assert issubclass(ChunkingError, ParityFSError)
    assert issubclass(ChunkingError, ValueError)

    with pytest.raises(ChunkingError):
        FastCDCChunker(min_size=0, avg_size=256, max_size=1024)
    with pytest.raises(ChunkingError):
        FastCDCChunker(min_size=2048, avg_size=1024, max_size=4096)
    with pytest.raises(ChunkingError):
        FastCDCChunker(min_size=256, avg_size=8192, max_size=4096)
    with pytest.raises(ChunkingError):
        FastCDCChunker(min_size=256, avg_size=1024, max_size=4096, normalization=4)
    with pytest.raises(ChunkingError):
        FastCDCChunker(min_size=256, avg_size=1024, max_size=4096, normalization=-1)
    with pytest.raises(ChunkingError):
        FastCDCChunker(min_size=True, avg_size=1024, max_size=4096)
    with pytest.raises(ChunkingError):
        FastCDCChunker(gear_table=(1, 2, 3))
    with pytest.raises(ChunkingError):
        FastCDCChunker(gear_table=[1 << 64] * 256)

    with pytest.raises(ChunkingError):
        FastCDCChunker.from_config(ChunkingConfig(algorithm="fixed"))

    with pytest.raises(ChunkingError):
        FixedChunker(chunk_size=0)
    with pytest.raises(ChunkingError):
        FixedChunker(chunk_size=True)

    chunker = FastCDCChunker(min_size=256, avg_size=1024, max_size=4096)
    with pytest.raises(TypeError):
        chunker.chunk("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(ChunkingError):
        chunker.find_cut_point(b"abcdef", start=-1)
    with pytest.raises(ChunkingError):
        chunker.find_cut_point(b"abcdef", start=7)
    with pytest.raises(ChunkingError):
        chunker.find_cut_point(b"abcdef", start=True)
    with pytest.raises(ChunkingError):
        list(chunker.chunk_stream(io.BytesIO(b"abcdef"), read_size=0))
    with pytest.raises(ChunkingError):
        list(FixedChunker(chunk_size=256).chunk_stream(io.BytesIO(b"abcdef"), read_size=0))


def test_empty_and_small_inputs_across_buffer_types() -> None:
    chunker = FastCDCChunker(min_size=256, avg_size=1024, max_size=4096)
    assert chunker.chunk(b"") == []
    assert list(chunker.chunk_stream(io.BytesIO(b""))) == []

    rng = random.Random(101)
    for size in (1, 17, 255, 256, 257, 1024):
        payload = rng.randbytes(size)
        chunks_bytes = chunker.chunk(payload)
        chunks_ba = chunker.chunk(bytearray(payload))
        chunks_mv = chunker.chunk(memoryview(payload))

        _assert_contiguous_lossless(chunks_bytes, payload)
        assert chunks_bytes == chunks_ba == chunks_mv

        for chunk in chunks_bytes[:-1]:
            assert 256 <= chunk.length <= 4096
        assert 1 <= chunks_bytes[-1].length <= 4096


def test_fastcdc_enforces_bounds_and_normalized_distribution() -> None:
    rng = random.Random(2026)
    payload = rng.randbytes(512 * 1024)

    nc2 = FastCDCChunker(min_size=1024, avg_size=4096, max_size=16384, normalization=2)
    nc0 = FastCDCChunker(min_size=1024, avg_size=4096, max_size=16384, normalization=0)

    assert nc2.min_size < nc2.normal_size < nc2.max_size
    assert nc2.mask_s.bit_count() > nc2.mask_l.bit_count()

    chunks_nc2 = nc2.chunk(payload)
    chunks_nc0 = nc0.chunk(payload)
    _assert_contiguous_lossless(chunks_nc2, payload)
    _assert_contiguous_lossless(chunks_nc0, payload)

    body_nc2 = [c.length for c in chunks_nc2[:-1]]
    body_nc0 = [c.length for c in chunks_nc0[:-1]]
    assert all(1024 <= length <= 16384 for length in body_nc2)
    assert 1 <= chunks_nc2[-1].length <= 16384

    mean_nc2 = statistics.mean(body_nc2)
    assert 3200 <= mean_nc2 <= 5000
    # Normalized chunking tightens chunk length variance vs unnormalized CDC
    assert statistics.stdev(body_nc2) < statistics.stdev(body_nc0)


def test_fastcdc_handles_equal_bounds_non_pow2_and_constant_runs() -> None:
    rng = random.Random(7)
    payload = rng.randbytes(50_000)

    # Degenerate equal bounds behave cleanly as exact fixed-size splitting
    equal_chunker = FastCDCChunker(min_size=4096, avg_size=4096, max_size=4096)
    equal_chunks = equal_chunker.chunk(payload)
    _assert_contiguous_lossless(equal_chunks, payload)
    assert [c.length for c in equal_chunks[:-1]] == [4096] * 12
    assert equal_chunks[-1].length == 50_000 - 12 * 4096

    # Non-power-of-two thresholds keep empirical mean close to avg_size
    large_payload = rng.randbytes(400_000)
    non_pow2 = FastCDCChunker(min_size=1000, avg_size=5000, max_size=20000, normalization=2)
    non_pow2_chunks = non_pow2.chunk(large_payload)
    _assert_contiguous_lossless(non_pow2_chunks, large_payload)
    body = [c.length for c in non_pow2_chunks[:-1]]
    assert all(1000 <= length <= 20000 for length in body)
    assert 4000 <= statistics.mean(body) <= 6200

    # Constant byte runs hit max_size cleanly and deduplicate to a single full block
    zeros = b"\x00" * (16384 * 4 + 321)
    zero_chunks = FastCDCChunker(min_size=1024, avg_size=4096, max_size=16384).chunk(zeros)
    _assert_contiguous_lossless(zero_chunks, zeros)
    assert [c.length for c in zero_chunks] == [16384, 16384, 16384, 16384, 321]
    assert len({c.data for c in zero_chunks[:-1]}) == 1


def test_determinism_streaming_and_append_stability() -> None:
    rng = random.Random(99)
    payload = rng.randbytes(256 * 1024)
    chunker = FastCDCChunker(min_size=1024, avg_size=4096, max_size=16384)

    first = chunker.chunk(payload)
    second = fastcdc_chunk(payload, min_size=1024, avg_size=4096, max_size=16384)
    assert first == second

    for read_size in (137, 4096, 16384, 131072):
        streamed = list(chunker.chunk_stream(io.BytesIO(payload), read_size=read_size))
        assert streamed == first

    fixed = FixedChunker(chunk_size=4096)
    assert list(fixed.chunk_stream(io.BytesIO(payload), read_size=777)) == fixed.chunk(payload)

    assert chunker.find_cut_point(b"", start=0) == 0
    assert chunker.find_cut_point(payload, start=len(payload)) == 0

    custom_gear = tuple((value ^ 0xA5A5A5A5A5A5A5A5) for value in GEAR_TABLE)
    custom_chunks = FastCDCChunker(
        min_size=1024, avg_size=4096, max_size=16384, gear_table=custom_gear
    ).chunk(payload)
    _assert_contiguous_lossless(custom_chunks, payload)
    assert custom_chunks != first

    appended = payload + rng.randbytes(64 * 1024)
    appended_chunks = chunker.chunk(appended)
    _assert_contiguous_lossless(appended_chunks, appended)

    stable_prefix = [c for c in first if c.end <= len(payload) - chunker.max_size]
    assert appended_chunks[: len(stable_prefix)] == stable_prefix


def test_fastcdc_preserves_dedup_after_prepend_compared_to_fixed_chunking() -> None:
    rng = random.Random(314159)
    original = rng.randbytes(512 * 1024)

    chunker = FastCDCChunker(min_size=1024, avg_size=4096, max_size=16384)
    orig_cdc = chunker.chunk(original)
    orig_fixed = fixed_chunk(original, chunk_size=4096)

    for prepend_len in (13, 1024, 5119):
        prepended = rng.randbytes(prepend_len) + original
        mod_cdc = chunker.chunk(prepended)
        mod_fixed = fixed_chunk(prepended, chunk_size=4096)

        _assert_contiguous_lossless(mod_cdc, prepended)
        _assert_contiguous_lossless(mod_fixed, prepended)

        cdc_reuse, cdc_ratio = _dedup_metrics(orig_cdc, mod_cdc)
        fixed_reuse, fixed_ratio = _dedup_metrics(orig_fixed, mod_fixed)

        assert fixed_reuse < 0.05
        assert fixed_ratio < 1.05
        assert cdc_reuse >= 0.90
        assert cdc_ratio >= 1.80
        assert cdc_reuse > fixed_reuse + 0.85


def test_fastcdc_preserves_dedup_after_insert_and_delete_compared_to_fixed_chunking() -> None:
    rng = random.Random(271828)
    original = rng.randbytes(512 * 1024)

    # Also exercise the default (4 KiB / 16 KiB / 64 KiB) FastCDC profile
    chunker = FastCDCChunker()
    orig_cdc = chunker.chunk(original)
    orig_fixed = fixed_chunk(original, chunk_size=16384)

    # Insert 127 bytes at 20% offset: fixed loses ~80% of bytes after edit; FastCDC resyncs
    insert_pos = len(original) // 5
    inserted = original[:insert_pos] + rng.randbytes(127) + original[insert_pos:]
    ins_cdc = chunker.chunk(inserted)
    ins_fixed = fixed_chunk(inserted, chunk_size=16384)

    cdc_ins_reuse, cdc_ins_ratio = _dedup_metrics(orig_cdc, ins_cdc)
    fixed_ins_reuse, fixed_ins_ratio = _dedup_metrics(orig_fixed, ins_fixed)

    assert fixed_ins_reuse <= 0.25
    assert cdc_ins_reuse >= 0.90
    assert cdc_ins_ratio > fixed_ins_ratio + 0.50

    # Delete 97 bytes at 25% offset
    del_pos = len(original) // 4
    deleted = original[:del_pos] + original[del_pos + 97 :]
    del_cdc = chunker.chunk(deleted)
    del_fixed = fixed_chunk(deleted, chunk_size=16384)

    cdc_del_reuse, cdc_del_ratio = _dedup_metrics(orig_cdc, del_cdc)
    fixed_del_reuse, _ = _dedup_metrics(orig_fixed, del_fixed)

    assert fixed_del_reuse <= 0.30
    assert cdc_del_reuse >= 0.90
    assert cdc_del_ratio >= 1.80


def test_chunk_data_dispatch_and_manifest_catalog_integration(tmp_path: Path) -> None:
    rng = random.Random(42)
    base_data = rng.randbytes(256 * 1024)
    edited_data = rng.randbytes(77) + base_data

    cdc_cfg = ChunkingConfig(algorithm="fastcdc", min_size=1024, avg_size=4096, max_size=16384)
    fixed_cfg = ChunkingConfig(algorithm="fixed", min_size=1024, avg_size=4096, max_size=16384)

    cdc_chunks = list(iter_chunk_data(base_data, cdc_cfg))
    assert cdc_chunks == chunk_data(base_data, cdc_cfg)
    assert [c.length for c in chunk_data(base_data, fixed_cfg)] == [4096] * 64

    erasure = ErasureConfig(data_shards=2, parity_shards=1)

    with MetadataCatalog(tmp_path / "catalog.db") as catalog:
        for i in range(3):
            catalog.register_node(
                NodeRecord(
                    node_id=f"node-{i}",
                    endpoint=f"http://127.0.0.1:{9100 + i}",
                    status=NodeStatus.ONLINE,
                )
            )

        for key, payload in (("base.bin", base_data), ("prepended.bin", edited_data)):
            chunks = chunk_data(payload, cdc_cfg)
            inputs = [
                ChunkInput(
                    chunk_id=_sha256_hex(chunk.data),
                    raw_size=chunk.length,
                    raw_digest=_sha256_hex(chunk.data),
                )
                for chunk in chunks
            ]
            manifest, descriptors = build_manifest(
                object_key=key,
                chunk_inputs=inputs,
                content_sha256=_sha256_hex(payload),
                erasure=erasure,
                chunking=cdc_cfg,
            )
            verify_manifest_integrity(manifest, {d.chunk_id: d for d in descriptors})
            catalog.put_manifest(manifest, descriptors)

        stats = catalog.get_stats()
        assert stats.active_objects == 2
        assert stats.dedup_ratio >= 1.80
