"""FastCDC 64-bit Gear rolling-hash content-defined chunker and fixed-size chunker."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import BinaryIO, TypeAlias

from parityfs.exceptions import ChunkingError
from parityfs.models import ChunkingConfig

BufferLike: TypeAlias = bytes | bytearray | memoryview

DEFAULT_MIN_SIZE = 4096
DEFAULT_AVG_SIZE = 16384
DEFAULT_MAX_SIZE = 65536
DEFAULT_NORMALIZATION = 2
DEFAULT_STREAM_READ_SIZE = 1024 * 1024

_MASK64 = (1 << 64) - 1
_GEAR_WINDOW_BYTES = 64
_SPLITMIX64_INCREMENT = 0x9E3779B97F4A7C15
_SPLITMIX64_MUL1 = 0xBF58476D1CE4E5B9
_SPLITMIX64_MUL2 = 0x94D049BB133111EB


def _build_gear_table(seed: int = _SPLITMIX64_INCREMENT) -> tuple[int, ...]:
    """Generate a deterministic 256-entry 64-bit Gear lookup table.

    Rejects zero and any value whose two's-complement negation has zeroed top
    8 bits so uniform single-byte runs cannot collapse into constant-byte cuts.
    """
    state = seed & _MASK64
    entries: list[int] = []
    seen: set[int] = set()

    while len(entries) < 256:
        state = (state + _SPLITMIX64_INCREMENT) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * _SPLITMIX64_MUL1) & _MASK64
        z = ((z ^ (z >> 27)) * _SPLITMIX64_MUL2) & _MASK64
        z = (z ^ (z >> 31)) & _MASK64
        if z == 0 or (((-z) & _MASK64) >> 56) == 0 or z in seen:
            continue
        seen.add(z)
        entries.append(z)

    return tuple(entries)


GEAR_TABLE: tuple[int, ...] = _build_gear_table()


@dataclass(frozen=True, slots=True)
class Chunk:
    """Immutable byte slice emitted by a content-defined or fixed chunker."""

    offset: int
    length: int
    data: bytes

    @property
    def end(self) -> int:
        """Exclusive ending byte offset of this chunk in the source stream."""
        return self.offset + self.length


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ChunkingError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_gear_table(gear_table: Sequence[int] | None) -> tuple[int, ...]:
    if gear_table is None:
        return GEAR_TABLE
    if len(gear_table) != 256:
        raise ChunkingError(f"gear_table must have exactly 256 entries, got {len(gear_table)}")
    validated: list[int] = []
    for index, entry in enumerate(gear_table):
        if isinstance(entry, bool) or not isinstance(entry, int) or not (0 <= entry <= _MASK64):
            raise ChunkingError(
                f"gear_table[{index}] must be an unsigned 64-bit int, got {entry!r}"
            )
        validated.append(entry)
    return tuple(validated)


def _normalize_buffer(data: BufferLike) -> bytes | bytearray | memoryview:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"expected bytes-like object (bytes, bytearray, memoryview), got {type(data).__name__}")
    if isinstance(data, memoryview) and data.format != "B":
        return data.cast("B")
    return data


def _slice_bytes(buf: bytes | bytearray | memoryview, start: int, end: int) -> bytes | bytearray:
    if start >= end:
        return b""
    if isinstance(buf, memoryview):
        return buf[start:end].tobytes()
    return buf[start:end]


def _top_bit_mask(bit_count: int) -> int:
    return ((1 << bit_count) - 1) << (64 - bit_count)


def _expected_chunk_length(
    min_size: int,
    normal_size: int,
    max_size: int,
    p_small: float,
    p_large: float,
) -> float:
    """Compute exact expected chunk length under two-phase normalized Gear cuts."""
    q_small = 1.0 - p_small
    q_large = 1.0 - p_large
    phase1_len = max(0, normal_size - min_size)
    phase2_len = max(0, max_size - normal_size)

    tail1 = q_small * (1.0 - (q_small**phase1_len)) / p_small if phase1_len > 0 else 0.0
    survive_phase1 = q_small**phase1_len if phase1_len > 0 else 1.0
    tail2 = (
        survive_phase1 * q_large * (1.0 - (q_large**phase2_len)) / p_large
        if phase2_len > 0
        else 0.0
    )
    return min_size + tail1 + tail2


def _solve_normal_size(
    min_size: int,
    avg_size: int,
    max_size: int,
    small_bits: int,
    large_bits: int,
    normalization: int,
) -> int:
    """Select the phase-switch threshold so E[chunk_length] tracks avg_size."""
    if min_size == max_size:
        return max_size
    if normalization == 0:
        return min_size

    p_small = 2.0 ** (-small_bits)
    p_large = 2.0 ** (-large_bits)

    if _expected_chunk_length(min_size, min_size, max_size, p_small, p_large) >= avg_size:
        return min_size
    if _expected_chunk_length(min_size, max_size, max_size, p_small, p_large) <= avg_size:
        return max_size

    lo, hi = min_size, max_size
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _expected_chunk_length(min_size, mid, max_size, p_small, p_large) <= avg_size:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _scan_for_mask(
    segment: bytes | bytearray,
    fp: int,
    pos: int,
    mask: int,
    gear: tuple[int, ...],
) -> tuple[int | None, int]:
    """Advance Gear fingerprint across segment until (fp & mask) == 0."""
    mask64 = _MASK64
    for byte in segment:
        pos += 1
        fp = ((fp << 1) + gear[byte]) & mask64
        if not (fp & mask):
            return pos, fp
    return None, fp


class FastCDCChunker:
    """Content-defined chunker using a 64-bit Gear rolling hash and normalized masks."""

    def __init__(
        self,
        min_size: int = DEFAULT_MIN_SIZE,
        avg_size: int = DEFAULT_AVG_SIZE,
        max_size: int = DEFAULT_MAX_SIZE,
        *,
        normalization: int = DEFAULT_NORMALIZATION,
        gear_table: Sequence[int] | None = None,
    ) -> None:
        self.min_size = _validate_positive_int(min_size, "min_size")
        self.avg_size = _validate_positive_int(avg_size, "avg_size")
        self.max_size = _validate_positive_int(max_size, "max_size")

        if not (self.min_size <= self.avg_size <= self.max_size):
            raise ChunkingError(
                "chunk sizes must satisfy min_size <= avg_size <= max_size, "
                f"got ({self.min_size}, {self.avg_size}, {self.max_size})"
            )

        if isinstance(normalization, bool) or not isinstance(normalization, int) or not (0 <= normalization <= 3):
            raise ChunkingError(f"normalization must be an integer in [0, 3], got {normalization!r}")

        self.normalization = normalization
        self.gear_table = _validate_gear_table(gear_table)

        base_bits = max(1, round(math.log2(self.avg_size)))
        if normalization == 0:
            small_bits = base_bits
            large_bits = base_bits
        else:
            small_bits = min(63, base_bits + normalization)
            large_bits = max(1, base_bits - normalization)

        self.mask_s = _top_bit_mask(small_bits)
        self.mask_l = _top_bit_mask(large_bits)
        self.normal_size = _solve_normal_size(
            self.min_size,
            self.avg_size,
            self.max_size,
            small_bits,
            large_bits,
            normalization,
        )

    @classmethod
    def from_config(
        cls,
        config: ChunkingConfig,
        *,
        normalization: int = DEFAULT_NORMALIZATION,
    ) -> FastCDCChunker:
        """Construct a FastCDCChunker from a validated ChunkingConfig."""
        if config.algorithm != "fastcdc":
            raise ChunkingError(
                f"FastCDCChunker requires algorithm='fastcdc', got {config.algorithm!r}"
            )
        return cls(
            min_size=config.min_size,
            avg_size=config.avg_size,
            max_size=config.max_size,
            normalization=normalization,
        )

    def find_cut_point(self, data: BufferLike, start: int = 0) -> int:
        """Return the byte length of the next FastCDC chunk starting at offset ``start``."""
        buf = _normalize_buffer(data)
        total_len = len(buf)
        if isinstance(start, bool) or not isinstance(start, int) or not (0 <= start <= total_len):
            raise ChunkingError(f"start offset {start!r} out of range [0, {total_len}]")

        remaining = total_len - start
        if remaining == 0:
            return 0
        if remaining <= self.min_size:
            return remaining

        limit = remaining if remaining < self.max_size else self.max_size
        if self.min_size == self.max_size:
            return limit

        gear = self.gear_table
        mask64 = _MASK64
        fp = 0
        # Warm up the 64-byte Gear window right before the first eligible cut check.
        warm_start = max(0, self.min_size - _GEAR_WINDOW_BYTES)
        for byte in _slice_bytes(buf, start + warm_start, start + self.min_size - 1):
            fp = ((fp << 1) + gear[byte]) & mask64

        pos = self.min_size - 1
        phase1_end = min(limit - 1, self.normal_size - 1)
        phase2_end = limit - 1

        if phase1_end > pos:
            cut, fp = _scan_for_mask(
                _slice_bytes(buf, start + pos, start + phase1_end),
                fp,
                pos,
                self.mask_s,
                gear,
            )
            if cut is not None:
                return cut
            pos = phase1_end

        if phase2_end > pos:
            cut, _ = _scan_for_mask(
                _slice_bytes(buf, start + pos, start + phase2_end),
                fp,
                pos,
                self.mask_l,
                gear,
            )
            if cut is not None:
                return cut

        return limit

    def iter_chunks(self, data: BufferLike) -> Iterator[Chunk]:
        """Yield contiguous FastCDC ``Chunk`` slices across an in-memory buffer."""
        buf = _normalize_buffer(data)
        total_len = len(buf)
        offset = 0
        while offset < total_len:
            cut_len = self.find_cut_point(buf, start=offset)
            chunk_bytes = bytes(_slice_bytes(buf, offset, offset + cut_len))
            yield Chunk(offset=offset, length=cut_len, data=chunk_bytes)
            offset += cut_len

    def chunk(self, data: BufferLike) -> list[Chunk]:
        """Split an in-memory buffer into a list of FastCDC ``Chunk`` objects."""
        return list(self.iter_chunks(data))

    def chunk_stream(
        self,
        stream: BinaryIO,
        *,
        read_size: int = DEFAULT_STREAM_READ_SIZE,
    ) -> Iterator[Chunk]:
        """Stream-chunk a binary file-like object with bounded O(max_size + read_size) memory."""
        chunk_read_size = _validate_positive_int(read_size, "read_size")
        buffer = bytearray()
        stream_offset = 0
        eof = False

        while not eof or buffer:
            while not eof and len(buffer) < self.max_size:
                block = stream.read(chunk_read_size)
                if not block:
                    eof = True
                else:
                    buffer.extend(block)

            if not buffer:
                break

            while len(buffer) >= self.max_size or (eof and buffer):
                cut_len = self.find_cut_point(buffer)
                chunk_bytes = bytes(buffer[:cut_len])
                yield Chunk(offset=stream_offset, length=cut_len, data=chunk_bytes)
                del buffer[:cut_len]
                stream_offset += cut_len


class FixedChunker:
    """Fixed-size baseline chunker used for policy dispatch and dedup comparisons."""

    def __init__(self, chunk_size: int = DEFAULT_AVG_SIZE) -> None:
        self.chunk_size = _validate_positive_int(chunk_size, "chunk_size")

    @classmethod
    def from_config(cls, config: ChunkingConfig) -> FixedChunker:
        """Construct a FixedChunker from a validated ChunkingConfig."""
        if config.algorithm != "fixed":
            raise ChunkingError(
                f"FixedChunker requires algorithm='fixed', got {config.algorithm!r}"
            )
        return cls(chunk_size=config.avg_size)

    def iter_chunks(self, data: BufferLike) -> Iterator[Chunk]:
        """Yield contiguous fixed-size ``Chunk`` slices across an in-memory buffer."""
        buf = _normalize_buffer(data)
        total_len = len(buf)
        step = self.chunk_size
        for offset in range(0, total_len, step):
            end = min(offset + step, total_len)
            chunk_bytes = bytes(_slice_bytes(buf, offset, end))
            yield Chunk(offset=offset, length=end - offset, data=chunk_bytes)

    def chunk(self, data: BufferLike) -> list[Chunk]:
        """Split an in-memory buffer into fixed-size ``Chunk`` objects."""
        return list(self.iter_chunks(data))

    def chunk_stream(
        self,
        stream: BinaryIO,
        *,
        read_size: int = DEFAULT_STREAM_READ_SIZE,
    ) -> Iterator[Chunk]:
        """Stream-chunk a binary file-like object into fixed-size chunks."""
        chunk_read_size = _validate_positive_int(read_size, "read_size")
        buffer = bytearray()
        stream_offset = 0
        eof = False

        while not eof or buffer:
            while not eof and len(buffer) < self.chunk_size:
                block = stream.read(chunk_read_size)
                if not block:
                    eof = True
                else:
                    buffer.extend(block)

            if not buffer:
                break

            while len(buffer) >= self.chunk_size or (eof and buffer):
                cut_len = min(self.chunk_size, len(buffer))
                chunk_bytes = bytes(buffer[:cut_len])
                yield Chunk(offset=stream_offset, length=cut_len, data=chunk_bytes)
                del buffer[:cut_len]
                stream_offset += cut_len


def fastcdc_chunk(
    data: BufferLike,
    *,
    min_size: int = DEFAULT_MIN_SIZE,
    avg_size: int = DEFAULT_AVG_SIZE,
    max_size: int = DEFAULT_MAX_SIZE,
    normalization: int = DEFAULT_NORMALIZATION,
) -> list[Chunk]:
    """Chunk bytes using FastCDC with the given size bounds and normalization level."""
    return FastCDCChunker(
        min_size=min_size,
        avg_size=avg_size,
        max_size=max_size,
        normalization=normalization,
    ).chunk(data)


def fixed_chunk(
    data: BufferLike,
    *,
    chunk_size: int = DEFAULT_AVG_SIZE,
) -> list[Chunk]:
    """Chunk bytes into fixed-size slices of at most ``chunk_size`` bytes."""
    return FixedChunker(chunk_size=chunk_size).chunk(data)


def iter_chunk_data(
    data: BufferLike,
    config: ChunkingConfig | None = None,
    *,
    normalization: int = DEFAULT_NORMALIZATION,
) -> Iterator[Chunk]:
    """Yield chunks from ``data`` according to a ``ChunkingConfig`` policy."""
    effective = config or ChunkingConfig()
    if effective.algorithm == "fastcdc":
        return FastCDCChunker.from_config(effective, normalization=normalization).iter_chunks(data)
    return FixedChunker.from_config(effective).iter_chunks(data)


def chunk_data(
    data: BufferLike,
    config: ChunkingConfig | None = None,
    *,
    normalization: int = DEFAULT_NORMALIZATION,
) -> list[Chunk]:
    """Chunk ``data`` according to a ``ChunkingConfig`` policy."""
    return list(iter_chunk_data(data, config, normalization=normalization))
