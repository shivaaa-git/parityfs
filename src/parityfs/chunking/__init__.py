"""Content-defined and fixed-size chunking utilities for ParityFS."""

from __future__ import annotations

from parityfs.chunking.fastcdc import (
    DEFAULT_AVG_SIZE,
    DEFAULT_MAX_SIZE,
    DEFAULT_MIN_SIZE,
    DEFAULT_NORMALIZATION,
    GEAR_TABLE,
    Chunk,
    FastCDCChunker,
    FixedChunker,
    chunk_data,
    fastcdc_chunk,
    fixed_chunk,
    iter_chunk_data,
)

__all__ = [
    "DEFAULT_AVG_SIZE",
    "DEFAULT_MAX_SIZE",
    "DEFAULT_MIN_SIZE",
    "DEFAULT_NORMALIZATION",
    "GEAR_TABLE",
    "Chunk",
    "FastCDCChunker",
    "FixedChunker",
    "chunk_data",
    "fastcdc_chunk",
    "fixed_chunk",
    "iter_chunk_data",
]
