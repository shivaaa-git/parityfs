"""GF(2^8) arithmetic and systematic Cauchy Reed-Solomon erasure coding."""

from __future__ import annotations

from parityfs.erasure import gf256
from parityfs.erasure.reed_solomon import (
    ReedSolomonCodec,
    build_cauchy_matrix,
    build_encoding_matrix,
    rs_decode,
    rs_encode,
    rs_reconstruct,
)

__all__ = [
    "ReedSolomonCodec",
    "build_cauchy_matrix",
    "build_encoding_matrix",
    "gf256",
    "rs_decode",
    "rs_encode",
    "rs_reconstruct",
]
