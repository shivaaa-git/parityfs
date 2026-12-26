"""Systematic Cauchy Reed-Solomon (k, m) erasure codec over GF(2^8)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import TypeAlias

from parityfs.erasure import gf256
from parityfs.exceptions import ErasureError, InsufficientShardsError
from parityfs.models import ErasureConfig

BufferLike: TypeAlias = bytes | bytearray | memoryview


def _validate_shard_counts(data_shards: int, parity_shards: int) -> tuple[int, int]:
    if isinstance(data_shards, bool) or not isinstance(data_shards, int) or data_shards < 1:
        raise ErasureError(f"data_shards must be an integer >= 1, got {data_shards!r}")
    if isinstance(parity_shards, bool) or not isinstance(parity_shards, int) or parity_shards < 0:
        raise ErasureError(f"parity_shards must be an integer >= 0, got {parity_shards!r}")
    if data_shards + parity_shards > 255:
        raise ErasureError(
            f"data_shards + parity_shards must not exceed 255 for GF(2^8), got {data_shards + parity_shards}"
        )
    return data_shards, parity_shards


def build_cauchy_matrix(data_shards: int, parity_shards: int) -> tuple[tuple[int, ...], ...]:
    """Build the ``m x k`` Cauchy parity matrix ``C[i][j] = 1 / ((k + i) ^ j)`` in GF(2^8)."""
    k, m = _validate_shard_counts(data_shards, parity_shards)
    return tuple(
        tuple(gf256.inv((k + row) ^ col) for col in range(k))
        for row in range(m)
    )


def build_encoding_matrix(data_shards: int, parity_shards: int) -> tuple[tuple[int, ...], ...]:
    """Build the systematic ``(k + m) x k`` generator matrix ``[I_k ; C]`` in GF(2^8)."""
    k, m = _validate_shard_counts(data_shards, parity_shards)
    identity = tuple(
        tuple(1 if row == col else 0 for col in range(k))
        for row in range(k)
    )
    return identity + build_cauchy_matrix(k, m)


@lru_cache(maxsize=512)
def _invert_selected_rows(
    encoding_matrix: tuple[tuple[int, ...], ...],
    selected_indices: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    submatrix = [encoding_matrix[idx] for idx in selected_indices]
    inverted = gf256.invert_matrix(submatrix)
    return tuple(tuple(row) for row in inverted)


def _to_bytes(data: BufferLike) -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"expected bytes-like object (bytes, bytearray, memoryview), got {type(data).__name__}"
        )
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    view = data.cast("B") if data.format != "B" else data
    return view.tobytes()


class ReedSolomonCodec:
    """Systematic Cauchy Reed-Solomon (k, m) encoder and decoder over GF(2^8)."""

    def __init__(self, data_shards: int = 4, parity_shards: int = 2) -> None:
        k, m = _validate_shard_counts(data_shards, parity_shards)
        self._data_shards = k
        self._parity_shards = m
        self._parity_matrix = build_cauchy_matrix(k, m)
        identity = tuple(
            tuple(1 if row == col else 0 for col in range(k))
            for row in range(k)
        )
        self._encoding_matrix = identity + self._parity_matrix

    @classmethod
    def from_config(cls, config: ErasureConfig) -> ReedSolomonCodec:
        """Construct a ReedSolomonCodec from a validated ``ErasureConfig``."""
        if config.matrix_type != "cauchy_gf256":
            raise ErasureError(f"unsupported erasure matrix_type {config.matrix_type!r}")
        return cls(data_shards=config.data_shards, parity_shards=config.parity_shards)

    @property
    def data_shards(self) -> int:
        """Number of systematic data shards ``k``."""
        return self._data_shards

    @property
    def parity_shards(self) -> int:
        """Number of parity shards ``m``."""
        return self._parity_shards

    @property
    def total_shards(self) -> int:
        """Total number of encoded shards ``k + m``."""
        return self._data_shards + self._parity_shards

    @property
    def fault_tolerance(self) -> int:
        """Maximum simultaneous shard erasures tolerated."""
        return self._parity_shards

    @property
    def parity_matrix(self) -> tuple[tuple[int, ...], ...]:
        """The ``m x k`` Cauchy parity matrix over GF(2^8)."""
        return self._parity_matrix

    @property
    def encoding_matrix(self) -> tuple[tuple[int, ...], ...]:
        """The ``(k + m) x k`` systematic generator matrix over GF(2^8)."""
        return self._encoding_matrix

    def _compute_parity_row(
        self,
        row: tuple[int, ...],
        data_shards: Sequence[bytes],
        shard_size: int,
    ) -> bytes:
        if shard_size == 0:
            return b""
        buf = bytearray(shard_size)
        for col, shard in enumerate(data_shards):
            gf256.mul_add_into(buf, row[col], shard)
        return bytes(buf)

    def _normalize_shards(
        self,
        shards: Sequence[BufferLike | None] | Mapping[int, BufferLike | None],
    ) -> tuple[list[bytes | None], int]:
        total = self.total_shards
        present: list[bytes | None] = [None] * total

        if isinstance(shards, Mapping):
            for idx, value in shards.items():
                if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < total):
                    raise ErasureError(
                        f"shard index {idx!r} out of range [0, {total - 1}]"
                    )
                if value is not None:
                    present[idx] = _to_bytes(value)
        elif isinstance(shards, Sequence) and not isinstance(shards, (bytes, bytearray, memoryview, str)):
            if len(shards) != total:
                raise ErasureError(
                    f"expected {total} shards, got {len(shards)}"
                )
            for idx, value in enumerate(shards):
                if value is not None:
                    present[idx] = _to_bytes(value)
        else:
            raise TypeError(
                "shards must be a length-(k+m) sequence or a {shard_index: bytes} mapping"
            )

        shard_size: int | None = None
        available_count = 0
        for shard in present:
            if shard is None:
                continue
            available_count += 1
            if shard_size is None:
                shard_size = len(shard)
            elif len(shard) != shard_size:
                raise ErasureError(
                    f"all present shards must have identical length (expected {shard_size}, got {len(shard)})"
                )

        if available_count < self._data_shards or shard_size is None:
            raise InsufficientShardsError(
                f"need at least {self._data_shards} shards to recover, got {available_count}"
            )

        return present, shard_size

    def _recover_data_shards(
        self,
        present: list[bytes | None],
        shard_size: int,
    ) -> list[bytes]:
        k = self._data_shards
        missing_data = [idx for idx in range(k) if present[idx] is None]
        if missing_data:
            selected = tuple(idx for idx, shard in enumerate(present) if shard is not None)[:k]
            decode_matrix = _invert_selected_rows(self._encoding_matrix, selected)
            selected_shards = [present[idx] for idx in selected]

            for missing_idx in missing_data:
                if shard_size == 0:
                    present[missing_idx] = b""
                    continue
                recovered = bytearray(shard_size)
                row = decode_matrix[missing_idx]
                for col, shard in enumerate(selected_shards):
                    assert shard is not None
                    gf256.mul_add_into(recovered, row[col], shard)
                present[missing_idx] = bytes(recovered)

        result: list[bytes] = []
        for idx in range(k):
            shard = present[idx]
            assert shard is not None
            result.append(shard)
        return result

    def encode_shards(self, data_shards: Sequence[BufferLike]) -> list[bytes]:
        """Encode ``k`` equal-length data shards into ``k + m`` systematic shards."""
        if isinstance(data_shards, (bytes, bytearray, memoryview, str)) or not isinstance(data_shards, Sequence):
            raise TypeError("data_shards must be a sequence of bytes-like shards")
        if len(data_shards) != self._data_shards:
            raise ErasureError(
                f"expected {self._data_shards} data shards, got {len(data_shards)}"
            )

        normalized = [_to_bytes(shard) for shard in data_shards]
        shard_size = len(normalized[0])
        if any(len(shard) != shard_size for shard in normalized[1:]):
            raise ErasureError("all data shards must have identical byte length")

        parity = [
            self._compute_parity_row(row, normalized, shard_size)
            for row in self._parity_matrix
        ]
        return normalized + parity

    def encode(self, data: BufferLike) -> list[bytes]:
        """Split ``data`` into ``k`` zero-padded systematic shards and compute ``m`` parity shards."""
        raw = _to_bytes(data)
        k = self._data_shards
        total_len = len(raw)
        shard_size = (total_len + k - 1) // k if total_len > 0 else 0

        if shard_size == 0:
            data_shards = [b""] * k
        else:
            padded_len = k * shard_size
            if total_len < padded_len:
                raw = raw + b"\x00" * (padded_len - total_len)
            data_shards = [raw[i * shard_size : (i + 1) * shard_size] for i in range(k)]

        return self.encode_shards(data_shards)

    def reconstruct(
        self,
        shards: Sequence[BufferLike | None] | Mapping[int, BufferLike | None],
    ) -> list[bytes]:
        """Recover all missing data and parity shards from at least ``k`` surviving shards."""
        present, shard_size = self._normalize_shards(shards)
        data_shards = self._recover_data_shards(present, shard_size)

        for parity_idx, row in enumerate(self._parity_matrix):
            shard_idx = self._data_shards + parity_idx
            if present[shard_idx] is None:
                present[shard_idx] = self._compute_parity_row(row, data_shards, shard_size)

        reconstructed: list[bytes] = []
        for shard in present:
            assert shard is not None
            reconstructed.append(shard)
        return reconstructed

    def decode(
        self,
        shards: Sequence[BufferLike | None] | Mapping[int, BufferLike | None],
        original_size: int | None = None,
    ) -> bytes:
        """Recover original payload bytes from at least ``k`` surviving shards."""
        if original_size is not None:
            if isinstance(original_size, bool) or not isinstance(original_size, int) or original_size < 0:
                raise ErasureError(
                    f"original_size must be a non-negative integer, got {original_size!r}"
                )

        present, shard_size = self._normalize_shards(shards)
        data_shards = self._recover_data_shards(present, shard_size)
        joined = b"".join(data_shards)

        if original_size is not None:
            if original_size > len(joined):
                raise ErasureError(
                    f"original_size ({original_size}) exceeds reconstructed data size ({len(joined)})"
                )
            return joined[:original_size]
        return joined


def rs_encode(data: BufferLike, data_shards: int = 4, parity_shards: int = 2) -> list[bytes]:
    """Encode ``data`` with systematic Cauchy Reed-Solomon ``(data_shards, parity_shards)``."""
    return ReedSolomonCodec(data_shards=data_shards, parity_shards=parity_shards).encode(data)


def rs_reconstruct(
    shards: Sequence[BufferLike | None] | Mapping[int, BufferLike | None],
    data_shards: int = 4,
    parity_shards: int = 2,
) -> list[bytes]:
    """Reconstruct all ``data_shards + parity_shards`` shards from at least ``k`` available shards."""
    return ReedSolomonCodec(data_shards=data_shards, parity_shards=parity_shards).reconstruct(shards)


def rs_decode(
    shards: Sequence[BufferLike | None] | Mapping[int, BufferLike | None],
    data_shards: int = 4,
    parity_shards: int = 2,
    original_size: int | None = None,
) -> bytes:
    """Decode original payload bytes from at least ``k`` available shards."""
    return ReedSolomonCodec(data_shards=data_shards, parity_shards=parity_shards).decode(
        shards,
        original_size=original_size,
    )
