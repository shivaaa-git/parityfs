"""GF(2^8) finite field arithmetic and matrix operations over polynomial 0x11D."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

from parityfs.exceptions import ErasureError, GF256ZeroDivisionError, SingularMatrixError

BufferLike: TypeAlias = bytes | bytearray | memoryview

FIELD_SIZE = 256
FIELD_ORDER = 255
PRIMITIVE_POLYNOMIAL = 0x11D
GENERATOR = 0x02


def mul_poly(a: int, b: int) -> int:
    """Multiply two GF(2^8) elements directly modulo ``PRIMITIVE_POLYNOMIAL``."""
    x = validate_element(a)
    y = validate_element(b)
    result = 0
    while y:
        if y & 1:
            result ^= x
        y >>= 1
        x <<= 1
        if x & 0x100:
            x ^= PRIMITIVE_POLYNOMIAL
    return result


def validate_element(value: int) -> int:
    """Validate that ``value`` is an integer in ``[0, 255]``."""
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= 255):
        raise ErasureError(f"GF(2^8) element must be an int in [0, 255], got {value!r}")
    return value


def _build_exp_log_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    exp = [0] * (FIELD_ORDER * 2)
    log = [-1] * FIELD_SIZE
    x = 1
    for i in range(FIELD_ORDER):
        exp[i] = x
        exp[i + FIELD_ORDER] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= PRIMITIVE_POLYNOMIAL
    return tuple(exp), tuple(log)


EXP_TABLE, LOG_TABLE = _build_exp_log_tables()


def _build_mul_table() -> tuple[bytes, ...]:
    rows: list[bytes] = [bytes(FIELD_SIZE)]
    for a in range(1, FIELD_SIZE):
        log_a = LOG_TABLE[a]
        row = bytearray(FIELD_SIZE)
        for b in range(1, FIELD_SIZE):
            row[b] = EXP_TABLE[log_a + LOG_TABLE[b]]
        rows.append(bytes(row))
    return tuple(rows)


MUL_TABLE: tuple[bytes, ...] = _build_mul_table()


def add(a: int, b: int) -> int:
    """Return ``a + b`` in GF(2^8) (bitwise XOR)."""
    return validate_element(a) ^ validate_element(b)


def sub(a: int, b: int) -> int:
    """Return ``a - b`` in GF(2^8) (identical to addition in characteristic 2)."""
    return validate_element(a) ^ validate_element(b)


def mul(a: int, b: int) -> int:
    """Return ``a * b`` in GF(2^8)."""
    return MUL_TABLE[validate_element(a)][validate_element(b)]


def inv(a: int) -> int:
    """Return the multiplicative inverse of a nonzero element in GF(2^8)."""
    elem = validate_element(a)
    if elem == 0:
        raise GF256ZeroDivisionError("0 has no multiplicative inverse in GF(2^8)")
    return EXP_TABLE[FIELD_ORDER - LOG_TABLE[elem]]


def div(a: int, b: int) -> int:
    """Return ``a / b`` in GF(2^8)."""
    num = validate_element(a)
    den = validate_element(b)
    if den == 0:
        raise GF256ZeroDivisionError("division by zero in GF(2^8)")
    if num == 0:
        return 0
    return EXP_TABLE[LOG_TABLE[num] + FIELD_ORDER - LOG_TABLE[den]]


def pow(a: int, exponent: int) -> int:
    """Return ``a ** exponent`` in GF(2^8) for any integer exponent."""
    base = validate_element(a)
    if isinstance(exponent, bool) or not isinstance(exponent, int):
        raise ErasureError(f"exponent must be an int, got {exponent!r}")
    if exponent == 0:
        return 1
    if base == 0:
        if exponent < 0:
            raise GF256ZeroDivisionError("0 cannot be raised to a negative power in GF(2^8)")
        return 0
    reduced = (LOG_TABLE[base] * (exponent % FIELD_ORDER)) % FIELD_ORDER
    return EXP_TABLE[reduced]


def _normalize_readonly_buffer(data: BufferLike) -> bytes | bytearray | memoryview:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"expected bytes-like object (bytes, bytearray, memoryview), got {type(data).__name__}"
        )
    if isinstance(data, memoryview) and data.format != "B":
        return data.cast("B")
    return data


def _normalize_writable_buffer(data: bytearray | memoryview) -> bytearray | memoryview:
    if not isinstance(data, (bytearray, memoryview)):
        raise TypeError(
            f"expected writable buffer (bytearray or writable memoryview), got {type(data).__name__}"
        )
    if isinstance(data, memoryview):
        if data.readonly:
            raise TypeError("destination memoryview must be writable")
        if data.format != "B":
            return data.cast("B")
    return data


def xor_into(dst: bytearray | memoryview, src: BufferLike) -> None:
    """XOR ``src`` into writable buffer ``dst`` in place."""
    target = _normalize_writable_buffer(dst)
    source = _normalize_readonly_buffer(src)
    size = len(target)
    if len(source) != size:
        raise ErasureError(f"buffer length mismatch: dst={size}, src={len(source)}")
    if size == 0:
        return
    xored = int.from_bytes(target, "little") ^ int.from_bytes(source, "little")
    target[:] = xored.to_bytes(size, "little")


def mul_region(coeff: int, src: BufferLike) -> bytes:
    """Multiply every byte of ``src`` by scalar ``coeff`` in GF(2^8)."""
    scalar = validate_element(coeff)
    source = _normalize_readonly_buffer(src)
    size = len(source)
    if size == 0:
        return b""
    if scalar == 0:
        return b"\x00" * size
    if scalar == 1:
        return source.tobytes() if isinstance(source, memoryview) else bytes(source)
    table = MUL_TABLE[scalar]
    if isinstance(source, bytes):
        return source.translate(table)
    if isinstance(source, bytearray):
        return bytes(source.translate(table))
    return source.tobytes().translate(table)


def mul_add_into(dst: bytearray | memoryview, coeff: int, src: BufferLike) -> None:
    """Compute ``dst ^= coeff * src`` in place across a byte region."""
    scalar = validate_element(coeff)
    target = _normalize_writable_buffer(dst)
    source = _normalize_readonly_buffer(src)
    size = len(target)
    if len(source) != size:
        raise ErasureError(f"buffer length mismatch: dst={size}, src={len(source)}")
    if size == 0 or scalar == 0:
        return
    if scalar == 1:
        xor_into(target, source)
        return
    scaled = mul_region(scalar, source)
    xor_into(target, scaled)


def _validate_matrix(matrix: Sequence[Sequence[int]], *, name: str = "matrix") -> list[list[int]]:
    if isinstance(matrix, (bytes, bytearray, memoryview, str)):
        raise TypeError(f"{name} must be a 2D sequence of integers, got {type(matrix).__name__}")
    rows = len(matrix)
    if rows == 0:
        raise ErasureError(f"{name} must not be empty")
    cols: int | None = None
    validated: list[list[int]] = []
    for row in matrix:
        if isinstance(row, (bytes, bytearray, memoryview, str)):
            raise TypeError(f"{name} rows must be sequences of integers")
        if cols is None:
            cols = len(row)
            if cols == 0:
                raise ErasureError(f"{name} must not have empty rows")
        elif len(row) != cols:
            raise ErasureError(f"{name} must be rectangular: expected {cols} columns, got {len(row)}")
        validated.append([validate_element(cell) for cell in row])
    return validated


def matmul(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> list[list[int]]:
    """Multiply two matrices over GF(2^8)."""
    mat_a = _validate_matrix(a, name="a")
    mat_b = _validate_matrix(b, name="b")
    rows_a = len(mat_a)
    cols_a = len(mat_a[0])
    rows_b = len(mat_b)
    cols_b = len(mat_b[0])
    if cols_a != rows_b:
        raise ErasureError(
            f"incompatible matrix dimensions for multiplication: ({rows_a}x{cols_a}) and ({rows_b}x{cols_b})"
        )

    result = [[0] * cols_b for _ in range(rows_a)]
    for i in range(rows_a):
        row_a = mat_a[i]
        out_row = result[i]
        for k in range(cols_a):
            a_ik = row_a[k]
            if a_ik == 0:
                continue
            mul_table = MUL_TABLE[a_ik]
            row_b = mat_b[k]
            for j in range(cols_b):
                out_row[j] ^= mul_table[row_b[j]]
    return result


def invert_matrix(matrix: Sequence[Sequence[int]]) -> list[list[int]]:
    """Invert a square matrix over GF(2^8) using Gauss-Jordan elimination."""
    validated = _validate_matrix(matrix, name="matrix")
    n = len(validated)
    if len(validated[0]) != n:
        raise ErasureError(
            f"invert_matrix requires a square matrix, got {n}x{len(validated[0])}"
        )

    aug = [row + [1 if r == c else 0 for c in range(n)] for r, row in enumerate(validated)]

    for col in range(n):
        pivot_row = -1
        for row_idx in range(col, n):
            if aug[row_idx][col] != 0:
                pivot_row = row_idx
                break
        if pivot_row == -1:
            raise SingularMatrixError("matrix is singular over GF(2^8)")

        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot_row_vals = aug[col]
        pivot_val = pivot_row_vals[col]
        if pivot_val != 1:
            inv_table = MUL_TABLE[inv(pivot_val)]
            for c in range(col, 2 * n):
                pivot_row_vals[c] = inv_table[pivot_row_vals[c]]

        for row_idx in range(n):
            if row_idx == col:
                continue
            factor = aug[row_idx][col]
            if factor == 0:
                continue
            mul_table = MUL_TABLE[factor]
            target_row = aug[row_idx]
            for c in range(col, 2 * n):
                target_row[c] ^= mul_table[pivot_row_vals[c]]

    return [row[n:] for row in aug]
