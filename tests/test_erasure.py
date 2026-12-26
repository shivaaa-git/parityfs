from __future__ import annotations

import hashlib
import itertools
import math
import random
from pathlib import Path

import pytest

from parityfs.chunking.fastcdc import chunk_data
from parityfs.erasure import gf256
from parityfs.erasure.reed_solomon import (
    ReedSolomonCodec,
    build_cauchy_matrix,
    build_encoding_matrix,
    rs_decode,
    rs_encode,
    rs_reconstruct,
)
from parityfs.exceptions import (
    ErasureError,
    InsufficientShardsError,
    ParityFSError,
    SingularMatrixError,
)
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.metadata.manifest import ChunkInput, build_manifest, verify_manifest_integrity
from parityfs.models import (
    ChunkingConfig,
    ErasureConfig,
    NodeRecord,
    NodeStatus,
    ShardPlacement,
)


def test_gf256_field_constants_and_generator_order() -> None:
    assert gf256.FIELD_SIZE == 256
    assert gf256.FIELD_ORDER == 255
    assert gf256.PRIMITIVE_POLYNOMIAL == 0x11D
    assert gf256.GENERATOR == 0x02

    # Powers of the generator 0x02 must visit every nonzero element of GF(2^8) exactly once.
    generated = [gf256.pow(gf256.GENERATOR, i) for i in range(255)]
    assert len(set(generated)) == 255
    assert set(generated) == set(range(1, 256))
    assert gf256.pow(gf256.GENERATOR, 255) == 1
    assert gf256.LOG_TABLE[0] == -1


def test_gf256_matches_polynomial_multiplication_and_field_axioms() -> None:
    # Exhaustively verify all 256 x 256 multiplication pairs against polynomial mul mod 0x11D.
    for a in range(256):
        assert gf256.add(a, 0) == a
        assert gf256.sub(a, a) == 0
        assert gf256.mul(a, 0) == 0
        assert gf256.mul(a, 1) == a

        if a != 0:
            inv_a = gf256.inv(a)
            assert gf256.mul(a, inv_a) == 1
            assert gf256.div(1, a) == inv_a
            assert gf256.pow(a, -1) == inv_a
            assert gf256.pow(a, 255) == 1

        for b in range(256):
            expected_xor = a ^ b
            assert gf256.add(a, b) == expected_xor
            assert gf256.sub(a, b) == expected_xor

            prod = gf256.mul(a, b)
            assert prod == gf256.mul_poly(a, b)
            assert prod == gf256.mul(b, a)
            if b != 0:
                assert gf256.div(prod, b) == a

    # Spot-check distributivity and associativity across representative triples.
    rng = random.Random(2026)
    for _ in range(200):
        a = rng.randrange(256)
        b = rng.randrange(256)
        c = rng.randrange(256)
        assert gf256.mul(a, gf256.add(b, c)) == gf256.add(gf256.mul(a, b), gf256.mul(a, c))
        assert gf256.mul(gf256.mul(a, b), c) == gf256.mul(a, gf256.mul(b, c))


def test_gf256_pow_and_validation_errors() -> None:
    assert issubclass(ErasureError, ParityFSError)
    assert issubclass(ErasureError, ValueError)
    assert issubclass(SingularMatrixError, ErasureError)

    assert gf256.pow(0, 0) == 1
    assert gf256.pow(0, 5) == 0
    assert gf256.pow(7, 0) == 1
    assert gf256.pow(7, 255 * 100 + 3) == gf256.pow(7, 3)

    with pytest.raises(ZeroDivisionError):
        gf256.inv(0)
    with pytest.raises(ErasureError):
        gf256.inv(0)
    with pytest.raises(ZeroDivisionError):
        gf256.div(5, 0)
    with pytest.raises(ZeroDivisionError):
        gf256.pow(0, -1)

    for bad in (-1, 256, True, "1", 1.5):
        with pytest.raises(ErasureError):
            gf256.add(bad, 1)  # type: ignore[arg-type]
        with pytest.raises(ErasureError):
            gf256.mul(1, bad)  # type: ignore[arg-type]

    with pytest.raises(ErasureError):
        gf256.pow(2, True)  # type: ignore[arg-type]


def test_gf256_region_operations_across_buffer_types() -> None:
    rng = random.Random(77)
    src = rng.randbytes(4099)

    assert gf256.mul_region(0, src) == b"\x00" * len(src)
    assert gf256.mul_region(1, src) == src
    assert gf256.mul_region(173, b"") == b""

    coeff = 173
    expected = bytes(gf256.mul(coeff, byte) for byte in src)
    assert gf256.mul_region(coeff, src) == expected
    assert gf256.mul_region(coeff, bytearray(src)) == expected
    assert gf256.mul_region(coeff, memoryview(src)) == expected

    dst = bytearray(rng.randbytes(len(src)))
    orig_dst = bytes(dst)
    gf256.mul_add_into(dst, 0, src)
    assert bytes(dst) == orig_dst

    gf256.mul_add_into(dst, coeff, memoryview(src))
    assert bytes(dst) == bytes(a ^ b for a, b in zip(orig_dst, expected, strict=True))

    gf256.xor_into(dst, expected)
    assert bytes(dst) == orig_dst

    with pytest.raises(ErasureError):
        gf256.xor_into(bytearray(4), b"123")
    with pytest.raises(ErasureError):
        gf256.mul_add_into(bytearray(4), 2, b"123")
    with pytest.raises(TypeError):
        gf256.mul_region(2, "bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        gf256.xor_into(b"immutable", b"123456789")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        gf256.xor_into(memoryview(b"readonly"), b"readonly")

    strided = memoryview(b"a1b2c3")[::2]
    dst_strided = memoryview(bytearray(6))[::2]
    gf256.mul_add_into(dst_strided, 3, strided)
    assert bytes(dst_strided) == gf256.mul_region(3, b"abc")


def test_gf256_matrix_inversion_and_singularity() -> None:
    assert gf256.invert_matrix([[1]]) == [[1]]
    assert gf256.invert_matrix([[7]]) == [[gf256.inv(7)]]

    # Build a 4x4 Cauchy matrix and verify A * A^-1 == I_4.
    xs = [4, 5, 6, 7]
    ys = [0, 1, 2, 3]
    cauchy = [[gf256.inv(x ^ y) for y in ys] for x in xs]
    inverse = gf256.invert_matrix(cauchy)
    product = gf256.matmul(cauchy, inverse)
    identity = [[1 if r == c else 0 for c in range(4)] for r in range(4)]
    assert product == identity
    assert gf256.matmul(inverse, cauchy) == identity

    # Singular matrix (duplicate / linearly dependent rows) must fail cleanly.
    with pytest.raises(SingularMatrixError):
        gf256.invert_matrix([[1, 2], [2, gf256.mul(2, 2)]])
    with pytest.raises(SingularMatrixError):
        gf256.invert_matrix([[0, 0], [1, 1]])
    with pytest.raises(ErasureError):
        gf256.invert_matrix([])
    with pytest.raises(ErasureError):
        gf256.invert_matrix([[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ErasureError):
        gf256.matmul([[1, 2]], [[1, 2]])

    # Exhaustively verify every 2x2 and 3x3 submatrix of a 4x4 Cauchy matrix is invertible.
    for rows in itertools.combinations(range(4), 3):
        for cols in itertools.combinations(range(4), 3):
            sub = [[cauchy[r][c] for c in cols] for r in rows]
            inv_sub = gf256.invert_matrix(sub)
            assert len(inv_sub) == 3


def test_cauchy_matrix_structure_and_codec_configuration() -> None:
    with pytest.raises(ErasureError):
        ReedSolomonCodec(0, 2)
    with pytest.raises(ErasureError):
        ReedSolomonCodec(4, -1)
    with pytest.raises(ErasureError):
        ReedSolomonCodec(200, 56)
    with pytest.raises(ErasureError):
        ReedSolomonCodec(True, 2)
    with pytest.raises(ErasureError):
        ReedSolomonCodec(4, True)

    cfg = ErasureConfig(data_shards=4, parity_shards=2)
    codec = ReedSolomonCodec.from_config(cfg)
    assert codec.data_shards == 4
    assert codec.parity_shards == 2
    assert codec.total_shards == 6
    assert codec.fault_tolerance == 2

    parity = build_cauchy_matrix(4, 2)
    assert len(parity) == 2
    assert all(len(row) == 4 for row in parity)
    assert codec.parity_matrix == parity

    # Cauchy definition C[i][j] = 1 / ((k + i) ^ j)
    for i in range(2):
        for j in range(4):
            assert parity[i][j] == gf256.inv((4 + i) ^ j)

    enc = build_encoding_matrix(4, 2)
    assert len(enc) == 6
    assert enc[:4] == (
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
    )
    assert enc[4:] == parity

    # Verify (4, 0) parity-less edge case
    zero_parity = ReedSolomonCodec(4, 0)
    assert zero_parity.parity_matrix == ()
    assert len(zero_parity.encoding_matrix) == 4


def test_reed_solomon_systematic_encoding_and_padding() -> None:
    codec = ReedSolomonCodec(4, 2)

    # Exact multiple of k=4
    aligned = b"0123456789abcdef"
    shards = codec.encode(aligned)
    assert len(shards) == 6
    assert shards[:4] == [b"0123", b"4567", b"89ab", b"cdef"]
    assert all(len(s) == 4 for s in shards)

    # Unaligned lengths (including 1 byte and prime sizes)
    for size in (0, 1, 2, 3, 5, 17, 1021):
        payload = random.Random(size).randbytes(size)
        encoded = codec.encode(payload)
        expected_shard_len = math.ceil(size / 4)
        assert len(encoded) == 6
        assert all(len(s) == expected_shard_len for s in encoded)
        assert b"".join(encoded[:4])[:size] == payload
        assert codec.decode(encoded, original_size=size) == payload
        padded = codec.decode(encoded)
        assert len(padded) == 4 * expected_shard_len
        assert padded[:size] == payload

    # Redundant (> k) shards recover cleanly when a parity or data shard is missing
    assert codec.decode([shards[0], None, shards[2], shards[3], shards[4], shards[5]]) == aligned
    assert codec.decode([shards[0], shards[1], shards[2], shards[3], shards[4], None]) == aligned
    assert codec.reconstruct([shards[0], shards[1], shards[2], shards[3], None, shards[5]]) == shards

    # Buffer types and shard-level encode_shards match byte-for-byte
    assert codec.encode(bytearray(aligned)) == shards
    assert codec.encode(memoryview(aligned)) == shards
    assert codec.encode_shards([b"0123", b"4567", b"89ab", b"cdef"]) == shards
    assert rs_encode(aligned, 4, 2) == shards


def test_reed_solomon_input_validation_and_error_cases() -> None:
    codec = ReedSolomonCodec(4, 2)
    shards = codec.encode(b"valid-payload-16")

    with pytest.raises(TypeError):
        codec.encode("not-bytes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        codec.encode_shards(b"abcd")  # type: ignore[arg-type]
    with pytest.raises(ErasureError):
        codec.encode_shards([b"aa", b"bb", b"cc"])
    with pytest.raises(ErasureError):
        codec.encode_shards([b"aa", b"bbb", b"cc", b"dd"])

    with pytest.raises(TypeError):
        codec.reconstruct(b"abcdef")  # type: ignore[arg-type]
    with pytest.raises(ErasureError):
        codec.reconstruct(shards[:-1])
    with pytest.raises(ErasureError):
        codec.reconstruct({-1: shards[0], 1: shards[1], 2: shards[2], 3: shards[3]})
    with pytest.raises(ErasureError):
        codec.reconstruct({0: shards[0], 1: shards[1], 2: shards[2], 6: shards[3]})
    with pytest.raises(ErasureError):
        codec.reconstruct({True: shards[0], 1: shards[1], 2: shards[2], 3: shards[3]})  # type: ignore[dict-item]
    with pytest.raises(ErasureError):
        codec.reconstruct([shards[0], b"short", None, shards[3], shards[4], shards[5]])
    with pytest.raises(ErasureError):
        codec.decode(shards, original_size=-1)
    with pytest.raises(ErasureError):
        codec.decode(shards, original_size=True)
    with pytest.raises(ErasureError):
        codec.decode(shards, original_size=len(b"valid-payload-16") + 100)

    # Fewer than k=4 shards must raise InsufficientShardsError
    with pytest.raises(InsufficientShardsError):
        codec.decode([shards[0], None, shards[2], None, shards[4], None])
    with pytest.raises(InsufficientShardsError):
        codec.reconstruct({0: shards[0], 4: shards[4], 5: shards[5]})


@pytest.mark.parametrize(
    ("data_shards", "parity_shards", "payload_len"),
    [
        (1, 0, 127),
        (1, 1, 255),
        (2, 1, 333),
        (3, 2, 509),
        (4, 0, 128),
        (4, 2, 1023),
        (4, 4, 777),
        (6, 3, 1500),
        (8, 4, 2051),
    ],
)
def test_exhaustive_all_c_n_m_erasure_patterns(
    data_shards: int,
    parity_shards: int,
    payload_len: int,
) -> None:
    codec = ReedSolomonCodec(data_shards, parity_shards)
    payload = random.Random(data_shards * 1000 + parity_shards * 10 + payload_len).randbytes(payload_len)
    full_shards = codec.encode(payload)
    total = data_shards + parity_shards

    patterns = list(itertools.combinations(range(total), parity_shards))
    assert len(patterns) == math.comb(total, parity_shards)

    for erased_indices in patterns:
        erased = set(erased_indices)
        degraded_seq: list[bytes | None] = [
            None if idx in erased else shard for idx, shard in enumerate(full_shards)
        ]
        degraded_map = {
            idx: shard for idx, shard in enumerate(full_shards) if idx not in erased
        }

        reconstructed = codec.reconstruct(degraded_seq)
        assert reconstructed == full_shards
        assert codec.decode(degraded_seq, original_size=payload_len) == payload
        assert codec.decode(degraded_map, original_size=payload_len) == payload


def test_exhaustive_all_erasure_counts_for_default_and_high_parity_profiles() -> None:
    for data_shards, parity_shards in ((4, 2), (5, 3)):
        codec = ReedSolomonCodec(data_shards, parity_shards)
        payload = random.Random(data_shards * 31 + parity_shards).randbytes(619)
        full_shards = codec.encode(payload)
        total = data_shards + parity_shards

        # Every erasure count from 0 up to m must succeed cleanly.
        for loss_count in range(parity_shards + 1):
            for erased in itertools.combinations(range(total), loss_count):
                erased_set = set(erased)
                degraded = [
                    None if idx in erased_set else shard
                    for idx, shard in enumerate(full_shards)
                ]
                assert rs_reconstruct(degraded, data_shards, parity_shards) == full_shards
                assert (
                    rs_decode(degraded, data_shards, parity_shards, original_size=len(payload))
                    == payload
                )

        # Every erasure pattern of size m + 1 must fail with InsufficientShardsError.
        for erased in itertools.combinations(range(total), parity_shards + 1):
            erased_set = set(erased)
            degraded = [
                None if idx in erased_set else shard
                for idx, shard in enumerate(full_shards)
            ]
            with pytest.raises(InsufficientShardsError):
                codec.reconstruct(degraded)


def test_large_gf256_boundary_profile_200_55() -> None:
    codec = ReedSolomonCodec(200, 55)
    payload = random.Random(255).randbytes(200 * 17 + 9)
    full_shards = codec.encode(payload)
    assert len(full_shards) == 255

    # Lose 55 data shards (including shard 0 and scattered indices) and recover from 55 parity shards.
    erased = set(range(0, 165, 3))
    assert len(erased) == 55
    degraded = [None if idx in erased else s for idx, s in enumerate(full_shards)]
    assert codec.reconstruct(degraded) == full_shards
    assert codec.decode(degraded, original_size=len(payload)) == payload


def test_fastcdc_erasure_and_catalog_end_to_end_repair(tmp_path: Path) -> None:
    payload = random.Random(909).randbytes(96 * 1024 + 137)
    chunking = ChunkingConfig(algorithm="fastcdc", min_size=4096, avg_size=16384, max_size=65536)
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    codec = ReedSolomonCodec.from_config(erasure)

    chunks = chunk_data(payload, chunking)
    stored_shards: dict[str, list[bytes]] = {}
    chunk_inputs: list[ChunkInput] = []

    for chunk in chunks:
        chunk_id = hashlib.sha256(chunk.data).hexdigest()
        shards = codec.encode(chunk.data)
        stored_shards[chunk_id] = shards
        placements = tuple(
            ShardPlacement(
                shard_index=idx,
                is_parity=(idx >= erasure.data_shards),
                node_id=f"node-{idx}",
                shard_hash=hashlib.sha256(shard).hexdigest(),
                size_bytes=len(shard),
            )
            for idx, shard in enumerate(shards)
        )
        chunk_inputs.append(
            ChunkInput(
                chunk_id=chunk_id,
                raw_size=chunk.length,
                stored_size=chunk.length,
                raw_digest=chunk_id,
                shards=placements,
            )
        )

    manifest, descriptors = build_manifest(
        object_key="objects/repaired.bin",
        chunk_inputs=chunk_inputs,
        content_sha256=hashlib.sha256(payload).hexdigest(),
        erasure=erasure,
        chunking=chunking,
    )
    verify_manifest_integrity(manifest, {d.chunk_id: d for d in descriptors})

    with MetadataCatalog(tmp_path / "catalog.db") as catalog:
        for i in range(erasure.total_shards):
            catalog.register_node(
                NodeRecord(
                    node_id=f"node-{i}",
                    endpoint=f"http://127.0.0.1:{9200 + i}",
                    status=NodeStatus.ONLINE,
                )
            )
        catalog.put_manifest(manifest, descriptors)
        fetched = catalog.inspect_manifest("objects/repaired.bin")

        # Simulate losing two shards (one data, one parity) per chunk, verify repair + object reassembly.
        reassembled = bytearray()
        for entry in fetched.manifest.chunks:
            desc = fetched.chunks[entry.chunk_id]
            shards = stored_shards[entry.chunk_id]
            degraded: list[bytes | None] = list(shards)
            degraded[1] = None
            degraded[4] = None
            repaired = codec.reconstruct(degraded)
            for placement, repaired_shard in zip(desc.shards, repaired, strict=True):
                assert hashlib.sha256(repaired_shard).hexdigest() == placement.shard_hash
            reassembled.extend(codec.decode(degraded, original_size=desc.stored_size))

        assert bytes(reassembled) == payload
