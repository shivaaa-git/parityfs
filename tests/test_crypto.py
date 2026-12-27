from __future__ import annotations

import hashlib
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import parityfs
from parityfs.chunking.fastcdc import Chunk, FastCDCChunker
from parityfs.crypto.envelope import (
    DEFAULT_ADDRESS_PERSON,
    DEFAULT_DIGEST_SIZE,
    ENVELOPE_FORMAT_VERSION,
    ENVELOPE_MAGIC,
    KEY_SIZE,
    NONCE_SIZE,
    TAG_SIZE,
    KeyRing,
    KeyRotationMetadata,
    KeyStatus,
    build_aad,
    compute_chunk_address,
    derive_subkey,
    generate_addressing_key,
    generate_encryption_key,
    open_chunk,
    open_envelope,
    pack_envelope,
    seal_chunk,
    seal_envelope,
    unpack_envelope,
    verify_chunk_address,
)
from parityfs.erasure.reed_solomon import ReedSolomonCodec
from parityfs.exceptions import (
    AuthenticationError,
    CryptoError,
    EnvelopeFormatError,
    InvalidKeyError,
    KeyNotFoundError,
    ParityFSError,
)
from parityfs.metadata.catalog import MetadataCatalog
from parityfs.metadata.manifest import ChunkInput, build_manifest, verify_manifest_integrity
from parityfs.models import (
    ChunkingConfig,
    CipherAlgorithm,
    EncryptionEnvelopeMeta,
    ErasureConfig,
    NodeRecord,
    NodeStatus,
    ShardPlacement,
)


def _flip_byte(data: bytes, index: int, mask: int = 0x01) -> bytes:
    buf = bytearray(data)
    buf[index] ^= mask
    return bytes(buf)


def test_crypto_exception_hierarchy_and_key_generation() -> None:
    assert issubclass(CryptoError, ParityFSError)
    assert issubclass(InvalidKeyError, CryptoError)
    assert issubclass(InvalidKeyError, ValueError)
    assert issubclass(KeyNotFoundError, CryptoError)
    assert issubclass(EnvelopeFormatError, CryptoError)
    assert issubclass(EnvelopeFormatError, ValueError)
    assert issubclass(AuthenticationError, CryptoError)

    enc_a = generate_encryption_key()
    enc_b = generate_encryption_key()
    addr_a = generate_addressing_key()
    addr_b = generate_addressing_key()

    assert len(enc_a) == KEY_SIZE == 32
    assert len(addr_a) == KEY_SIZE == 32
    assert enc_a != enc_b
    assert addr_a != addr_b


def test_hkdf_subkey_derivation_and_input_validation() -> None:
    master = b"\x42" * 32
    k1 = derive_subkey(master, info=b"parityfs:enc:v1")
    k1_repeat = derive_subkey(bytearray(master), info=memoryview(b"parityfs:enc:v1"))
    k2 = derive_subkey(master, info=b"parityfs:addr:v1")
    k3 = derive_subkey(master, info=b"parityfs:enc:v1", salt=b"tenant-alpha")

    assert len(k1) == 32
    assert k1 == k1_repeat
    assert k1 != k2
    assert k1 != k3

    with pytest.raises(InvalidKeyError):
        derive_subkey(b"too-short", info=b"ctx")
    with pytest.raises(InvalidKeyError):
        derive_subkey("not-bytes", info=b"ctx")  # type: ignore[arg-type]
    with pytest.raises(CryptoError):
        derive_subkey(master, info=b"ctx", length=8)
    with pytest.raises(CryptoError):
        derive_subkey(master, info=b"ctx", length=True)  # type: ignore[arg-type]


def test_keyed_blake2b_chunk_addressing_properties_and_verification() -> None:
    key_a = b"\x11" * 32
    key_b = b"\x22" * 32
    chunk = b"fastcdc-chunk-payload-" * 64

    addr_a = compute_chunk_address(chunk, key_a)
    assert len(addr_a) == DEFAULT_DIGEST_SIZE * 2 == 64
    assert addr_a == addr_a.lower()
    assert addr_a == compute_chunk_address(bytearray(chunk), bytearray(key_a))
    assert addr_a == compute_chunk_address(memoryview(chunk), memoryview(key_a))

    # Keyed addressing separates identical plaintexts under distinct keys and avoids plain unkeyed hashes.
    addr_b = compute_chunk_address(chunk, key_b)
    plain_blake2b = hashlib.blake2b(chunk, digest_size=32, person=DEFAULT_ADDRESS_PERSON).hexdigest()
    assert addr_a != addr_b
    assert addr_a != plain_blake2b
    assert addr_a != hashlib.sha256(chunk).hexdigest()

    # Domain separation via personalization prevents cross-domain collisions.
    addr_other_person = compute_chunk_address(chunk, key_a, person=b"other-domain-v1")
    assert addr_a != addr_other_person

    verify_chunk_address(chunk, addr_a, key_a)
    verify_chunk_address(chunk, addr_a.upper(), key_a)

    with pytest.raises(AuthenticationError):
        verify_chunk_address(chunk + b"!", addr_a, key_a)
    with pytest.raises(AuthenticationError):
        verify_chunk_address(chunk, addr_a, key_b)
    with pytest.raises(AuthenticationError):
        verify_chunk_address(chunk, _flip_byte(addr_a.encode(), 0, 0x01).decode(), key_a)

    # Validation errors on bad keys, bad data types, bad digest sizes, or bad personalization.
    with pytest.raises(InvalidKeyError):
        compute_chunk_address(chunk, b"short-key")
    with pytest.raises(InvalidKeyError):
        compute_chunk_address(chunk, b"x" * 65)
    with pytest.raises(TypeError):
        compute_chunk_address("not-bytes", key_a)  # type: ignore[arg-type]
    with pytest.raises(CryptoError):
        compute_chunk_address(chunk, key_a, digest_size=15)
    with pytest.raises(CryptoError):
        compute_chunk_address(chunk, key_a, digest_size=True)  # type: ignore[arg-type]
    with pytest.raises(CryptoError):
        compute_chunk_address(chunk, key_a, person=b"p" * 17)


def test_aad_length_prefix_prevents_boundary_ambiguity() -> None:
    aad_1 = build_aad(key_id="tenant:a", key_version=1, aad_context="b")
    aad_2 = build_aad(key_id="tenant", key_version=1, aad_context="a:b")
    aad_none = build_aad(key_id="k1", key_version=1, chunk_id=None)
    aad_set = build_aad(key_id="k1", key_version=1, chunk_id="aa" * 32)

    assert aad_1 != aad_2
    assert aad_none != aad_set


def test_seal_and_open_chunk_and_envelope_roundtrip() -> None:
    enc_key = generate_encryption_key()
    addr_key = generate_addressing_key()

    for size in (0, 1, 15, 16, 63, 4097):
        plaintext = random.Random(size).randbytes(size)
        chunk_id = compute_chunk_address(plaintext, addr_key)

        sealed_1 = seal_chunk(
            plaintext,
            enc_key,
            key_id="dek-main",
            key_version=2,
            aad_context="bucket=logs",
            chunk_id=chunk_id,
        )
        sealed_2 = seal_chunk(
            bytearray(plaintext),
            memoryview(enc_key),
            key_id="dek-main",
            key_version=2,
            aad_context="bucket=logs",
            chunk_id=chunk_id,
        )

        assert sealed_1.raw_size == size
        assert sealed_1.stored_size == len(sealed_1.ciphertext) == size + TAG_SIZE
        assert sealed_1.chunk_id == chunk_id
        assert sealed_1.meta.algorithm == CipherAlgorithm.CHACHA20_POLY1305
        assert sealed_1.meta.key_id == "dek-main"
        assert sealed_1.meta.key_version == 2
        assert sealed_1.meta.nonce_hex is not None
        assert len(bytes.fromhex(sealed_1.meta.nonce_hex)) == NONCE_SIZE
        # Random 96-bit nonces ensure distinct ciphertexts for repeated plaintexts.
        assert sealed_1.meta.nonce_hex != sealed_2.meta.nonce_hex
        if size > 0:
            assert sealed_1.ciphertext != plaintext

        recovered = open_chunk(
            sealed_1.ciphertext,
            sealed_1.meta,
            enc_key,
            expected_chunk_id=chunk_id,
            expected_aad_context="bucket=logs",
        )
        assert recovered == plaintext

        packed = pack_envelope(sealed_1)
        assert packed.startswith(ENVELOPE_MAGIC + bytes([ENVELOPE_FORMAT_VERSION]))
        unpacked_meta, unpacked_cid, unpacked_ct = unpack_envelope(packed)
        assert unpacked_meta == sealed_1.meta
        assert unpacked_cid == chunk_id
        assert unpacked_ct == sealed_1.ciphertext

        opened = open_envelope(
            packed,
            enc_key,
            expected_chunk_id=chunk_id,
            expected_aad_context="bucket=logs",
        )
        assert opened.plaintext == plaintext
        assert opened.chunk_id == chunk_id
        assert opened.meta == sealed_1.meta

    # Explicit seal_envelope / open_envelope without chunk_id binding also round-trips.
    raw_env = seal_envelope(b"hello-envelope", enc_key, key_id="k-direct", aad_context="v1")
    opened_direct = open_envelope(raw_env, enc_key)
    assert opened_direct.plaintext == b"hello-envelope"
    assert opened_direct.chunk_id is None


def test_seal_rejects_invalid_key_nonce_and_plaintext_types() -> None:
    enc_key = generate_encryption_key()

    with pytest.raises(InvalidKeyError):
        seal_chunk(b"abc", b"short")
    with pytest.raises(InvalidKeyError):
        seal_chunk(b"abc", b"x" * 33)
    with pytest.raises(InvalidKeyError):
        seal_chunk(b"abc", enc_key, key_id="   ")
    with pytest.raises(InvalidKeyError):
        seal_chunk(b"abc", enc_key, key_version=0)
    with pytest.raises(InvalidKeyError):
        seal_chunk(b"abc", enc_key, key_version=True)  # type: ignore[arg-type]
    with pytest.raises(EnvelopeFormatError):
        seal_chunk(b"abc", enc_key, nonce=b"too-short")
    with pytest.raises(TypeError):
        seal_chunk("not-bytes", enc_key)  # type: ignore[arg-type]


def test_tamper_rejection_on_detached_ciphertext_and_metadata() -> None:
    enc_key = generate_encryption_key()
    wrong_key = generate_encryption_key()
    addr_key = generate_addressing_key()
    plaintext = b"sensitive-erasure-coded-block-" * 8
    chunk_id = compute_chunk_address(plaintext, addr_key)

    sealed = seal_chunk(
        plaintext,
        enc_key,
        key_id="kek-prod",
        key_version=1,
        aad_context="tenant=alpha",
        chunk_id=chunk_id,
    )

    # 1. Flip every bit position at boundaries of ciphertext and Poly1305 tag.
    for pos in (0, 1, len(plaintext) // 2, len(plaintext) - 1, len(plaintext), len(sealed.ciphertext) - 1):
        tampered_ct = _flip_byte(sealed.ciphertext, pos)
        with pytest.raises(AuthenticationError):
            open_chunk(tampered_ct, sealed.meta, enc_key, expected_chunk_id=chunk_id)

    # 2. Truncation and extension of ciphertext.
    with pytest.raises(AuthenticationError):
        open_chunk(sealed.ciphertext[:-1], sealed.meta, enc_key, expected_chunk_id=chunk_id)
    with pytest.raises(AuthenticationError):
        open_chunk(sealed.ciphertext[:8], sealed.meta, enc_key, expected_chunk_id=chunk_id)
    with pytest.raises(AuthenticationError):
        open_chunk(sealed.ciphertext + b"\x00", sealed.meta, enc_key, expected_chunk_id=chunk_id)

    # Empty-payload tag truncation (< 16 bytes) must also raise AuthenticationError.
    empty_sealed = seal_chunk(b"", enc_key, key_id="kek-prod")
    with pytest.raises(AuthenticationError):
        open_chunk(empty_sealed.ciphertext[:-1], empty_sealed.meta, enc_key)

    # 3. Wrong key.
    with pytest.raises(AuthenticationError):
        open_chunk(sealed.ciphertext, sealed.meta, wrong_key, expected_chunk_id=chunk_id)

    # 4. Nonce tampering or missing nonce.
    assert sealed.meta.nonce_hex is not None
    bad_nonce = bytearray.fromhex(sealed.meta.nonce_hex)
    bad_nonce[0] ^= 0x80
    with pytest.raises(AuthenticationError):
        open_chunk(
            sealed.ciphertext,
            sealed.meta.model_copy(update={"nonce_hex": bad_nonce.hex()}),
            enc_key,
            expected_chunk_id=chunk_id,
        )
    with pytest.raises(EnvelopeFormatError):
        open_chunk(
            sealed.ciphertext,
            sealed.meta.model_copy(update={"nonce_hex": None}),
            enc_key,
            expected_chunk_id=chunk_id,
        )

    # 5. Algorithm downgrade attack (NONE).
    with pytest.raises(EnvelopeFormatError):
        open_chunk(
            sealed.ciphertext,
            sealed.meta.model_copy(update={"algorithm": CipherAlgorithm.NONE}),
            enc_key,
            expected_chunk_id=chunk_id,
        )

    # 6. Metadata tampering: key_id, key_version, aad_context, and cross-chunk chunk_id swap.
    with pytest.raises(AuthenticationError):
        open_chunk(
            sealed.ciphertext,
            sealed.meta.model_copy(update={"key_id": "kek-other"}),
            enc_key,
            expected_chunk_id=chunk_id,
        )
    with pytest.raises(AuthenticationError):
        open_chunk(
            sealed.ciphertext,
            sealed.meta.model_copy(update={"key_version": 2}),
            enc_key,
            expected_chunk_id=chunk_id,
        )
    with pytest.raises(AuthenticationError):
        open_chunk(
            sealed.ciphertext,
            sealed.meta.model_copy(update={"aad_context": "tenant=beta"}),
            enc_key,
            expected_chunk_id=chunk_id,
        )
    with pytest.raises(AuthenticationError):
        open_chunk(
            sealed.ciphertext,
            sealed.meta,
            enc_key,
            expected_chunk_id=chunk_id,
            expected_aad_context="tenant=beta",
        )
    other_chunk_id = compute_chunk_address(b"other-chunk", addr_key)
    with pytest.raises(AuthenticationError):
        open_chunk(sealed.ciphertext, sealed.meta, enc_key, expected_chunk_id=other_chunk_id)
    with pytest.raises(AuthenticationError):
        open_chunk(sealed.ciphertext, sealed.meta, enc_key, expected_chunk_id=None)


def test_tamper_rejection_across_every_byte_of_packed_envelope() -> None:
    enc_key = generate_encryption_key()
    addr_key = generate_addressing_key()
    plaintext = b"packed-envelope-integrity-check"
    chunk_id = compute_chunk_address(plaintext, addr_key)

    packed = seal_envelope(
        plaintext,
        enc_key,
        key_id="env-key",
        key_version=4,
        aad_context="zone=eu-west",
        chunk_id=chunk_id,
    )

    # Flipping ANY byte in the entire serialized envelope must be rejected.
    for byte_index in range(len(packed)):
        mutated = _flip_byte(packed, byte_index, 0x01)
        with pytest.raises(CryptoError):
            open_envelope(mutated, enc_key, expected_chunk_id=chunk_id)

    # Truncating or appending garbage must be rejected.
    for cut in range(len(packed)):
        with pytest.raises(CryptoError):
            open_envelope(packed[:cut], enc_key, expected_chunk_id=chunk_id)
    with pytest.raises(AuthenticationError):
        open_envelope(packed + b"\xff", enc_key, expected_chunk_id=chunk_id)


def test_keyring_rotation_metadata_rekey_revocation_and_secret_hygiene() -> None:
    ring = KeyRing.generate(key_id="cluster-dek")
    initial_meta = ring.get_metadata()
    assert initial_meta.active_key_id == "cluster-dek"
    assert initial_meta.active_key_version == 1
    assert initial_meta.rotation_epoch == 1
    assert initial_meta.last_rotated_at is None
    assert len(initial_meta.versions) == 1
    assert initial_meta.versions[0].status == KeyStatus.ACTIVE

    # Seal chunk under v1
    plaintext = b"chunk-surviving-key-rotation-" * 20
    sealed_v1 = ring.seal_chunk(plaintext, aad_context="ns=prod")
    assert sealed_v1.chunk_id is not None
    assert sealed_v1.meta.key_id == "cluster-dek"
    assert sealed_v1.meta.key_version == 1
    assert ring.needs_rotation(sealed_v1.meta) is False

    # Rotate to v2 (retiring v1)
    v2_record = ring.rotate_key()
    assert v2_record.key_id == "cluster-dek"
    assert v2_record.key_version == 2
    assert v2_record.status == KeyStatus.ACTIVE
    assert v2_record.rotated_from_version == 1
    assert ring.needs_rotation(sealed_v1.meta) is True

    v1_record = ring.get_key_record("cluster-dek", 1)
    assert v1_record.status == KeyStatus.RETIRED
    assert v1_record.retired_at is not None

    # Metadata JSON round-trip preserves rotation history without leaking key bytes
    rotated_meta = ring.get_metadata()
    assert rotated_meta.rotation_epoch == 2
    assert rotated_meta.active_key_version == 2
    assert KeyRotationMetadata.model_validate_json(rotated_meta.model_dump_json()) == rotated_meta

    # Old v1 chunks still decrypt; new chunks encrypt under v2
    assert ring.open_chunk(sealed_v1.ciphertext, sealed_v1.meta, chunk_id=sealed_v1.chunk_id) == plaintext

    sealed_v2 = ring.seal_chunk(plaintext, aad_context="ns=prod")
    assert sealed_v2.meta.key_version == 2
    # Addressing key stays stable across encryption key rotation, preserving chunk_id deduplication.
    assert sealed_v2.chunk_id == sealed_v1.chunk_id
    assert ring.needs_rotation(sealed_v2.meta) is False

    # Rekey v1 chunk forward to v2 (detached and packed)
    rekeyed = ring.rekey_chunk(sealed_v1.ciphertext, sealed_v1.meta, chunk_id=sealed_v1.chunk_id)
    assert rekeyed.chunk_id == sealed_v1.chunk_id
    assert rekeyed.meta.key_version == 2
    assert rekeyed.meta.nonce_hex != sealed_v1.meta.nonce_hex
    assert ring.needs_rotation(rekeyed.meta) is False
    assert ring.open_chunk(rekeyed.ciphertext, rekeyed.meta, chunk_id=rekeyed.chunk_id) == plaintext

    env_v1 = pack_envelope(sealed_v1)
    env_v2 = ring.rekey_envelope(env_v1)
    opened_v2 = ring.open_envelope(env_v2)
    assert opened_v2.plaintext == plaintext
    assert opened_v2.chunk_id == sealed_v1.chunk_id
    assert opened_v2.meta.key_version == 2

    # Key-confusion tamper check: claim v1 ciphertext was encrypted with v2 key version
    with pytest.raises(AuthenticationError):
        ring.open_chunk(
            sealed_v1.ciphertext,
            sealed_v1.meta.model_copy(update={"key_version": 2}),
            chunk_id=sealed_v1.chunk_id,
        )

    # Rotate across a new key_id
    v_new_id = ring.rotate_key(new_key_id="cluster-dek-2027")
    assert v_new_id.key_id == "cluster-dek-2027"
    assert v_new_id.key_version == 1
    assert ring.needs_rotation(rekeyed.meta) is True

    # Cannot revoke the currently active key; retired keys can be revoked and then rejected.
    with pytest.raises(CryptoError):
        ring.revoke_key("cluster-dek-2027", 1)

    revoked_v1 = ring.revoke_key("cluster-dek", 1)
    assert revoked_v1.status == KeyStatus.REVOKED
    with pytest.raises(InvalidKeyError):
        ring.open_chunk(sealed_v1.ciphertext, sealed_v1.meta, chunk_id=sealed_v1.chunk_id)
    with pytest.raises(InvalidKeyError):
        ring.rekey_chunk(sealed_v1.ciphertext, sealed_v1.meta, chunk_id=sealed_v1.chunk_id)

    with pytest.raises(KeyNotFoundError):
        ring.open_chunk(
            sealed_v1.ciphertext,
            sealed_v1.meta.model_copy(update={"key_version": 99}),
            chunk_id=sealed_v1.chunk_id,
        )


def test_keyring_master_key_derivation_secret_hygiene_and_address_verification() -> None:
    master = os.urandom(32)
    ring_a = KeyRing.from_master_key(master, key_id="tenant-a", salt=b"salt-1")
    ring_b = KeyRing.from_master_key(master, key_id="tenant-a", salt=b"salt-1")

    payload = b"deterministic-master-key-test"
    env = ring_a.seal_envelope(payload)
    opened = ring_b.open_envelope(env)
    assert opened.plaintext == payload
    assert opened.chunk_id == ring_b.compute_address(payload)

    # Master-key rotation produces matching v2 keys deterministically.
    ring_a.rotate_from_master_key(master, salt=b"salt-1")
    ring_b.rotate_from_master_key(master, salt=b"salt-1")
    env_v2 = ring_a.seal_envelope(payload)
    assert ring_b.open_envelope(env_v2).plaintext == payload

    # Secrets must never appear in repr or serialized rotation metadata.
    raw_enc = b"\xab" * 32
    raw_addr = b"\xcd" * 32
    hygiene_ring = KeyRing(raw_enc, key_id="hygiene", addressing_key=raw_addr)
    repr_text = repr(hygiene_ring)
    meta_json = hygiene_ring.get_metadata().model_dump_json()
    assert raw_enc.hex() not in repr_text
    assert raw_addr.hex() not in repr_text
    assert raw_enc.hex() not in meta_json
    assert raw_addr.hex() not in meta_json

    # Test top-level package re-exports and bind_address=False flows.
    assert parityfs.KeyRing is KeyRing
    assert parityfs.seal_chunk is seal_chunk
    assert parityfs.open_chunk is open_chunk
    assert parityfs.compute_chunk_address is compute_chunk_address

    unbound = hygiene_ring.seal_chunk(b"unbound-payload", bind_address=False)
    assert unbound.chunk_id is None
    assert hygiene_ring.open_chunk(unbound.ciphertext, unbound.meta) == b"unbound-payload"
    rekeyed_unbound = hygiene_ring.rekey_chunk(
        unbound.ciphertext,
        unbound.meta,
        new_aad_context="rotated=1",
    )
    assert rekeyed_unbound.chunk_id is None
    assert rekeyed_unbound.meta.aad_context == "rotated=1"
    assert (
        hygiene_ring.open_chunk(
            rekeyed_unbound.ciphertext,
            rekeyed_unbound.meta,
            expected_aad_context="rotated=1",
        )
        == b"unbound-payload"
    )

    # Algorithm downgrade on KeyRing must raise EnvelopeFormatError before key lookup.
    with pytest.raises(EnvelopeFormatError):
        hygiene_ring.open_chunk(
            unbound.ciphertext,
            unbound.meta.model_copy(update={"algorithm": CipherAlgorithm.NONE}),
        )

    # Detect forged ciphertext if an attacker holds only the encryption key (not addressing key).
    forged_plaintext = b"forged-chunk-data"
    fake_cid = hygiene_ring.compute_address(b"legitimate-chunk-data")
    forged_seal = seal_chunk(forged_plaintext, raw_enc, key_id="hygiene", key_version=1, chunk_id=fake_cid)
    with pytest.raises(AuthenticationError):
        hygiene_ring.open_chunk(forged_seal.ciphertext, forged_seal.meta, chunk_id=fake_cid)


def test_keyring_concurrent_seal_open_and_address_rotation() -> None:
    ring = KeyRing.generate(key_id="concurrent")
    before_addr = ring.compute_address(b"same-chunk")
    new_addr_ver = ring.rotate_addressing_key()
    assert new_addr_ver == 2
    assert ring.compute_address(b"same-chunk") != before_addr

    def worker(idx: int) -> bytes:
        msg = f"worker-payload-{idx}".encode() * 32
        sealed = ring.seal_chunk(msg, aad_context=f"w={idx}")
        return ring.open_chunk(
            sealed.ciphertext,
            sealed.meta,
            chunk_id=sealed.chunk_id,
            expected_aad_context=f"w={idx}",
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(worker, range(24)))
    assert len(results) == 24
    assert all(res.startswith(b"worker-payload-") for res in results)


def test_end_to_end_fastcdc_aead_erasure_catalog_and_tamper_rejection(tmp_path: Path) -> None:
    rng = random.Random(2026)
    base_data = rng.randbytes(80 * 1024 + 53)
    edited_data = rng.randbytes(64) + base_data

    chunking = ChunkingConfig(algorithm="fastcdc", min_size=1024, avg_size=4096, max_size=16384)
    erasure = ErasureConfig(data_shards=4, parity_shards=2)
    codec = ReedSolomonCodec.from_config(erasure)
    ring = KeyRing.generate(key_id="cluster-kek")

    shard_store: dict[str, list[bytes]] = {}

    with MetadataCatalog(tmp_path / "catalog.db") as catalog:
        for i in range(erasure.total_shards):
            catalog.register_node(
                NodeRecord(
                    node_id=f"node-{i}",
                    endpoint=f"http://127.0.0.1:{9300 + i}",
                    status=NodeStatus.ONLINE,
                )
            )

        sealed_meta_cache: dict[str, tuple[int, EncryptionEnvelopeMeta, tuple[ShardPlacement, ...]]] = {}

        for key, payload in (("obj/v1.bin", base_data), ("obj/v2.bin", edited_data)):
            chunks: list[Chunk] = FastCDCChunker.from_config(chunking).chunk(payload)
            inputs: list[ChunkInput] = []
            new_chunk_ids: set[str] = set()
            for chunk in chunks:
                cid = ring.compute_address(chunk.data)
                if cid in sealed_meta_cache:
                    stored_size, enc_meta, placements = sealed_meta_cache[cid]
                else:
                    sealed = ring.seal_chunk(chunk.data, aad_context="cluster=local")
                    assert sealed.chunk_id == cid
                    shards = codec.encode(sealed.ciphertext)
                    shard_store[cid] = shards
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
                    stored_size = sealed.stored_size
                    enc_meta = sealed.meta
                    sealed_meta_cache[cid] = (stored_size, enc_meta, placements)
                    new_chunk_ids.add(cid)

                inputs.append(
                    ChunkInput(
                        chunk_id=cid,
                        raw_size=chunk.length,
                        stored_size=stored_size,
                        encryption=enc_meta,
                        shards=placements,
                    )
                )

            manifest, descriptors = build_manifest(
                object_key=key,
                chunk_inputs=inputs,
                content_sha256=hashlib.sha256(payload).hexdigest(),
                erasure=erasure,
                chunking=chunking,
            )
            verify_manifest_integrity(manifest, {d.chunk_id: d for d in descriptors})
            fresh_descriptors = [d for d in descriptors if d.chunk_id in new_chunk_ids]
            catalog.put_manifest(manifest, fresh_descriptors)

        stats = catalog.get_stats()
        assert stats.active_objects == 2
        assert stats.dedup_ratio >= 1.80

        # Rotate cluster key; existing encrypted objects must still read and recover across 2 shard losses.
        ring.rotate_key()
        inspected = catalog.inspect_manifest("obj/v2.bin")
        reassembled = bytearray()
        for entry in inspected.manifest.chunks:
            desc = inspected.chunks[entry.chunk_id]
            assert desc.encryption is not None
            assert ring.needs_rotation(desc.encryption) is True

            shards = shard_store[entry.chunk_id]
            degraded: list[bytes | None] = [
                None if idx in (0, 5) else shard for idx, shard in enumerate(shards)
            ]
            recovered_ct = codec.decode(degraded, original_size=desc.stored_size)
            plaintext = ring.open_chunk(
                recovered_ct,
                desc.encryption,
                chunk_id=desc.chunk_id,
                expected_aad_context="cluster=local",
            )
            reassembled.extend(plaintext)

        assert bytes(reassembled) == edited_data

        # Silent bit-rot on a shard without repair is caught immediately by Poly1305 AEAD tag.
        first_entry = inspected.manifest.chunks[0]
        first_desc = inspected.chunks[first_entry.chunk_id]
        assert first_desc.encryption is not None
        corrupted_shards = list(shard_store[first_entry.chunk_id])
        corrupted_shards[1] = _flip_byte(corrupted_shards[1], 0)
        corrupted_ct = codec.decode(
            [corrupted_shards[0], corrupted_shards[1], corrupted_shards[2], corrupted_shards[3], None, None],
            original_size=first_desc.stored_size,
        )
        with pytest.raises(AuthenticationError):
            ring.open_chunk(corrupted_ct, first_desc.encryption, chunk_id=first_desc.chunk_id)
