"""ChaCha20-Poly1305 AEAD chunk envelopes, keyed BLAKE2b addressing, and key rotation."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import struct
import threading
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TypeAlias

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from parityfs.exceptions import (
    AuthenticationError,
    CryptoError,
    EnvelopeFormatError,
    InvalidKeyError,
    KeyNotFoundError,
)
from parityfs.models import (
    CipherAlgorithm,
    EncryptionEnvelopeMeta,
    HexDigest,
    UtcDatetime,
    utc_now,
)

BufferLike: TypeAlias = bytes | bytearray | memoryview

KEY_SIZE = 32
NONCE_SIZE = 12
TAG_SIZE = 16
DEFAULT_DIGEST_SIZE = 32
MIN_ADDRESSING_KEY_SIZE = 16
MAX_ADDRESSING_KEY_SIZE = 64
DEFAULT_ADDRESS_PERSON = b"parityfs-addr-v1"
ENVELOPE_MAGIC = b"PFSE"
ENVELOPE_FORMAT_VERSION = 1

_AAD_DOMAIN = b"parityfs.envelope.aad.v1"
_KFP_PERSON = b"parityfs-kfp-v1"
_HEADER_STRUCT = struct.Struct(">4sBBBHQHH")
_ALGO_ID_CHACHA20_POLY1305 = 1
_FLAG_HAS_CHUNK_ID = 0x01
_HEX_DIGEST_RE = re.compile(r"^[0-9a-fA-F]{32,128}$")


class KeyStatus(StrEnum):
    """Lifecycle status of an encryption key version in a KeyRing."""

    ACTIVE = "active"
    RETIRED = "retired"
    REVOKED = "revoked"


class KeyVersionRecord(BaseModel):
    """Public key-rotation metadata for one encryption key version (no secrets)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key_id: str = Field(min_length=1, max_length=128)
    key_version: int = Field(ge=1)
    status: KeyStatus = KeyStatus.ACTIVE
    algorithm: CipherAlgorithm = CipherAlgorithm.CHACHA20_POLY1305
    key_fingerprint: HexDigest
    created_at: UtcDatetime = Field(default_factory=utc_now)
    rotated_at: UtcDatetime | None = None
    retired_at: UtcDatetime | None = None
    revoked_at: UtcDatetime | None = None
    rotated_from_version: int | None = Field(default=None, ge=1)


class KeyRotationMetadata(BaseModel):
    """Snapshot of active key state, rotation epoch, and version history."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active_key_id: str = Field(min_length=1, max_length=128)
    active_key_version: int = Field(ge=1)
    rotation_epoch: int = Field(default=1, ge=1)
    addressing_key_id: str = Field(min_length=1, max_length=128)
    addressing_key_version: int = Field(default=1, ge=1)
    addressing_key_fingerprint: HexDigest
    last_rotated_at: UtcDatetime | None = None
    versions: tuple[KeyVersionRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class SealedChunk:
    """Detached ChaCha20-Poly1305 AEAD ciphertext paired with envelope metadata."""

    chunk_id: str | None
    ciphertext: bytes
    raw_size: int
    stored_size: int
    meta: EncryptionEnvelopeMeta


@dataclass(frozen=True, slots=True)
class OpenedEnvelope:
    """Decrypted chunk payload extracted from a self-contained AEAD envelope."""

    plaintext: bytes
    chunk_id: str | None
    meta: EncryptionEnvelopeMeta


@dataclass(slots=True)
class _KeyEntry:
    key_id: str
    key_version: int
    key_bytes: bytes = field(repr=False)
    algorithm: CipherAlgorithm
    status: KeyStatus
    key_fingerprint: str
    created_at: datetime
    rotated_at: datetime | None = None
    retired_at: datetime | None = None
    revoked_at: datetime | None = None
    rotated_from_version: int | None = None

    def to_record(self) -> KeyVersionRecord:
        return KeyVersionRecord(
            key_id=self.key_id,
            key_version=self.key_version,
            status=self.status,
            algorithm=self.algorithm,
            key_fingerprint=self.key_fingerprint,
            created_at=self.created_at,
            rotated_at=self.rotated_at,
            retired_at=self.retired_at,
            revoked_at=self.revoked_at,
            rotated_from_version=self.rotated_from_version,
        )


def _to_bytes(data: BufferLike, *, name: str = "data") -> bytes:
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"{name} must be a bytes-like object (bytes, bytearray, memoryview), "
            f"got {type(data).__name__}"
        )
    if isinstance(data, bytes):
        return data
    if isinstance(data, bytearray):
        return bytes(data)
    view = data.cast("B") if data.format != "B" else data
    return view.tobytes()


def _validate_int(
    value: int,
    *,
    minimum: int = 1,
    maximum: int | None = None,
    name: str,
    exc_cls: type[CryptoError] = InvalidKeyError,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise exc_cls(f"{name} must be an integer, got {value!r}")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise exc_cls(f"{name} must be {bound}, got {value}")
    return value


def _validate_key_bytes(
    key: BufferLike,
    *,
    exact_len: int | None = None,
    min_len: int = MIN_ADDRESSING_KEY_SIZE,
    max_len: int = MAX_ADDRESSING_KEY_SIZE,
    name: str = "key",
) -> bytes:
    if not isinstance(key, (bytes, bytearray, memoryview)):
        raise InvalidKeyError(f"{name} must be bytes-like, got {type(key).__name__}")
    raw = _to_bytes(key, name=name)
    if exact_len is not None:
        if len(raw) != exact_len:
            raise InvalidKeyError(f"{name} must be exactly {exact_len} bytes, got {len(raw)}")
    elif not (min_len <= len(raw) <= max_len):
        raise InvalidKeyError(
            f"{name} length must be between {min_len} and {max_len} bytes, got {len(raw)}"
        )
    return raw


def _validate_nonce(nonce: BufferLike | None) -> bytes:
    if nonce is None:
        return os.urandom(NONCE_SIZE)
    if not isinstance(nonce, (bytes, bytearray, memoryview)):
        raise EnvelopeFormatError(f"nonce must be bytes-like, got {type(nonce).__name__}")
    raw = _to_bytes(nonce, name="nonce")
    if len(raw) != NONCE_SIZE:
        raise EnvelopeFormatError(f"nonce must be exactly {NONCE_SIZE} bytes, got {len(raw)}")
    return raw


def _validate_key_id(key_id: str, *, name: str = "key_id") -> str:
    if not isinstance(key_id, str):
        raise InvalidKeyError(f"{name} must be a string, got {type(key_id).__name__}")
    if "\x00" in key_id or "\n" in key_id or "\r" in key_id:
        raise InvalidKeyError(f"{name} must not contain control characters")
    if not key_id.strip() or len(key_id) > 128:
        raise InvalidKeyError(f"{name} must be a non-empty string up to 128 characters")
    return key_id


def _validate_aad_context(aad_context: str) -> str:
    if not isinstance(aad_context, str):
        raise EnvelopeFormatError(
            f"aad_context must be a string, got {type(aad_context).__name__}"
        )
    if len(aad_context) > 512:
        raise EnvelopeFormatError(f"aad_context length {len(aad_context)} exceeds 512 chars")
    return aad_context


def _normalize_chunk_id(chunk_id: str | None) -> str | None:
    if chunk_id is None:
        return None
    if not isinstance(chunk_id, str):
        raise EnvelopeFormatError(f"chunk_id must be a string, got {type(chunk_id).__name__}")
    if not _HEX_DIGEST_RE.fullmatch(chunk_id) or len(chunk_id) % 2 != 0:
        raise EnvelopeFormatError(
            "chunk_id must be an even-length hex string between 32 and 128 chars"
        )
    return chunk_id.lower()


def _compute_key_fingerprint(key_bytes: bytes, *, label: bytes) -> str:
    return hashlib.blake2b(label, key=key_bytes, digest_size=16, person=_KFP_PERSON).hexdigest()


def _pack_len_prefixed_u16(raw: bytes, *, name: str) -> bytes:
    if len(raw) > 0xFFFF:
        raise EnvelopeFormatError(f"{name} exceeds 65535 bytes")
    return struct.pack(">H", len(raw)) + raw


def _pack_len_prefixed_u32(raw: bytes) -> bytes:
    return struct.pack(">I", len(raw)) + raw


def generate_encryption_key() -> bytes:
    """Generate a fresh 256-bit ChaCha20-Poly1305 encryption key."""
    return ChaCha20Poly1305.generate_key()


def generate_addressing_key() -> bytes:
    """Generate a fresh 256-bit key for keyed BLAKE2b chunk addressing."""
    return os.urandom(KEY_SIZE)


def derive_subkey(
    master_key: BufferLike,
    *,
    info: BufferLike,
    salt: BufferLike | None = None,
    length: int = KEY_SIZE,
) -> bytes:
    """Derive a domain-separated subkey from a master secret using HKDF-SHA256."""
    master_bytes = _validate_key_bytes(
        master_key,
        min_len=MIN_ADDRESSING_KEY_SIZE,
        max_len=1024,
        name="master_key",
    )
    info_bytes = _to_bytes(info, name="info")
    salt_bytes = _to_bytes(salt, name="salt") if salt is not None else None
    key_len = _validate_int(length, minimum=16, maximum=64, name="length", exc_cls=CryptoError)

    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=key_len,
        salt=salt_bytes,
        info=info_bytes,
    )
    return hkdf.derive(master_bytes)


def compute_chunk_address(
    data: BufferLike,
    addressing_key: BufferLike,
    *,
    digest_size: int = DEFAULT_DIGEST_SIZE,
    person: BufferLike = DEFAULT_ADDRESS_PERSON,
) -> str:
    """Compute a keyed BLAKE2b hex chunk address for deduplication without oracle leaks."""
    payload = _to_bytes(data, name="data")
    key_bytes = _validate_key_bytes(
        addressing_key,
        min_len=MIN_ADDRESSING_KEY_SIZE,
        max_len=MAX_ADDRESSING_KEY_SIZE,
        name="addressing_key",
    )
    size = _validate_int(
        digest_size,
        minimum=16,
        maximum=64,
        name="digest_size",
        exc_cls=CryptoError,
    )
    person_bytes = _to_bytes(person, name="person")
    if len(person_bytes) > 16:
        raise CryptoError(f"BLAKE2b person must be at most 16 bytes, got {len(person_bytes)}")

    return hashlib.blake2b(
        payload,
        digest_size=size,
        key=key_bytes,
        person=person_bytes,
    ).hexdigest()


def verify_chunk_address(
    data: BufferLike,
    expected_address: str,
    addressing_key: BufferLike,
    *,
    digest_size: int | None = None,
    person: BufferLike = DEFAULT_ADDRESS_PERSON,
) -> None:
    """Verify a chunk payload matches its keyed BLAKE2b address in constant time."""
    if not isinstance(expected_address, str):
        raise CryptoError(
            f"expected_address must be a string, got {type(expected_address).__name__}"
        )
    if len(expected_address) < 32 or len(expected_address) > 128 or len(expected_address) % 2 != 0:
        raise CryptoError("expected_address must be an even-length string between 32 and 128 chars")

    effective_size = len(expected_address) // 2 if digest_size is None else digest_size
    computed = compute_chunk_address(
        data,
        addressing_key,
        digest_size=effective_size,
        person=person,
    )
    if not hmac.compare_digest(computed, expected_address.lower()):
        raise AuthenticationError("keyed BLAKE2b chunk address verification failed")


def build_aad(
    *,
    algorithm: CipherAlgorithm = CipherAlgorithm.CHACHA20_POLY1305,
    key_id: str,
    key_version: int = 1,
    aad_context: str = "",
    chunk_id: str | None = None,
) -> bytes:
    """Construct length-prefixed Additional Authenticated Data for AEAD binding."""
    if algorithm != CipherAlgorithm.CHACHA20_POLY1305:
        raise EnvelopeFormatError(f"unsupported AEAD algorithm {algorithm!r}")
    valid_key_id = _validate_key_id(key_id)
    valid_version = _validate_int(key_version, minimum=1, name="key_version")
    valid_ctx = _validate_aad_context(aad_context)
    norm_chunk_id = _normalize_chunk_id(chunk_id)

    parts = [
        _AAD_DOMAIN,
        _pack_len_prefixed_u16(algorithm.value.encode("utf-8"), name="algorithm"),
        _pack_len_prefixed_u16(valid_key_id.encode("utf-8"), name="key_id"),
        struct.pack(">Q", valid_version),
        _pack_len_prefixed_u32(valid_ctx.encode("utf-8")),
    ]
    if norm_chunk_id is None:
        parts.append(b"\x00")
    else:
        parts.append(b"\x01" + _pack_len_prefixed_u16(norm_chunk_id.encode("utf-8"), name="chunk_id"))
    return b"".join(parts)


def seal_chunk(
    plaintext: BufferLike,
    key: BufferLike,
    *,
    key_id: str = "default",
    key_version: int = 1,
    aad_context: str = "",
    chunk_id: str | None = None,
    nonce: BufferLike | None = None,
) -> SealedChunk:
    """Encrypt a chunk payload with ChaCha20-Poly1305 AEAD and return ciphertext plus metadata."""
    pt_bytes = _to_bytes(plaintext, name="plaintext")
    key_bytes = _validate_key_bytes(key, exact_len=KEY_SIZE, name="key")
    valid_key_id = _validate_key_id(key_id)
    valid_version = _validate_int(key_version, minimum=1, name="key_version")
    valid_ctx = _validate_aad_context(aad_context)
    norm_chunk_id = _normalize_chunk_id(chunk_id)
    nonce_bytes = _validate_nonce(nonce)

    aad = build_aad(
        algorithm=CipherAlgorithm.CHACHA20_POLY1305,
        key_id=valid_key_id,
        key_version=valid_version,
        aad_context=valid_ctx,
        chunk_id=norm_chunk_id,
    )
    ciphertext = ChaCha20Poly1305(key_bytes).encrypt(nonce_bytes, pt_bytes, aad)
    meta = EncryptionEnvelopeMeta(
        algorithm=CipherAlgorithm.CHACHA20_POLY1305,
        key_id=valid_key_id,
        key_version=valid_version,
        nonce_hex=nonce_bytes.hex(),
        aad_context=valid_ctx,
    )
    return SealedChunk(
        chunk_id=norm_chunk_id,
        ciphertext=ciphertext,
        raw_size=len(pt_bytes),
        stored_size=len(ciphertext),
        meta=meta,
    )


def open_chunk(
    ciphertext: BufferLike,
    meta: EncryptionEnvelopeMeta,
    key: BufferLike,
    *,
    expected_chunk_id: str | None = None,
    expected_aad_context: str | None = None,
) -> bytes:
    """Authenticate and decrypt a detached ChaCha20-Poly1305 chunk payload."""
    if not isinstance(meta, EncryptionEnvelopeMeta):
        raise EnvelopeFormatError(
            f"meta must be EncryptionEnvelopeMeta, got {type(meta).__name__}"
        )
    if meta.algorithm != CipherAlgorithm.CHACHA20_POLY1305:
        raise EnvelopeFormatError(f"rejected unsupported or downgraded cipher {meta.algorithm!r}")
    if meta.nonce_hex is None:
        raise EnvelopeFormatError("envelope metadata is missing nonce_hex")
    if expected_aad_context is not None and meta.aad_context != expected_aad_context:
        raise AuthenticationError("envelope aad_context does not match expected context")

    ct_bytes = _to_bytes(ciphertext, name="ciphertext")
    key_bytes = _validate_key_bytes(key, exact_len=KEY_SIZE, name="key")
    if len(ct_bytes) < TAG_SIZE:
        raise AuthenticationError(
            f"ciphertext truncated ({len(ct_bytes)} bytes < {TAG_SIZE}-byte Poly1305 tag)"
        )

    try:
        nonce_bytes = bytes.fromhex(meta.nonce_hex)
    except ValueError as exc:
        raise EnvelopeFormatError(f"invalid nonce_hex: {exc}") from exc
    if len(nonce_bytes) != NONCE_SIZE:
        raise EnvelopeFormatError(f"decoded nonce must be {NONCE_SIZE} bytes")

    aad = build_aad(
        algorithm=meta.algorithm,
        key_id=meta.key_id,
        key_version=meta.key_version,
        aad_context=meta.aad_context,
        chunk_id=expected_chunk_id,
    )
    try:
        return ChaCha20Poly1305(key_bytes).decrypt(nonce_bytes, ct_bytes, aad)
    except InvalidTag as exc:
        raise AuthenticationError(
            "ChaCha20-Poly1305 authentication failed: ciphertext or metadata was tampered with"
        ) from exc


def pack_envelope(sealed: SealedChunk) -> bytes:
    """Serialize a SealedChunk into a self-contained binary PFSE v1 envelope."""
    meta = sealed.meta
    if meta.algorithm != CipherAlgorithm.CHACHA20_POLY1305:
        raise EnvelopeFormatError(f"unsupported algorithm {meta.algorithm!r}")
    if meta.nonce_hex is None:
        raise EnvelopeFormatError("cannot pack envelope without nonce_hex")

    nonce_bytes = bytes.fromhex(meta.nonce_hex)
    if len(nonce_bytes) != NONCE_SIZE:
        raise EnvelopeFormatError(f"nonce must be {NONCE_SIZE} bytes")

    key_id_bytes = meta.key_id.encode("utf-8")
    aad_ctx_bytes = meta.aad_context.encode("utf-8")
    norm_cid = _normalize_chunk_id(sealed.chunk_id)
    chunk_id_bytes = norm_cid.encode("utf-8") if norm_cid is not None else b""
    flags = _FLAG_HAS_CHUNK_ID if norm_cid is not None else 0

    header = _HEADER_STRUCT.pack(
        ENVELOPE_MAGIC,
        ENVELOPE_FORMAT_VERSION,
        _ALGO_ID_CHACHA20_POLY1305,
        flags,
        len(key_id_bytes),
        meta.key_version,
        len(aad_ctx_bytes),
        len(chunk_id_bytes),
    )
    return b"".join(
        (
            header,
            key_id_bytes,
            aad_ctx_bytes,
            chunk_id_bytes,
            nonce_bytes,
            sealed.ciphertext,
        )
    )


def unpack_envelope(envelope_bytes: BufferLike) -> tuple[EncryptionEnvelopeMeta, str | None, bytes]:
    """Parse and structurally validate a binary PFSE v1 envelope without decrypting."""
    raw = _to_bytes(envelope_bytes, name="envelope_bytes")
    if len(raw) < _HEADER_STRUCT.size:
        raise EnvelopeFormatError(
            f"envelope shorter than {_HEADER_STRUCT.size}-byte header ({len(raw)} bytes)"
        )

    (
        magic,
        fmt_version,
        algo_id,
        flags,
        key_id_len,
        key_version,
        aad_ctx_len,
        chunk_id_len,
    ) = _HEADER_STRUCT.unpack_from(raw, 0)

    if magic != ENVELOPE_MAGIC:
        raise EnvelopeFormatError(f"invalid envelope magic {magic!r}")
    if fmt_version != ENVELOPE_FORMAT_VERSION:
        raise EnvelopeFormatError(f"unsupported envelope format version {fmt_version}")
    if algo_id != _ALGO_ID_CHACHA20_POLY1305:
        raise EnvelopeFormatError(f"unsupported envelope algorithm id {algo_id}")
    if flags & ~_FLAG_HAS_CHUNK_ID:
        raise EnvelopeFormatError(f"unsupported envelope flags 0x{flags:02x}")
    has_chunk_id = bool(flags & _FLAG_HAS_CHUNK_ID)
    if has_chunk_id != (chunk_id_len > 0):
        raise EnvelopeFormatError("envelope chunk_id flag mismatches chunk_id length")
    if key_id_len == 0 or key_version < 1:
        raise EnvelopeFormatError("envelope header contains invalid key_id or key_version")

    offset = _HEADER_STRUCT.size
    header_tail = offset + key_id_len + aad_ctx_len + chunk_id_len + NONCE_SIZE
    if len(raw) < header_tail:
        raise EnvelopeFormatError("envelope truncated inside metadata or nonce")

    key_id_raw = raw[offset : offset + key_id_len]
    offset += key_id_len
    aad_ctx_raw = raw[offset : offset + aad_ctx_len]
    offset += aad_ctx_len
    chunk_id_raw = raw[offset : offset + chunk_id_len]
    offset += chunk_id_len
    nonce_bytes = raw[offset : offset + NONCE_SIZE]
    offset += NONCE_SIZE
    ciphertext = raw[offset:]

    if len(ciphertext) < TAG_SIZE:
        raise AuthenticationError(
            f"envelope ciphertext truncated ({len(ciphertext)} bytes < {TAG_SIZE}-byte tag)"
        )

    try:
        key_id = key_id_raw.decode("utf-8")
        aad_context = aad_ctx_raw.decode("utf-8")
        chunk_id = _normalize_chunk_id(chunk_id_raw.decode("utf-8")) if has_chunk_id else None
    except UnicodeDecodeError as exc:
        raise EnvelopeFormatError(f"invalid UTF-8 in envelope header: {exc}") from exc

    try:
        meta = EncryptionEnvelopeMeta(
            algorithm=CipherAlgorithm.CHACHA20_POLY1305,
            key_id=key_id,
            key_version=key_version,
            nonce_hex=nonce_bytes.hex(),
            aad_context=aad_context,
        )
    except ValidationError as exc:
        raise EnvelopeFormatError(f"invalid envelope metadata: {exc}") from exc

    return meta, chunk_id, ciphertext


def seal_envelope(
    plaintext: BufferLike,
    key: BufferLike,
    *,
    key_id: str = "default",
    key_version: int = 1,
    aad_context: str = "",
    chunk_id: str | None = None,
    nonce: BufferLike | None = None,
) -> bytes:
    """Encrypt plaintext and pack it into a self-contained binary PFSE v1 envelope."""
    sealed = seal_chunk(
        plaintext,
        key,
        key_id=key_id,
        key_version=key_version,
        aad_context=aad_context,
        chunk_id=chunk_id,
        nonce=nonce,
    )
    return pack_envelope(sealed)


def open_envelope(
    envelope_bytes: BufferLike,
    key: BufferLike,
    *,
    expected_chunk_id: str | None = None,
    expected_aad_context: str | None = None,
) -> OpenedEnvelope:
    """Parse, authenticate, and decrypt a self-contained binary PFSE v1 envelope."""
    meta, chunk_id, ciphertext = unpack_envelope(envelope_bytes)
    if expected_chunk_id is not None:
        norm_expected = _normalize_chunk_id(expected_chunk_id)
        if chunk_id != norm_expected:
            raise AuthenticationError("envelope chunk_id does not match expected_chunk_id")
    plaintext = open_chunk(
        ciphertext,
        meta,
        key,
        expected_chunk_id=chunk_id,
        expected_aad_context=expected_aad_context,
    )
    return OpenedEnvelope(plaintext=plaintext, chunk_id=chunk_id, meta=meta)


class KeyRing:
    """Thread-safe key manager for ChaCha20-Poly1305 envelopes, addressing, and key rotation."""

    def __init__(
        self,
        encryption_key: BufferLike,
        *,
        key_id: str = "default",
        key_version: int = 1,
        addressing_key: BufferLike | None = None,
        addressing_key_id: str = "addr-default",
        addressing_key_version: int = 1,
    ) -> None:
        enc_bytes = _validate_key_bytes(encryption_key, exact_len=KEY_SIZE, name="encryption_key")
        valid_key_id = _validate_key_id(key_id)
        valid_version = _validate_int(key_version, minimum=1, name="key_version")
        valid_addr_id = _validate_key_id(addressing_key_id, name="addressing_key_id")
        valid_addr_ver = _validate_int(
            addressing_key_version,
            minimum=1,
            name="addressing_key_version",
        )

        if addressing_key is None:
            addr_bytes = generate_addressing_key()
        else:
            addr_bytes = _validate_key_bytes(
                addressing_key,
                min_len=MIN_ADDRESSING_KEY_SIZE,
                max_len=MAX_ADDRESSING_KEY_SIZE,
                name="addressing_key",
            )

        self._lock = threading.RLock()
        now = utc_now()
        fp_label = f"{valid_key_id}:v{valid_version}".encode("utf-8")
        initial_entry = _KeyEntry(
            key_id=valid_key_id,
            key_version=valid_version,
            key_bytes=enc_bytes,
            algorithm=CipherAlgorithm.CHACHA20_POLY1305,
            status=KeyStatus.ACTIVE,
            key_fingerprint=_compute_key_fingerprint(enc_bytes, label=fp_label),
            created_at=now,
        )
        self._entries: dict[tuple[str, int], _KeyEntry] = {
            (valid_key_id, valid_version): initial_entry
        }
        self._active_key: tuple[str, int] = (valid_key_id, valid_version)
        self._rotation_epoch = 1
        self._last_rotated_at: datetime | None = None

        self._addressing_key = addr_bytes
        self._addressing_key_id = valid_addr_id
        self._addressing_key_version = valid_addr_ver
        self._addressing_key_fingerprint = _compute_key_fingerprint(
            addr_bytes,
            label=f"{valid_addr_id}:v{valid_addr_ver}".encode("utf-8"),
        )

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"KeyRing(active_key_id={self._active_key[0]!r}, "
                f"active_key_version={self._active_key[1]}, "
                f"rotation_epoch={self._rotation_epoch}, "
                f"versions={len(self._entries)})"
            )

    @classmethod
    def generate(
        cls,
        *,
        key_id: str = "default",
        key_version: int = 1,
        addressing_key: BufferLike | None = None,
        addressing_key_id: str = "addr-default",
    ) -> KeyRing:
        """Create a KeyRing initialized with freshly generated random keys."""
        return cls(
            generate_encryption_key(),
            key_id=key_id,
            key_version=key_version,
            addressing_key=addressing_key if addressing_key is not None else generate_addressing_key(),
            addressing_key_id=addressing_key_id,
        )

    @classmethod
    def from_master_key(
        cls,
        master_key: BufferLike,
        *,
        key_id: str = "default",
        key_version: int = 1,
        salt: BufferLike | None = None,
        addressing_key_id: str = "addr-default",
    ) -> KeyRing:
        """Derive independent encryption and addressing keys from a master secret via HKDF."""
        valid_key_id = _validate_key_id(key_id)
        valid_version = _validate_int(key_version, minimum=1, name="key_version")
        valid_addr_id = _validate_key_id(addressing_key_id, name="addressing_key_id")

        enc_key = derive_subkey(
            master_key,
            salt=salt,
            info=f"parityfs:enc:{valid_key_id}:v{valid_version}".encode("utf-8"),
            length=KEY_SIZE,
        )
        addr_key = derive_subkey(
            master_key,
            salt=salt,
            info=f"parityfs:addr:{valid_addr_id}:v1".encode("utf-8"),
            length=KEY_SIZE,
        )
        return cls(
            enc_key,
            key_id=valid_key_id,
            key_version=valid_version,
            addressing_key=addr_key,
            addressing_key_id=valid_addr_id,
        )

    @property
    def active_key_id(self) -> str:
        """Identifier of the key currently used for new encryptions."""
        with self._lock:
            return self._active_key[0]

    @property
    def active_key_version(self) -> int:
        """Version of the active encryption key."""
        with self._lock:
            return self._active_key[1]

    @property
    def rotation_epoch(self) -> int:
        """Monotonic counter incremented on each key rotation."""
        with self._lock:
            return self._rotation_epoch

    @property
    def addressing_key_id(self) -> str:
        """Identifier of the keyed BLAKE2b chunk addressing key."""
        with self._lock:
            return self._addressing_key_id

    @property
    def addressing_key_version(self) -> int:
        """Current version of the keyed BLAKE2b chunk addressing key."""
        with self._lock:
            return self._addressing_key_version

    def get_key_record(self, key_id: str, key_version: int) -> KeyVersionRecord:
        """Return public metadata for a specific (key_id, key_version)."""
        valid_id = _validate_key_id(key_id)
        valid_ver = _validate_int(key_version, minimum=1, name="key_version")
        with self._lock:
            entry = self._entries.get((valid_id, valid_ver))
            if entry is None:
                raise KeyNotFoundError(f"key ({valid_id!r}, v{valid_ver}) not found in KeyRing")
            return entry.to_record()

    def get_metadata(self) -> KeyRotationMetadata:
        """Return an immutable snapshot of key-rotation metadata without secret material."""
        with self._lock:
            return KeyRotationMetadata(
                active_key_id=self._active_key[0],
                active_key_version=self._active_key[1],
                rotation_epoch=self._rotation_epoch,
                addressing_key_id=self._addressing_key_id,
                addressing_key_version=self._addressing_key_version,
                addressing_key_fingerprint=self._addressing_key_fingerprint,
                last_rotated_at=self._last_rotated_at,
                versions=tuple(entry.to_record() for entry in self._entries.values()),
            )

    def add_key(
        self,
        key_id: str,
        key_version: int,
        key: BufferLike,
        *,
        status: KeyStatus = KeyStatus.ACTIVE,
        activate: bool = True,
    ) -> KeyVersionRecord:
        """Register an existing key version (for example when loading key history)."""
        valid_id = _validate_key_id(key_id)
        valid_ver = _validate_int(key_version, minimum=1, name="key_version")
        key_bytes = _validate_key_bytes(key, exact_len=KEY_SIZE, name="key")
        if activate and status != KeyStatus.ACTIVE:
            raise InvalidKeyError("cannot activate a key whose status is not ACTIVE")

        with self._lock:
            slot = (valid_id, valid_ver)
            existing = self._entries.get(slot)
            if existing is not None:
                if not hmac.compare_digest(existing.key_bytes, key_bytes):
                    raise InvalidKeyError(
                        f"key ({valid_id!r}, v{valid_ver}) already exists with different bytes"
                    )
                if existing.status == KeyStatus.REVOKED and activate:
                    raise InvalidKeyError(
                        f"cannot activate revoked key ({valid_id!r}, v{valid_ver})"
                    )
                return existing.to_record()

            now = utc_now()
            entry = _KeyEntry(
                key_id=valid_id,
                key_version=valid_ver,
                key_bytes=key_bytes,
                algorithm=CipherAlgorithm.CHACHA20_POLY1305,
                status=status,
                key_fingerprint=_compute_key_fingerprint(
                    key_bytes,
                    label=f"{valid_id}:v{valid_ver}".encode("utf-8"),
                ),
                created_at=now,
                retired_at=now if status == KeyStatus.RETIRED else None,
                revoked_at=now if status == KeyStatus.REVOKED else None,
            )
            self._entries[slot] = entry
            if activate:
                prev_entry = self._entries[self._active_key]
                if prev_entry.status == KeyStatus.ACTIVE:
                    prev_entry.status = KeyStatus.RETIRED
                    prev_entry.retired_at = now
                self._active_key = slot
                self._rotation_epoch += 1
                self._last_rotated_at = now
            return entry.to_record()

    def _next_version_for_id(self, target_key_id: str) -> int:
        versions = [ver for (kid, ver) in self._entries if kid == target_key_id]
        return (max(versions) + 1) if versions else 1

    def rotate_key(
        self,
        *,
        new_key: BufferLike | None = None,
        new_key_id: str | None = None,
        retire_previous: bool = True,
    ) -> KeyVersionRecord:
        """Rotate to a new key version (or new key_id) and advance rotation metadata."""
        key_bytes = (
            generate_encryption_key()
            if new_key is None
            else _validate_key_bytes(new_key, exact_len=KEY_SIZE, name="new_key")
        )
        with self._lock:
            prev_id, prev_ver = self._active_key
            prev_entry = self._entries[(prev_id, prev_ver)]
            target_id = _validate_key_id(new_key_id) if new_key_id is not None else prev_id
            next_ver = self._next_version_for_id(target_id)
            now = utc_now()

            if retire_previous and prev_entry.status == KeyStatus.ACTIVE:
                prev_entry.status = KeyStatus.RETIRED
                prev_entry.retired_at = now

            new_entry = _KeyEntry(
                key_id=target_id,
                key_version=next_ver,
                key_bytes=key_bytes,
                algorithm=CipherAlgorithm.CHACHA20_POLY1305,
                status=KeyStatus.ACTIVE,
                key_fingerprint=_compute_key_fingerprint(
                    key_bytes,
                    label=f"{target_id}:v{next_ver}".encode("utf-8"),
                ),
                created_at=now,
                rotated_at=now,
                rotated_from_version=prev_ver if target_id == prev_id else None,
            )
            self._entries[(target_id, next_ver)] = new_entry
            self._active_key = (target_id, next_ver)
            self._rotation_epoch += 1
            self._last_rotated_at = now
            return new_entry.to_record()

    def rotate_from_master_key(
        self,
        master_key: BufferLike,
        *,
        new_key_id: str | None = None,
        salt: BufferLike | None = None,
        retire_previous: bool = True,
    ) -> KeyVersionRecord:
        """Deterministically derive and activate the next rotated key version from a master key."""
        with self._lock:
            target_id = (
                _validate_key_id(new_key_id)
                if new_key_id is not None
                else self._active_key[0]
            )
            next_ver = self._next_version_for_id(target_id)
            derived = derive_subkey(
                master_key,
                salt=salt,
                info=f"parityfs:enc:{target_id}:v{next_ver}".encode("utf-8"),
                length=KEY_SIZE,
            )
            return self.rotate_key(
                new_key=derived,
                new_key_id=target_id,
                retire_previous=retire_previous,
            )

    def rotate_addressing_key(self, new_addressing_key: BufferLike | None = None) -> int:
        """Rotate the keyed BLAKE2b addressing key and return its new version."""
        addr_bytes = (
            generate_addressing_key()
            if new_addressing_key is None
            else _validate_key_bytes(
                new_addressing_key,
                min_len=MIN_ADDRESSING_KEY_SIZE,
                max_len=MAX_ADDRESSING_KEY_SIZE,
                name="new_addressing_key",
            )
        )
        with self._lock:
            self._addressing_key = addr_bytes
            self._addressing_key_version += 1
            self._addressing_key_fingerprint = _compute_key_fingerprint(
                addr_bytes,
                label=f"{self._addressing_key_id}:v{self._addressing_key_version}".encode("utf-8"),
            )
            return self._addressing_key_version

    def revoke_key(self, key_id: str, key_version: int) -> KeyVersionRecord:
        """Revoke a non-active key version so it can no longer decrypt chunks."""
        valid_id = _validate_key_id(key_id)
        valid_ver = _validate_int(key_version, minimum=1, name="key_version")
        with self._lock:
            slot = (valid_id, valid_ver)
            entry = self._entries.get(slot)
            if entry is None:
                raise KeyNotFoundError(f"key ({valid_id!r}, v{valid_ver}) not found in KeyRing")
            if slot == self._active_key:
                raise CryptoError("cannot revoke the currently active encryption key; rotate first")
            if entry.status != KeyStatus.REVOKED:
                entry.status = KeyStatus.REVOKED
                entry.revoked_at = utc_now()
            return entry.to_record()

    def needs_rotation(self, meta: EncryptionEnvelopeMeta) -> bool:
        """Return True if an envelope was encrypted with a non-active key version."""
        with self._lock:
            return (meta.key_id, meta.key_version) != self._active_key

    def _resolve_active(self) -> _KeyEntry:
        entry = self._entries[self._active_key]
        if entry.status != KeyStatus.ACTIVE:
            raise InvalidKeyError(f"active key ({entry.key_id!r}, v{entry.key_version}) is not active")
        return entry

    def _resolve_for_open(self, key_id: str, key_version: int) -> _KeyEntry:
        entry = self._entries.get((key_id, key_version))
        if entry is None:
            raise KeyNotFoundError(f"key ({key_id!r}, v{key_version}) not found in KeyRing")
        if entry.status == KeyStatus.REVOKED:
            raise InvalidKeyError(f"key ({key_id!r}, v{key_version}) is revoked")
        return entry

    def compute_address(
        self,
        data: BufferLike,
        *,
        digest_size: int = DEFAULT_DIGEST_SIZE,
    ) -> str:
        """Compute keyed BLAKE2b chunk address using the ring's addressing key."""
        with self._lock:
            addr_key = self._addressing_key
        return compute_chunk_address(data, addr_key, digest_size=digest_size)

    def verify_address(
        self,
        data: BufferLike,
        expected_address: str,
        *,
        digest_size: int | None = None,
    ) -> None:
        """Verify plaintext against an expected keyed BLAKE2b chunk address."""
        with self._lock:
            addr_key = self._addressing_key
        verify_chunk_address(data, expected_address, addr_key, digest_size=digest_size)

    def seal_chunk(
        self,
        plaintext: BufferLike,
        *,
        aad_context: str = "",
        bind_address: bool = True,
        nonce: BufferLike | None = None,
    ) -> SealedChunk:
        """Address and ChaCha20-Poly1305 seal a chunk with the active key version."""
        pt_bytes = _to_bytes(plaintext, name="plaintext")
        with self._lock:
            entry = self._resolve_active()
            addr_key = self._addressing_key if bind_address else None

        chunk_id = compute_chunk_address(pt_bytes, addr_key) if addr_key is not None else None
        return seal_chunk(
            pt_bytes,
            entry.key_bytes,
            key_id=entry.key_id,
            key_version=entry.key_version,
            aad_context=aad_context,
            chunk_id=chunk_id,
            nonce=nonce,
        )

    def open_chunk(
        self,
        ciphertext: BufferLike,
        meta: EncryptionEnvelopeMeta,
        *,
        chunk_id: str | None = None,
        expected_aad_context: str | None = None,
        verify_address: bool = True,
    ) -> bytes:
        """Authenticate, decrypt, and optionally verify keyed address for a sealed chunk."""
        if not isinstance(meta, EncryptionEnvelopeMeta):
            raise EnvelopeFormatError(
                f"meta must be EncryptionEnvelopeMeta, got {type(meta).__name__}"
            )
        if meta.algorithm != CipherAlgorithm.CHACHA20_POLY1305:
            raise EnvelopeFormatError(f"rejected unsupported or downgraded cipher {meta.algorithm!r}")

        with self._lock:
            entry = self._resolve_for_open(meta.key_id, meta.key_version)
            addr_key = self._addressing_key

        norm_chunk_id = _normalize_chunk_id(chunk_id)
        plaintext = open_chunk(
            ciphertext,
            meta,
            entry.key_bytes,
            expected_chunk_id=norm_chunk_id,
            expected_aad_context=expected_aad_context,
        )
        if verify_address and norm_chunk_id is not None:
            verify_chunk_address(plaintext, norm_chunk_id, addr_key)
        return plaintext

    def seal_envelope(
        self,
        plaintext: BufferLike,
        *,
        aad_context: str = "",
        bind_address: bool = True,
        nonce: BufferLike | None = None,
    ) -> bytes:
        """Seal plaintext and pack it into a binary PFSE v1 envelope."""
        return pack_envelope(
            self.seal_chunk(
                plaintext,
                aad_context=aad_context,
                bind_address=bind_address,
                nonce=nonce,
            )
        )

    def open_envelope(
        self,
        envelope_bytes: BufferLike,
        *,
        expected_chunk_id: str | None = None,
        expected_aad_context: str | None = None,
        verify_address: bool = True,
    ) -> OpenedEnvelope:
        """Unpack, authenticate, and decrypt a binary PFSE v1 envelope."""
        meta, chunk_id, ciphertext = unpack_envelope(envelope_bytes)
        if expected_chunk_id is not None:
            norm_expected = _normalize_chunk_id(expected_chunk_id)
            if chunk_id != norm_expected:
                raise AuthenticationError("envelope chunk_id does not match expected_chunk_id")
        plaintext = self.open_chunk(
            ciphertext,
            meta,
            chunk_id=chunk_id,
            expected_aad_context=expected_aad_context,
            verify_address=verify_address,
        )
        return OpenedEnvelope(plaintext=plaintext, chunk_id=chunk_id, meta=meta)

    def rekey_chunk(
        self,
        ciphertext: BufferLike,
        meta: EncryptionEnvelopeMeta,
        *,
        chunk_id: str | None = None,
        expected_aad_context: str | None = None,
        new_aad_context: str | None = None,
        verify_address: bool = True,
    ) -> SealedChunk:
        """Re-encrypt a sealed chunk under the currently active key version with a fresh nonce."""
        norm_chunk_id = _normalize_chunk_id(chunk_id)
        plaintext = self.open_chunk(
            ciphertext,
            meta,
            chunk_id=norm_chunk_id,
            expected_aad_context=expected_aad_context,
            verify_address=verify_address,
        )
        target_ctx = meta.aad_context if new_aad_context is None else new_aad_context
        with self._lock:
            active_entry = self._resolve_active()
        return seal_chunk(
            plaintext,
            active_entry.key_bytes,
            key_id=active_entry.key_id,
            key_version=active_entry.key_version,
            aad_context=target_ctx,
            chunk_id=norm_chunk_id,
        )

    def rekey_envelope(
        self,
        envelope_bytes: BufferLike,
        *,
        expected_chunk_id: str | None = None,
        expected_aad_context: str | None = None,
        new_aad_context: str | None = None,
        verify_address: bool = True,
    ) -> bytes:
        """Re-encrypt a binary PFSE v1 envelope under the active key version."""
        meta, chunk_id, ciphertext = unpack_envelope(envelope_bytes)
        if expected_chunk_id is not None and chunk_id != _normalize_chunk_id(expected_chunk_id):
            raise AuthenticationError("envelope chunk_id does not match expected_chunk_id")
        rekeyed = self.rekey_chunk(
            ciphertext,
            meta,
            chunk_id=chunk_id,
            expected_aad_context=expected_aad_context,
            new_aad_context=new_aad_context,
            verify_address=verify_address,
        )
        return pack_envelope(rekeyed)
