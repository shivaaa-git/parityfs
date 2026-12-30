"""Domain exceptions for ParityFS."""

from __future__ import annotations


class ParityFSError(Exception):
    """Base exception for all ParityFS domain and storage errors."""


class InvalidManifestError(ParityFSError):
    """Raised when an object manifest or chunk mapping violates invariants."""


class CatalogError(ParityFSError):
    """Base exception for SQLite WAL metadata catalog failures."""


class ObjectNotFoundError(CatalogError):
    """Raised when a requested object key or version does not exist."""


class ObjectAlreadyExistsError(CatalogError):
    """Raised when creating an object key that is already active without overwrite."""


class VersionConflictError(CatalogError):
    """Raised when an optimistic concurrency expected_version check fails."""


class NodeNotFoundError(CatalogError):
    """Raised when referencing a cluster shard node that is not registered."""


class MissingChunkMetadataError(CatalogError):
    """Raised when a manifest references a chunk absent from both input and catalog."""


class ChunkConflictError(CatalogError):
    """Raised when identical chunk IDs carry conflicting size or layout metadata."""


class ChunkingError(ParityFSError, ValueError):
    """Raised when content-defined or fixed chunking parameters are invalid."""


class ErasureError(ParityFSError, ValueError):
    """Raised when GF(2^8) or Reed-Solomon erasure coding parameters or inputs are invalid."""


class InsufficientShardsError(ErasureError):
    """Raised when fewer than k valid shards are available for reconstruction."""


class SingularMatrixError(ErasureError):
    """Raised when a GF(2^8) matrix is not invertible."""


class GF256ZeroDivisionError(ZeroDivisionError, ErasureError):
    """Raised on division by zero or inversion of zero in GF(2^8)."""


class CryptoError(ParityFSError):
    """Base exception for AEAD envelope, key management, and keyed addressing errors."""


class InvalidKeyError(CryptoError, ValueError):
    """Raised when key material, key identifiers, or key versions are invalid or revoked."""


class KeyNotFoundError(CryptoError):
    """Raised when a requested (key_id, key_version) is missing from a key ring."""


class EnvelopeFormatError(CryptoError, ValueError):
    """Raised when envelope headers, algorithm, nonce, or metadata are malformed."""


class AuthenticationError(CryptoError):
    """Raised when AEAD authentication or keyed chunk verification fails."""


class ClusterError(ParityFSError):
    """Base exception for distributed shard node and coordinator errors."""


class ShardNotFoundError(ClusterError):
    """Raised when a requested shard is missing on a storage node."""


class ShardCorruptError(ClusterError):
    """Raised when a shard fails checksum or size verification."""


class ShardConflictError(ClusterError):
    """Raised when a conditional shard deletion mismatches the stored shard hash."""


class CapacityExceededError(ClusterError):
    """Raised when writing a shard would exceed a node's configured capacity."""


class NodeUnavailableError(ClusterError):
    """Raised when a storage node fails transport or returns an unexpected error."""


class InsufficientNodesError(ClusterError):
    """Raised when too few online nodes are available for the erasure policy."""


class ScrubberError(ParityFSError):
    """Raised when the bit-rot scrubber encounters invalid configuration or state."""


class GCError(ParityFSError):
    """Raised when mark-and-sweep garbage collection encounters invalid configuration or state."""


class ChaosError(ParityFSError):
    """Raised when chaos fault-injection configuration or execution is invalid."""
