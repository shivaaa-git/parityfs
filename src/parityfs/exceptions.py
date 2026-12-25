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
