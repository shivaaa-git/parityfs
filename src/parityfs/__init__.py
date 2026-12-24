"""ParityFS: FastCDC-deduplicated & Reed-Solomon erasure-coded distributed object store."""

from __future__ import annotations

from parityfs.exceptions import (
    CatalogError,
    ChunkConflictError,
    InvalidManifestError,
    MissingChunkMetadataError,
    NodeNotFoundError,
    ObjectAlreadyExistsError,
    ObjectNotFoundError,
    ParityFSError,
    VersionConflictError,
)
from parityfs.metadata import (
    ChunkInput,
    MetadataCatalog,
    build_manifest,
    deserialize_manifest,
    serialize_manifest,
    verify_manifest_integrity,
)
from parityfs.models import (
    CatalogStats,
    ChunkDescriptor,
    ChunkingConfig,
    CipherAlgorithm,
    EncryptionEnvelopeMeta,
    ErasureConfig,
    ManifestChunkEntry,
    ManifestInspection,
    NodeRecord,
    NodeStatus,
    ObjectManifest,
    ObjectStatus,
    ObjectSummary,
    ShardPlacement,
    ShardStatus,
)

__version__ = "0.1.0"

__all__ = [
    "CatalogError",
    "CatalogStats",
    "ChunkConflictError",
    "ChunkDescriptor",
    "ChunkInput",
    "ChunkingConfig",
    "CipherAlgorithm",
    "EncryptionEnvelopeMeta",
    "ErasureConfig",
    "InvalidManifestError",
    "ManifestChunkEntry",
    "ManifestInspection",
    "MetadataCatalog",
    "MissingChunkMetadataError",
    "NodeNotFoundError",
    "NodeRecord",
    "NodeStatus",
    "ObjectAlreadyExistsError",
    "ObjectManifest",
    "ObjectNotFoundError",
    "ObjectStatus",
    "ObjectSummary",
    "ParityFSError",
    "ShardPlacement",
    "ShardStatus",
    "VersionConflictError",
    "__version__",
    "build_manifest",
    "deserialize_manifest",
    "serialize_manifest",
    "verify_manifest_integrity",
]
