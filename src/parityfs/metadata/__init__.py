"""Metadata catalog and manifest management for ParityFS."""

from __future__ import annotations

from parityfs.metadata.catalog import MetadataCatalog
from parityfs.metadata.manifest import (
    ChunkInput,
    build_manifest,
    deserialize_manifest,
    serialize_manifest,
    verify_manifest_integrity,
)

__all__ = [
    "ChunkInput",
    "MetadataCatalog",
    "build_manifest",
    "deserialize_manifest",
    "serialize_manifest",
    "verify_manifest_integrity",
]
