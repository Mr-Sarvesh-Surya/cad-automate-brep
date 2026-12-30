"""Module 2 — B-Rep Feature Extractor package."""

from cad_automate.features.extractor import (
    ExtractionResult,
    canonicalize_axis,
    extract_assembly_features,
    extract_part_features,
)

__all__ = [
    "ExtractionResult",
    "canonicalize_axis",
    "extract_assembly_features",
    "extract_part_features",
]
