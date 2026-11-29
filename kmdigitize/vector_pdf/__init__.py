"""Exact Vector PDF fast-path extractor and PMC vector figure miner for KMDigitize."""

from kmdigitize.vector_pdf.extractor import (
    TextSpan,
    VectorArmResult,
    VectorKMExtraction,
    VectorSegment,
    extract_km_from_pdf,
    extract_km_from_primitives,
    is_vector_km_pdf,
)

__all__ = [
    "TextSpan",
    "VectorArmResult",
    "VectorKMExtraction",
    "VectorSegment",
    "extract_km_from_pdf",
    "extract_km_from_primitives",
    "is_vector_km_pdf",
]
