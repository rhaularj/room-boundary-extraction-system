"""
hybrid_extractor — Hybrid room-boundary extraction from floor plans.

Usage::

    from hybrid_extractor import HybridRoomExtractor

    extractor = HybridRoomExtractor(use_ml=False)
    result = extractor.process_image("plan.pdf", auto_tune=True, output_dir="out/")
"""

from .models import PolygonData, ScoreBreakdown, SegmentationParams
from .extractor import HybridRoomExtractor
from .export import export_to_dxf

__all__ = [
    "HybridRoomExtractor",
    "PolygonData",
    "ScoreBreakdown",
    "SegmentationParams",
    "export_to_dxf",
]
