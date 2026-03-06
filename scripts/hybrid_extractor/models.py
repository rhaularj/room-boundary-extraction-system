"""Dataclasses, constants, and default configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Scoring weights
# ---------------------------------------------------------------------------
W_COVERAGE: float = 0.45
W_EDGE_ALIGN: float = 0.30
W_FRAG_PEN: float = 0.15
W_AREA_BALANCE: float = 0.10

# Numerical stability
EPS: float = 1e-9

# ImageNet normalisation
IMAGENET_MEAN: tuple[float, ...] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, ...] = (0.229, 0.224, 0.225)

# Default ML inference resolution
DEFAULT_ML_SIZE: int = 512

# Minimum vertices for a valid polygon
MIN_POLYGON_VERTICES: int = 3

# Reusable morphological kernels (allocated once)
SMALL_KERNEL = np.ones((3, 3), np.uint8)
ML_CLEAN_KERNEL = np.ones((5, 5), np.uint8)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SegmentationParams:
    """Immutable set of CV segmentation hyper-parameters."""

    k_colors: int = 12
    canny_low: int = 40
    canny_high: int = 160
    morph_kernel: int = 3
    contour_epsilon: float = 0.004
    room_min_area: int = 500


@dataclass
class ScoreBreakdown:
    """Detailed breakdown of the segmentation quality score."""

    coverage: float = 0.0
    edge_alignment: float = 0.0
    fragmentation_penalty: float = 0.0
    area_balance: float = 0.0

    @property
    def total(self) -> float:
        return (
            W_COVERAGE * self.coverage
            + W_EDGE_ALIGN * self.edge_alignment
            + W_FRAG_PEN * self.fragmentation_penalty
            + W_AREA_BALANCE * self.area_balance
        )


@dataclass
class PolygonData:
    """A single extracted room polygon."""

    points: list[tuple[float, float]]
    class_id: int = 0
    area: float = 0.0


# ---------------------------------------------------------------------------
# Default parameter grid for auto-tuning
# ---------------------------------------------------------------------------

DEFAULT_PARAM_GRID: dict[str, list[Any]] = {
    "k_colors": [8, 16],
    "canny_low": [30, 50],
    "canny_high": [150, 180],
    "morph_kernel": [3, 5],
    "contour_epsilon": [0.003, 0.005],
    "room_min_area": [500],
}
