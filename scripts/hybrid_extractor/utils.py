"""Geometry, image-processing helpers, and segmentation scoring."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image

from .models import (
    EPS,
    MIN_POLYGON_VERTICES,
    SMALL_KERNEL,
    W_AREA_BALANCE,
    W_COVERAGE,
    W_EDGE_ALIGN,
    W_FRAG_PEN,
    PolygonData,
    ScoreBreakdown,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def polygon_area(pts: Sequence[tuple[float, float]]) -> float:
    """Compute polygon area via the vectorised Shoelace formula."""
    if len(pts) < MIN_POLYGON_VERTICES:
        return 0.0
    coords = np.asarray(pts, dtype=np.float64)
    x, y = coords[:, 0], coords[:, 1]
    return float(0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_perimeter(pts: Sequence[tuple[float, float]]) -> float:
    """Compute polygon perimeter using vectorised segment lengths."""
    if len(pts) < 2:
        return 0.0
    coords = np.asarray(pts, dtype=np.float64)
    diffs = np.diff(coords, axis=0, append=coords[:1])
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def load_image(
    path: str | Path,
    *,
    pdf_page: int = 0,
    pdf_dpi: int = 200,
    poppler_path: str | None = None,
) -> Image.Image:
    """Load an image from a PDF or common raster format."""
    from pdf2image import convert_from_path  # deferred to avoid import cost

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")

    if p.suffix.lower() == ".pdf":
        pages = convert_from_path(
            str(p),
            dpi=pdf_dpi,
            first_page=pdf_page + 1,
            last_page=pdf_page + 1,
            poppler_path=poppler_path,
        )
        return pages[0].convert("RGB")

    return Image.open(p).convert("RGB")


def compute_edges(
    gray: np.ndarray,
    canny_low: int,
    canny_high: int,
    morph_kernel: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw Canny edges, morphologically-closed edges)."""
    edges = cv2.Canny(gray, canny_low, canny_high)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (morph_kernel, morph_kernel))
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return edges, edges_closed


def contours_to_polygons(
    contours: Sequence[np.ndarray],
    epsilon: float,
    min_area: int,
    class_id: int = 0,
) -> list[PolygonData]:
    """Convert OpenCV contours to a list of `PolygonData`."""
    polygons: list[PolygonData] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        eps = epsilon * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        pts = [(float(pt[0][0]), float(pt[0][1])) for pt in approx]
        if len(pts) >= MIN_POLYGON_VERTICES:
            polygons.append(PolygonData(points=pts, class_id=class_id, area=float(area)))
    return polygons


def extract_polygon_points(
    poly: PolygonData | dict[str, Any] | list,
) -> list[tuple[float, float]]:
    """Normalise various polygon representations to a plain point list."""
    if isinstance(poly, PolygonData):
        return poly.points
    if isinstance(poly, dict):
        return poly["points"]
    return poly


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_segmentation(
    polygons: Sequence[PolygonData | list[tuple[float, float]]],
    color_mask_area: int,
    edges_binary: np.ndarray,
    img_shape: tuple[int, ...],
    room_min_area: int,
) -> tuple[float, ScoreBreakdown]:
    """
    Multi-metric quality score for a set of extracted polygons.

    Components (weighted sum):
        - coverage:    polygon area / foreground area
        - edge_align:  boundary overlap with Canny edges
        - frag_pen:    1 - (tiny-polygon ratio)
        - area_balance: 1 - normalised coefficient of variation
    """
    pts_list = [
        p.points if isinstance(p, PolygonData) else p for p in polygons
    ]
    areas = np.array([polygon_area(p) for p in pts_list], dtype=np.float64)

    if len(areas) == 0 or areas.sum() == 0:
        return 0.0, ScoreBreakdown()

    # Coverage
    coverage = min(float(areas.sum()) / (color_mask_area + EPS), 1.0)

    # Edge alignment — draw all contour boundaries into one buffer
    boundary_mask = np.zeros(img_shape[:2], dtype=np.uint8)
    for pts in pts_list:
        if len(pts) < 2:
            continue
        contour = np.array(
            [[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32
        )
        cv2.polylines(boundary_mask, [contour], isClosed=True, color=255, thickness=1)

    edge_total = int(cv2.countNonZero(boundary_mask))
    edge_hits = int(np.count_nonzero(boundary_mask & edges_binary)) if edge_total else 0
    edge_alignment = edge_hits / (edge_total + EPS) if edge_total > 0 else 0.0

    # Fragmentation penalty
    small_count = int(np.sum(areas < max(room_min_area, 1)))
    frag_pen = float(np.clip(1.0 - small_count / (len(areas) + EPS), 0.0, 1.0))

    # Area balance (inverse normalised coefficient of variation)
    positive_areas = areas[areas > 0]
    if positive_areas.size == 0:
        area_balance = 0.0
    else:
        cv_val = float(np.std(positive_areas) / (np.mean(positive_areas) + EPS))
        area_balance = max(0.0, 1.0 - min(cv_val / 2.0, 1.0))

    breakdown = ScoreBreakdown(
        coverage=float(coverage),
        edge_alignment=float(edge_alignment),
        fragmentation_penalty=frag_pen,
        area_balance=area_balance,
    )
    return breakdown.total, breakdown
