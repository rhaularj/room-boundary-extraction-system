"""Computer-vision segmentation pipeline: K-means clustering + grid search."""

from __future__ import annotations

import logging
from itertools import product
from typing import Any

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .models import DEFAULT_PARAM_GRID, SMALL_KERNEL, PolygonData, SegmentationParams
from .utils import compute_edges, contours_to_polygons, score_segmentation

logger = logging.getLogger(__name__)


def run_cv_segmentation(
    img_np: np.ndarray, params: SegmentationParams
) -> dict[str, Any]:
    """
    K-means colour clustering + Canny edge-guided polygon extraction.

    Returns a dict with keys: polygons, labels, centers,
    edges, edges_closed, polygons_mask, color_mask_total.
    """
    h, w = img_np.shape[:2]

    # K-means colour clustering
    pixels = img_np.reshape(-1, 3).astype(np.float32)
    km = KMeans(n_clusters=params.k_colors, random_state=0, n_init=10).fit(pixels)
    labels = km.labels_.reshape(h, w)
    centers = km.cluster_centers_.astype(np.uint8)

    # Edge detection
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    edges, edges_closed = compute_edges(
        gray, params.canny_low, params.canny_high, params.morph_kernel
    )

    # Background = lightest cluster
    bg_idx = int(centers.mean(axis=1).argmax())
    color_mask_total = int(np.count_nonzero(labels != bg_idx))

    # Extract polygons per cluster
    all_polygons: list[PolygonData] = []
    polygons_mask = np.zeros((h, w), dtype=np.uint8)

    for i in range(params.k_colors):
        mask = ((labels == i).astype(np.uint8)) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, SMALL_KERNEL)

        # Edge-guided separation
        cleaned = cv2.bitwise_and(mask, cv2.bitwise_not(edges_closed))
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, SMALL_KERNEL)

        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cluster_polys = contours_to_polygons(
            contours, params.contour_epsilon, params.room_min_area
        )
        for poly in cluster_polys:
            cnt_arr = np.array(
                [[int(round(x)), int(round(y))] for x, y in poly.points],
                dtype=np.int32,
            )
            cv2.drawContours(polygons_mask, [cnt_arr], -1, 255, -1)
        all_polygons.extend(cluster_polys)

    return {
        "polygons": all_polygons,
        "labels": labels,
        "centers": centers,
        "edges": edges,
        "edges_closed": edges_closed,
        "polygons_mask": polygons_mask,
        "color_mask_total": color_mask_total,
    }


def grid_search_cv(
    img_np: np.ndarray,
    param_grid: dict[str, list[Any]] | None = None,
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """
    Exhaustive grid search over CV hyper-parameters.

    Returns the *top_n* configurations sorted by quality score (descending).
    """
    if param_grid is None:
        param_grid = DEFAULT_PARAM_GRID

    keys = list(param_grid.keys())
    combos = [
        SegmentationParams(**dict(zip(keys, vals)))
        for vals in product(*(param_grid[k] for k in keys))
    ]

    logger.info("Grid search: %d parameter combinations", len(combos))

    results: list[dict[str, Any]] = []
    best_score = 0.0

    for idx, params in enumerate(combos):
        out = run_cv_segmentation(img_np, params)
        score, breakdown = score_segmentation(
            out["polygons"],
            out["color_mask_total"],
            out["edges_closed"],
            img_np.shape,
            params.room_min_area,
        )
        results.append({
            "score": score,
            "params": params,
            "output": out,
            "breakdown": breakdown,
            "n_polygons": len(out["polygons"]),
        })
        best_score = max(best_score, score)

        if (idx + 1) % 10 == 0 or idx == 0:
            logger.info("  [%d/%d] best so far: %.4f", idx + 1, len(combos), best_score)

    results.sort(key=lambda r: r["score"], reverse=True)
    top = results[0]
    logger.info("Grid search complete — best %.4f with %s", top["score"], top["params"])
    return results[:top_n]
