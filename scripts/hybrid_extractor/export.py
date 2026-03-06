"""DXF, PNG, and JSON export utilities."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import ezdxf
import numpy as np

from .models import PolygonData, ScoreBreakdown
from .utils import extract_polygon_points

logger = logging.getLogger(__name__)


def export_to_dxf(
    polygons: Sequence[PolygonData | dict | list],
    output_path: str | Path,
    scale: float = 1.0,
) -> None:
    """Export polygon boundaries to a DXF file."""
    doc = ezdxf.new(dxfversion="R2010")
    msp = doc.modelspace()

    for poly in polygons:
        pts = extract_polygon_points(poly)
        class_id = (
            poly.class_id if isinstance(poly, PolygonData)
            else poly.get("class_id", 0) if isinstance(poly, dict)
            else 0
        )
        layer = f"ROOM_CLASS_{class_id}" if class_id > 0 else "ROOMS"

        if layer not in doc.layers:
            doc.layers.new(name=layer, dxfattribs={"color": class_id + 1})

        cad_pts = [(x * scale, -y * scale) for x, y in pts]
        try:
            msp.add_lwpolyline(cad_pts, close=True, dxfattribs={"layer": layer})
        except Exception:
            logger.warning("Skipped invalid polyline on layer %s", layer)

    doc.saveas(str(output_path))
    logger.info("DXF exported: %s", output_path)


def save_results(
    img_np: np.ndarray,
    results: dict[str, dict[str, Any]],
    best_method: str,
    output_dir: str | Path,
) -> None:
    """Persist DXF, visualisation PNG, and metadata JSON for the best result."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    best = results[best_method]

    # DXF
    export_to_dxf(best["polygons"], output_dir / f"best_{ts}.dxf")

    # Visualisation
    viz = img_np.copy()
    for poly in best["polygons"]:
        pts = extract_polygon_points(poly)
        contour = np.array(
            [[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32
        )
        cv2.polylines(viz, [contour], True, (0, 255, 0), 2)

    viz_path = output_dir / f"visualization_{ts}.png"
    cv2.imwrite(str(viz_path), cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))

    # Metadata
    breakdown = best["breakdown"]
    meta = {
        "timestamp": ts,
        "best_method": best_method,
        "score": float(best["score"]),
        "breakdown": asdict(breakdown) if isinstance(breakdown, ScoreBreakdown) else breakdown,
        "n_polygons": best["n_polygons"],
        "all_methods": {
            k: {"score": float(v["score"]), "n_polygons": v["n_polygons"]}
            for k, v in results.items()
        },
    }
    meta_path = output_dir / f"metadata_{ts}.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info("Results saved to %s", output_dir)
