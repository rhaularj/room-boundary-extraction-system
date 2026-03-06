"""Main orchestrator: HybridRoomExtractor class."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .models import PolygonData, SegmentationParams
from .utils import compute_edges, load_image, score_segmentation
from .cv import grid_search_cv, run_cv_segmentation
from .ml import build_ml_transform, load_model, mask_to_polygons, predict, refine_ml_with_cv
from .export import export_to_dxf, save_results

logger = logging.getLogger(__name__)


class HybridRoomExtractor:
    """
    Hybrid room-boundary extractor combining:

    1. K-means colour clustering + Canny edge-guided CV segmentation
    2. Optional UNet++ deep-learning segmentation
    3. Auto-tuning grid search with multi-metric scoring
    4. Hybrid (ML refined by CV edges) pipeline

    The best method is selected automatically based on a composite quality
    score (coverage, edge alignment, fragmentation penalty, area balance).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        use_ml: bool = True,
        num_classes: int = 10,
        device: str = "cuda",
        poppler_path: str | None = None,
    ) -> None:
        self.use_ml = use_ml
        self.num_classes = num_classes
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.poppler_path = poppler_path

        # ML model (lazy-loaded)
        self.model = None
        self._ml_transform = None

        if use_ml and model_path and Path(model_path).exists():
            self.model = load_model(Path(model_path), num_classes, self.device)
            self._ml_transform = build_ml_transform()
            logger.info("ML model loaded from %s", model_path)
        else:
            logger.info("Running in CV-only mode with auto-tuning")

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def process_image(
        self,
        image_path: str | Path,
        *,
        pdf_page: int = 0,
        pdf_dpi: int = 200,
        auto_tune: bool = True,
        output_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Run the full extraction pipeline and return the best result.

        When both ML and CV paths are available a hybrid result is also
        produced. The method with the highest quality score wins.
        """
        logger.info("=" * 60)
        logger.info("HYBRID EFFICIENT ROOM EXTRACTION")
        logger.info("=" * 60)

        img = load_image(
            image_path, pdf_page=pdf_page, pdf_dpi=pdf_dpi,
            poppler_path=self.poppler_path,
        )
        img_np = np.asarray(img)
        logger.info("Image size: %dx%d", img_np.shape[1], img_np.shape[0])

        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        results: dict[str, dict[str, Any]] = {}

        # --- Method 1: ML inference ---
        if self.use_ml and self.model is not None:
            results["ml"] = self._run_ml(img_np, gray)

        # --- Method 2: CV with auto-tuning ---
        if auto_tune:
            results["cv_auto"] = self._run_cv(img_np)

        # --- Method 3: Hybrid (ML refined by CV edges) ---
        if "ml" in results and "cv_auto" in results:
            results["hybrid"] = self._run_hybrid(
                results["ml"], results["cv_auto"], img_np, gray
            )

        if not results:
            raise RuntimeError("No extraction method produced results")

        # Select best
        best_key = max(results, key=lambda k: results[k]["score"])
        best = results[best_key]
        logger.info(
            "BEST: %s  score=%.4f  rooms=%d",
            best["method"], best["score"], best["n_polygons"],
        )

        if output_dir:
            save_results(img_np, results, best_key, output_dir)

        return {
            "best_method": best_key,
            "best_result": best,
            "all_results": results,
            "image": img_np,
        }

    # ------------------------------------------------------------------
    # Internal helpers (one per extraction method)
    # ------------------------------------------------------------------

    def _run_ml(self, img_np: np.ndarray, gray: np.ndarray) -> dict[str, Any]:
        logger.info("Running ML inference...")
        ml_mask, ml_confidence = predict(
            self.model, img_np, self.device, self._ml_transform
        )
        ml_polygons = mask_to_polygons(ml_mask, self.num_classes)

        edges_ml = cv2.Canny(gray, 40, 150)
        ml_fg_area = int(np.count_nonzero(ml_mask > 0))
        ml_score, ml_breakdown = score_segmentation(
            ml_polygons, ml_fg_area, edges_ml, img_np.shape, 500
        )
        logger.info("  ML score=%.4f  rooms=%d", ml_score, len(ml_polygons))
        return {
            "method": "ML (UNet)",
            "score": ml_score,
            "breakdown": ml_breakdown,
            "polygons": ml_polygons,
            "mask": ml_mask,
            "confidence": ml_confidence,
            "n_polygons": len(ml_polygons),
        }

    @staticmethod
    def _run_cv(img_np: np.ndarray) -> dict[str, Any]:
        logger.info("Running CV with auto-tuning...")
        cv_top = grid_search_cv(img_np, top_n=3)
        best_cv = cv_top[0]
        logger.info(
            "  CV score=%.4f  rooms=%d", best_cv["score"], best_cv["n_polygons"]
        )
        return {
            "method": "CV Auto-tuned",
            "score": best_cv["score"],
            "breakdown": best_cv["breakdown"],
            "polygons": best_cv["output"]["polygons"],
            "params": best_cv["params"],
            "n_polygons": best_cv["n_polygons"],
            "all_results": cv_top,
        }

    def _run_hybrid(
        self,
        ml_result: dict[str, Any],
        cv_result: dict[str, Any],
        img_np: np.ndarray,
        gray: np.ndarray,
    ) -> dict[str, Any]:
        logger.info("Creating hybrid result...")
        cv_params: SegmentationParams = cv_result["params"]
        hybrid_polygons = refine_ml_with_cv(
            ml_result["mask"], cv_params, img_np, self.num_classes
        )
        _, edges_hybrid = compute_edges(
            gray, cv_params.canny_low, cv_params.canny_high, cv_params.morph_kernel
        )
        hybrid_fg = int(np.count_nonzero(ml_result["mask"] > 0))
        hybrid_score, hybrid_bd = score_segmentation(
            hybrid_polygons, hybrid_fg, edges_hybrid, img_np.shape, 500
        )
        logger.info(
            "  Hybrid score=%.4f  rooms=%d", hybrid_score, len(hybrid_polygons)
        )
        return {
            "method": "Hybrid (ML + CV)",
            "score": hybrid_score,
            "breakdown": hybrid_bd,
            "polygons": hybrid_polygons,
            "n_polygons": len(hybrid_polygons),
        }

    # ------------------------------------------------------------------
    # Convenience re-exports for backward compatibility
    # ------------------------------------------------------------------

    @staticmethod
    def export_to_dxf(*args, **kwargs) -> None:
        """Convenience wrapper — delegates to ``export.export_to_dxf``."""
        return export_to_dxf(*args, **kwargs)
