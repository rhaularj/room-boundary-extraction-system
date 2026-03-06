"""CLI entry-point: ``python -m hybrid_extractor``."""

import logging

from .extractor import HybridRoomExtractor

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    extractor = HybridRoomExtractor(
        model_path="checkpoints/best_model.pth",
        use_ml=False,
        num_classes=10,
        device="cuda",
        poppler_path=r"C:\poppler\poppler-24.08.0\Library\bin",
    )

    result = extractor.process_image(
        "test.pdf",
        pdf_page=0,
        pdf_dpi=200,
        auto_tune=True,
        output_dir="outputs/",
    )

    best = result["best_result"]
    logger.info("Best method: %s", result["best_method"])
    logger.info("Score: %.4f", best["score"])
    logger.info("Rooms detected: %d", best["n_polygons"])

    extractor.export_to_dxf(best["polygons"], "output.dxf")


if __name__ == "__main__":
    main()
