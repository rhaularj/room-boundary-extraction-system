"""ML inference pipeline: UNet++ prediction and hybrid CV refinement."""

from __future__ import annotations

import logging
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2

from .models import (
    DEFAULT_ML_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    ML_CLEAN_KERNEL,
    SMALL_KERNEL,
    PolygonData,
    SegmentationParams,
)
from .utils import compute_edges, contours_to_polygons

logger = logging.getLogger(__name__)


def load_model(
    model_path: Path,
    num_classes: int,
    device: torch.device,
) -> smp.UnetPlusPlus:
    """Load a trained UNet++ checkpoint and return the model in eval mode."""
    model = smp.UnetPlusPlus(
        encoder_name="resnet50",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
        activation=None,
    )
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def build_ml_transform(img_size: int = DEFAULT_ML_SIZE) -> A.Compose:
    """Build the albumentations pre-processing pipeline for ML inference."""
    return A.Compose([
        A.Resize(img_size, img_size, interpolation=cv2.INTER_NEAREST),
        A.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ToTensorV2(),
    ])


@torch.no_grad()
def predict(
    model: smp.UnetPlusPlus,
    image: np.ndarray,
    device: torch.device,
    transform: A.Compose,
) -> tuple[np.ndarray, np.ndarray]:
    """Run UNet++ inference, returning (class_mask, confidence_map)."""
    tensor = transform(image=image)["image"].unsqueeze(0).to(device)
    probs = F.softmax(model(tensor), dim=1)
    confidence, pred = torch.max(probs, dim=1)

    h, w = image.shape[:2]
    pred_np = cv2.resize(
        pred.cpu().numpy()[0].astype(np.uint8), (w, h),
        interpolation=cv2.INTER_NEAREST,
    )
    conf_np = cv2.resize(
        confidence.cpu().numpy()[0], (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    return pred_np, conf_np


def mask_to_polygons(
    mask: np.ndarray,
    num_classes: int,
    min_area: int = 500,
    epsilon: float = 0.004,
) -> list[PolygonData]:
    """Convert an ML segmentation mask to `PolygonData` objects."""
    polygons: list[PolygonData] = []
    for class_id in range(1, num_classes):
        class_mask = ((mask == class_id).astype(np.uint8)) * 255
        class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_OPEN, ML_CLEAN_KERNEL)
        class_mask = cv2.morphologyEx(class_mask, cv2.MORPH_CLOSE, ML_CLEAN_KERNEL)
        contours, _ = cv2.findContours(
            class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        polygons.extend(
            contours_to_polygons(contours, epsilon, min_area, class_id=class_id)
        )
    return polygons


def refine_ml_with_cv(
    ml_mask: np.ndarray,
    params: SegmentationParams,
    img_np: np.ndarray,
    num_classes: int,
) -> list[PolygonData]:
    """Refine ML class masks using CV edge-guided separation."""
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    _, edges_closed = compute_edges(
        gray, params.canny_low, params.canny_high, params.morph_kernel
    )
    inv_edges = cv2.bitwise_not(edges_closed)

    refined: list[PolygonData] = []
    for class_id in range(1, num_classes):
        class_mask = ((ml_mask == class_id).astype(np.uint8)) * 255
        separated = cv2.bitwise_and(class_mask, inv_edges)
        separated = cv2.morphologyEx(separated, cv2.MORPH_CLOSE, SMALL_KERNEL)
        contours, _ = cv2.findContours(
            separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        refined.extend(
            contours_to_polygons(
                contours, params.contour_epsilon, params.room_min_area, class_id
            )
        )
    return refined
