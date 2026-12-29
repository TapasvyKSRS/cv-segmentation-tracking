"""A learned person detector: Faster R-CNN from torchvision, trained on COCO."""

from __future__ import annotations

import os

# A few operations may be missing on the Apple GPU. They then run on the CPU.
# This has to be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import torch
from torchvision.models import detection as models

from src.mot_files import MotBox

PERSON = 1  # The class number of "person" in COCO.


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"  # Apple GPU
    return "cpu"


def load_model(name: str, image_size: int = 800) -> torch.nn.Module:
    """
    The weights are downloaded once and then kept by torch.

    image_size: the model scales every image so that its shorter side has this
    many pixels. Smaller is faster, but small people are missed more often.
    """
    if name == "accurate":
        weights = models.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        return models.fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=image_size)
    if name == "fast":
        weights = models.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        return models.fasterrcnn_mobilenet_v3_large_fpn(
            weights=weights, min_size=image_size
        )
    raise ValueError(f"Unknown model: {name}")


class PersonDetector:
    def __init__(
        self,
        model: torch.nn.Module,
        device: str | None = None,
        min_score: float = 5.0,
    ) -> None:
        self.device = device or best_device()
        self.model = model.to(self.device).eval()
        self.min_score = min_score

    def __call__(self, frame_bgr: np.ndarray) -> list[MotBox]:
        """People in one image. The score (0-100) is stored as `flag`."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        with torch.inference_mode():
            output = self.model([image.to(self.device)])[0]

        people = []
        for box, label, score in zip(
            output["boxes"].cpu().tolist(),
            output["labels"].cpu().tolist(),
            output["scores"].cpu().tolist(),
        ):
            if label == PERSON and 100 * score >= self.min_score:
                x1, y1, x2, y2 = box
                people.append(
                    MotBox(-1, x1, y1, x2 - x1, y2 - y1, round(100 * score, 2))
                )
        return people
