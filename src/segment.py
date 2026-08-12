from __future__ import annotations

import cv2
import numpy as np


class MOG2Segmenter:
    """
    Classical foreground segmentation using OpenCV's MOG2 background subtractor.

    Best suited to videos with a mostly static camera and moving foreground objects.
    """

    def __init__(
        self,
        history: int = 200,
        var_threshold: float = 25.0,
        detect_shadows: bool = False,
        kernel_size: int = 5,
    ) -> None:
    #MOG2 is an adaptive background-subtraction algorithm that models the normal appearance 
    # of each pixel using a mixture of Gaussian distributions and identifies significant deviations as foreground.
        self.bg = cv2.createBackgroundSubtractorMOG2(  #MixtureofGaussians
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        mask = self.bg.apply(frame_bgr)

        # Convert to a clean binary mask.
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # Remove small noise and fill small holes.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)

        return mask


class TorchvisionDeepLabSegmenter:
    """
    Optional PyTorch segmentation backend using pretrained DeepLabV3-ResNet50.

    This backend is useful for semantic classes learned by the pretrained model.
    It is intentionally optional so the OpenCV-only MVP still runs without PyTorch.
    """

    def __init__(self, class_ids: set[int] | None = None, device: str | None = None):
        try:
            import torch
            from torchvision.models.segmentation import (
                DeepLabV3_ResNet50_Weights,
                deeplabv3_resnet50,
            )
        except ImportError as exc:
            raise ImportError(
                "PyTorch/Torchvision not installed. Install requirements-torch.txt"
            ) from exc

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights = DeepLabV3_ResNet50_Weights.DEFAULT
        self.model = deeplabv3_resnet50(weights=self.weights).to(self.device).eval()
        self.preprocess = self.weights.transforms()

        # By default keep all non-background semantic classes.
        self.class_ids = class_ids

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        torch = self.torch

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)
        batch = self.preprocess(tensor).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(batch)["out"][0]

        labels = logits.argmax(dim=0).cpu().numpy().astype(np.uint8)

        if self.class_ids is None:
            mask = (labels != 0).astype(np.uint8) * 255
        else:
            mask = np.isin(labels, list(self.class_ids)).astype(np.uint8) * 255

        return mask
