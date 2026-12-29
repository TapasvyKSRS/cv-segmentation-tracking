"""Segmentation backends. Each one turns a BGR frame into a 0/255 mask."""

from __future__ import annotations

import cv2
import numpy as np


class MOG2Segmenter:
    """
    Foreground segmentation with OpenCV's MOG2 background subtractor.

    MOG2 (Mixture of Gaussians) learns the normal appearance of each pixel as a
    mixture of Gaussian distributions. Pixels that differ clearly from that
    model are marked as foreground. It needs a mostly static camera.
    """

    def __init__(
        self,
        history: int = 200,
        var_threshold: float = 25.0,
        detect_shadows: bool = False,
        kernel_size: int = 5,
        max_foreground_ratio: float = 0.5,
    ) -> None:
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        self.max_foreground_ratio = max_foreground_ratio

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        mask = self.bg.apply(frame_bgr)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # On the first frame there is no background model yet, so MOG2 marks
        # everything as foreground. A sudden light change does the same. Such a
        # mask says nothing about objects, so return an empty one instead.
        if cv2.countNonZero(mask) > self.max_foreground_ratio * mask.size:
            return np.zeros_like(mask)

        # Opening removes small noise, closing fills small holes.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        return mask


def labels_to_mask(
    labels: np.ndarray,
    frame_shape: tuple[int, ...],
    class_ids: set[int] | None = None,
) -> np.ndarray:
    """
    Turn a map of class numbers into a 0/255 mask with the size of the frame.

    The network works on a resized image, so its output has to be scaled back.
    Nearest-neighbour keeps the mask strictly 0 or 255.
    """
    if class_ids is None:
        mask = labels != 0  # Class 0 is the background.
    else:
        mask = np.isin(labels, list(class_ids))

    height, width = frame_shape[:2]
    return cv2.resize(
        mask.astype(np.uint8) * 255,
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )


class TorchvisionDeepLabSegmenter:
    """
    Optional PyTorch backend: pretrained DeepLabV3-ResNet50, not fine-tuned.

    PyTorch is imported here, not at the top of the file, so that the rest of
    the project runs without it.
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
        weights = DeepLabV3_ResNet50_Weights.DEFAULT
        self.model = deeplabv3_resnet50(weights=weights).to(self.device).eval()
        self.preprocess = weights.transforms()
        self.class_ids = class_ids  # None keeps every class except background.

    def __call__(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1)
        batch = self.preprocess(tensor).unsqueeze(0).to(self.device)

        with self.torch.no_grad():
            logits = self.model(batch)["out"][0]

        labels = logits.argmax(dim=0).cpu().numpy().astype(np.uint8)
        return labels_to_mask(labels, frame_bgr.shape, self.class_ids)


def build_segmenter(name: str):
    if name == "mog2":
        return MOG2Segmenter()
    if name == "deeplab":
        return TorchvisionDeepLabSegmenter()
    raise ValueError(f"Unknown segmenter: {name}")
