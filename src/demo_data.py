from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def generate_demo(
    video_path: str,
    mask_dir: str,
    frames: int = 120,
    width: int = 640,
    height: int = 360,
    fps: int = 20,
    warmup_frames: int = 20,
) -> None:
    """
    Generate a deterministic synthetic video plus pixel-level ground-truth masks.

    The scene contains:
    - a static background,
    - a moving bright circular target,
    - mild image noise.

    This gives us genuine ground-truth masks for IoU/Dice evaluation.
    """

    rng = np.random.default_rng(7)

    video_path = Path(video_path)
    mask_dir = Path(mask_dir)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    for i in range(frames):
        # Structured static background.
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (35, 35, 45)
        cv2.rectangle(frame, (40, 40), (200, 130), (55, 55, 70), -1)
        cv2.rectangle(frame, (400, 210), (590, 320), (50, 65, 55), -1)

        gt_mask = np.zeros((height, width), dtype=np.uint8)

        # Give the classical background model a short static warm-up period.
        if i >= warmup_frames:
            moving_i = i - warmup_frames
            moving_frames = max(frames - warmup_frames - 1, 1)
            t = moving_i / moving_frames
            cx = int(70 + t * (width - 140))
            cy = int(height * 0.5 + 80 * np.sin(t * 2 * np.pi))
            radius = 24

            cv2.circle(gt_mask, (cx, cy), radius, 255, -1)
            cv2.circle(frame, (cx, cy), radius, (235, 235, 235), -1)

            # Add internal visual features for optical-flow tracking.
            cv2.circle(frame, (cx - 8, cy - 6), 3, (80, 80, 80), -1)
            cv2.circle(frame, (cx + 8, cy - 6), 3, (80, 80, 80), -1)
            cv2.circle(frame, (cx, cy + 8), 3, (80, 80, 80), -1)

            cv2.line(
                frame,
                (cx - 10, cy),
                (cx + 10, cy),
                (120, 120, 120),
                2,
           )

            cv2.line(
                frame,
                (cx, cy - 10),
                (cx, cy + 10),
                (120, 120, 120),
                2,
            )       

        # Mild sensor-like noise.
        noise = rng.normal(0, 4, frame.shape).astype(np.int16)
        noisy = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        writer.write(noisy)
        cv2.imwrite(str(mask_dir / f"{i:06d}.png"), gt_mask)

    writer.release()
