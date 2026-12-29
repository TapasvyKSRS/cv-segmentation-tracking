"""Synthetic videos with exact ground truth."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.video import create_video

WIDTH, HEIGHT, FPS = 640, 360, 20
WARMUP_FRAMES = 20  # Static frames in which MOG2 learns the background.

# Pixel values in the ground-truth masks.
GT_TARGET = 255
GT_OTHER = 100

SCENARIOS = ("easy", "hard")


def _draw_ball(
    frame: np.ndarray,
    center: tuple[int, int],
    radius: int,
    angle: float,
    color: tuple[int, int, int],
) -> None:
    """A ball with a cross and three dots, so optical flow has corners."""
    cv2.circle(frame, center, radius, color, -1)

    def at(distance: float, direction: float) -> tuple[int, int]:
        a = angle + direction
        return (
            int(round(center[0] + distance * radius * np.cos(a))),
            int(round(center[1] + distance * radius * np.sin(a))),
        )

    for direction in (-2.5, -0.64, np.pi / 2):
        cv2.circle(frame, at(0.42, direction), 3, (80, 80, 80), -1)
    for direction in (0.0, np.pi / 2):
        cv2.line(
            frame, at(0.42, direction), at(0.42, direction + np.pi),
            (120, 120, 120), 2,
        )


def generate_demo(
    video_path: str | Path,
    mask_dir: str | Path,
    scenario: str = "easy",
    frames: int | None = None,
) -> None:
    """
    easy: one ball on an empty background. Checks that the pipeline works.
    hard: the ball rotates and changes size, passes behind a post and a wall,
          and crosses a second ball while the light slowly changes.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")
    hard = scenario == "hard"
    frames = frames or (220 if hard else 120)

    rng = np.random.default_rng(7)  # Fixed seed: the same video every time.
    video_path, mask_dir = Path(video_path), Path(mask_dir)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    background = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    background[:] = (35, 35, 45)
    cv2.rectangle(background, (40, 40), (200, 130), (55, 55, 70), -1)
    cv2.rectangle(background, (400, 210), (590, 320), (50, 65, 55), -1)

    # Things that stand in front of the balls: (x1, y1, x2, y2).
    occluders = [(180, 0, 192, 359), (430, 0, 500, 359)] if hard else []

    writer = create_video(video_path, FPS, (WIDTH, HEIGHT))

    for i in range(frames):
        frame = background.copy()
        gt = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

        if i >= WARMUP_FRAMES:
            step = i - WARMUP_FRAMES
            t = step / max(frames - WARMUP_FRAMES - 1, 1)
            y_wave = 80 * np.sin(t * 2 * np.pi)

            if hard:
                other = (int(570 - t * 500), int(HEIGHT * 0.5 - 0.6 * y_wave))
                _draw_ball(frame, other, 22, -0.05 * step, (200, 215, 235))
                cv2.circle(gt, other, 22, GT_OTHER, -1)

            target = (int(70 + t * (WIDTH - 140)), int(HEIGHT * 0.5 + y_wave))
            radius = int(26 + 5 * np.sin(t * 4 * np.pi)) if hard else 24
            angle = 0.04 * step if hard else 0.0
            _draw_ball(frame, target, radius, angle, (235, 235, 235))
            cv2.circle(gt, target, radius, GT_TARGET, -1)

        for x1, y1, x2, y2 in occluders:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 60, 50), -1)
            cv2.rectangle(gt, (x1, y1), (x2, y2), 0, -1)

        light = 12 * np.sin(i / frames * 2 * np.pi) if hard else 0.0
        noise = rng.normal(light, 6 if hard else 4, frame.shape)
        writer.write(np.clip(frame + noise, 0, 255).astype(np.uint8))
        cv2.imwrite(str(mask_dir / f"{i:06d}.png"), gt)

    writer.release()
