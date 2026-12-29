"""A synthetic crowd in which every person's box and ID is known."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.demo_data import FPS, HEIGHT, WARMUP_FRAMES, WIDTH
from src.mot_files import Boxes, MotBox, write_mot
from src.video import create_video

PERSON_W, PERSON_H = 22, 56
POST = (330, 0, 340, HEIGHT - 1)  # x1, y1, x2, y2
MIN_VISIBLE = 0.25  # Boxes that are more hidden than this are not scored.


def _make_people(rng: np.random.Generator, count: int, frames: int) -> list[dict]:
    people = []
    for i in range(count):
        to_right = i % 2 == 0
        speed = rng.uniform(2.0, 4.0)
        people.append(
            dict(
                id=i + 1,
                start=int(rng.uniform(WARMUP_FRAMES, frames * 0.55)),
                x=-PERSON_W if to_right else WIDTH + PERSON_W,
                y=rng.uniform(90, HEIGHT - 50),
                vx=speed if to_right else -speed,
                sway=rng.uniform(0, 12),
                phase=rng.uniform(0, 6.28),
                shirt=tuple(int(c) for c in rng.integers(120, 255, 3)),
                trousers=tuple(int(c) for c in rng.integers(90, 200, 3)),
            )
        )
    return people


def _draw_person(image: np.ndarray, cx: int, cy: int, top, legs) -> None:
    """A head, a body and legs that fill the box around (cx, cy)."""
    x1, y1 = cx - PERSON_W // 2, cy - PERSON_H // 2
    x2, y2 = x1 + PERSON_W - 1, y1 + PERSON_H - 1
    cv2.rectangle(image, (x1 + 2, y1 + 32), (x2 - 2, y2), legs, -1)
    cv2.rectangle(image, (x1, y1 + 12), (x2, y1 + 34), top, -1)
    cv2.circle(image, (cx, y1 + 7), 7, top, -1)


def generate_crowd(
    video_path: str | Path,
    truth_path: str | Path,
    seed: int = 7,
    people: int = 10,
    frames: int = 300,
) -> Boxes:
    """
    People enter from both sides, pass each other and walk behind a post.
    Another seed gives another crowd. Returns the ground truth as well.
    """
    rng = np.random.default_rng(seed)
    crowd = _make_people(rng, people, frames)
    crowd.sort(key=lambda p: p["y"])  # Far to near: near people cover far ones.

    background = np.full((HEIGHT, WIDTH, 3), (45, 45, 40), dtype=np.uint8)
    cv2.rectangle(background, (40, 40), (200, 130), (60, 60, 75), -1)
    cv2.rectangle(background, (430, 210), (590, 320), (50, 65, 55), -1)

    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = create_video(video_path, FPS, (WIDTH, HEIGHT))
    truth: Boxes = {}

    for i in range(frames):
        frame = background.copy()
        owner = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)  # Who is on top?
        boxes = []

        for p in crowd:
            step = i - p["start"]
            if step < 0:
                continue
            cx = int(round(p["x"] + p["vx"] * step))
            cy = int(round(p["y"] + p["sway"] * np.sin(0.03 * step + p["phase"])))
            _draw_person(frame, cx, cy, p["shirt"], p["trousers"])
            alone = np.zeros_like(owner)
            _draw_person(alone, cx, cy, 255, 255)
            owner[alone > 0] = p["id"]

            # The part of the box that is inside the image.
            x1 = max(cx - PERSON_W // 2, 0)
            x2 = min(cx + PERSON_W // 2, WIDTH)
            if x2 - x1 >= 5:
                boxes.append((p["id"], x1, cy - PERSON_H // 2, x2 - x1))

        cv2.rectangle(frame, POST[:2], POST[2:], (70, 60, 50), -1)
        cv2.rectangle(owner, POST[:2], POST[2:], 0, -1)

        full = np.zeros((PERSON_H + 2, PERSON_W + 2), dtype=np.uint8)
        _draw_person(full, PERSON_W // 2 + 1, PERSON_H // 2 + 1, 255, 255)
        full_area = np.count_nonzero(full)
        truth[i + 1] = [
            MotBox(
                pid, x, y, w, PERSON_H,
                int(np.count_nonzero(owner == pid) >= MIN_VISIBLE * full_area),
            )
            for pid, x, y, w in boxes
        ]

        noise = rng.normal(0, 4, frame.shape)
        writer.write(np.clip(frame + noise, 0, 255).astype(np.uint8))

    writer.release()
    write_mot(truth_path, truth)
    return truth
