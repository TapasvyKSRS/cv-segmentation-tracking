"""
Read and write boxes in the MOTChallenge text format, one box per line:

    frame, id, x, y, width, height, flag, class, visibility

Frames start at 1. (x, y) is the top-left corner. In ground truth, flag 0 means
"do not score this box". Using this format means that public benchmarks and
their tools can be used directly.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import NamedTuple


class MotBox(NamedTuple):
    id: int
    x: float
    y: float
    w: float
    h: float
    flag: float = 1


Boxes = dict[int, list[MotBox]]  # frame number -> boxes


def write_mot(path: str | Path, boxes: Boxes) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for frame in sorted(boxes):
            for b in boxes[frame]:
                f.write(
                    f"{frame},{b.id},{b.x:.2f},{b.y:.2f},{b.w:.2f},{b.h:.2f},"
                    f"{b.flag:g},-1,-1,-1\n"
                )


def read_mot(path: str | Path) -> Boxes:
    boxes: Boxes = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                v = [float(part) for part in line.split(",")]
                boxes[int(v[0])].append(MotBox(int(v[1]), *v[2:7]))
    return dict(boxes)
