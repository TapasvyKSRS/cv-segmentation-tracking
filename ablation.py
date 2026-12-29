"""
Ablation: switch off one part of the multi-object tracker at a time and measure
the difference. Takes a few minutes.

    python ablation.py                     # many synthetic crowds
    python ablation.py --input data/real_video.mp4 --gt-file data/real_video_gt.txt
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.crowd_data import generate_crowd
from src.mot_files import read_mot
from src.mot_metrics import evaluate_tracks
from src.multi_pipeline import DETECTORS, track_video
from src.multi_track import MultiObjectTracker

VARIANTS = {
    "full tracker": {},
    "no motion model": {"motion": False},
    "greedy instead of Hungarian": {"matching": "greedy"},
    "no merge handling": {"handle_merges": False},
    "all three off": {
        "motion": False, "matching": "greedy", "handle_merges": False,
    },
}
# With detections from a file, other parts matter. The first dictionary changes
# the use of the detections, the second one the tracker.
DETECTION_VARIANTS = {
    "full tracker": ({}, {}),
    "no motion model": ({}, {"motion": False}),
    "greedy instead of Hungarian": ({}, {"matching": "greedy"}),
    "no appearance": ({"appearance_weight": 0.0}, {}),
    "no duplicate removal": ({"max_overlap": 1.0}, {}),
    "all boxes can start tracks": ({"new_track_score": 0.0}, {}),
    "first version, no extras": (
        dict(min_score=0.0, new_track_score=0.0, max_overlap=1.0,
             max_cost=0.6, appearance_weight=0.0),
        {},
    ),
}
COLUMNS = ("hota", "mota", "idf1", "id_switches")


def run_variants(video, detections=None, detector="rcnn") -> dict:
    """The result of every variant on one video."""
    if detections is None:
        return {
            name: track_video(video, MultiObjectTracker(**options))[0]
            for name, options in VARIANTS.items()
        }
    results = {}
    for name, (changes, options) in DETECTION_VARIANTS.items():
        settings = replace(DETECTORS[detector], **changes)
        results[name], _ = track_video(
            video,
            settings.make_tracker(**options),
            detections=detections,
            settings=settings,
        )
    return results


def score_crowds(crowds: int, people: int) -> dict:
    scores = {name: [] for name in VARIANTS}
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / "crowd.avi"
        # Lower seeds were used during development, so they are left out here.
        for seed in range(200, 200 + crowds):
            truth = generate_crowd(video, Path(folder) / "gt.txt", seed, people)
            for name, result in run_variants(video).items():
                scores[name].append(evaluate_tracks(truth, result))
    return scores


def score_video(
    video: str, gt_file: str, det_file: str | None, detector: str
) -> dict:
    truth = read_mot(gt_file)
    detections = read_mot(det_file) if det_file else None
    return {
        name: [evaluate_tracks(truth, result, drop_unscored=False)]
        for name, result in run_variants(video, detections, detector).items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--crowds", type=int, default=20)
    parser.add_argument("--people", type=int, default=10)
    parser.add_argument("--input", help="a real video instead of the crowds")
    parser.add_argument("--gt-file", help="its ground truth, MOTChallenge format")
    parser.add_argument("--det-file", help="its detections (optional)")
    parser.add_argument("--detector", choices=list(DETECTORS), default="rcnn")
    args = parser.parse_args()
    if bool(args.input) != bool(args.gt_file) or (args.det_file and not args.input):
        parser.error("--input and --gt-file belong together; --det-file is extra")

    if args.input:
        scores = score_video(args.input, args.gt_file, args.det_file, args.detector)
        title = Path(args.input).name + (f", detections: {args.detector}" if args.det_file else "")
        name = "ablation_" + Path(args.input).stem + (f"_{args.detector}" if args.det_file else "")
    else:
        scores = score_crowds(args.crowds, args.people)
        title = f"Mean over {args.crowds} crowds of {args.people} people"
        name = "ablation"

    summary = {
        variant: {c: round(float(np.mean([r[c] for r in runs])), 3) for c in COLUMNS}
        for variant, runs in scores.items()
    }

    print(title + "\n")
    print(f"{'':30}{'HOTA':>8}{'MOTA':>8}{'IDF1':>8}{'switches':>10}")
    for variant, s in summary.items():
        print(f"{variant:30}{s['hota']:8.3f}{s['mota']:8.3f}{s['idf1']:8.3f}{s['id_switches']:10.1f}")

    path = Path(f"outputs/{name}.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
