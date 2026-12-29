"""Command line entry point. See README.md for examples."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.crowd_data import generate_crowd
from src.demo_data import SCENARIOS, WARMUP_FRAMES, generate_demo
from src.multi_pipeline import DETECTORS, run_multi_pipeline
from src.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Segment, track and evaluate moving objects in a video."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", choices=[*SCENARIOS, "crowd"], help="make and run a demo")
    source.add_argument("--input", help="path of your own video")
    parser.add_argument(
        "--tracker", choices=["single", "multi"], default=None,
        help="follow one object or everyone (default: multi, except for "
        "--demo easy and hard)",
    )
    parser.add_argument(
        "--output-dir", help="default: outputs/<demo or video name>"
    )
    parser.add_argument("--segmenter", choices=["mog2", "deeplab"], default="mog2")
    parser.add_argument(
        "--gt-mask-dir", help="single: masks for --input (000000.png, ...)"
    )
    parser.add_argument("--gt-file", help="multi: MOTChallenge file for --input")
    parser.add_argument(
        "--det-file", help="multi: use detections from this file, not segmentation"
    )
    parser.add_argument(
        "--detector", choices=list(DETECTORS), default="rcnn",
        help="which detector made --det-file (sets the score limits)",
    )
    parser.add_argument("--eval-start-frame", type=int, default=0)
    args = parser.parse_args()

    single_only = args.gt_mask_dir or args.eval_start_frame
    if args.demo and (single_only or args.gt_file or args.det_file or args.tracker):
        parser.error("a demo brings its own tracker and ground truth")
    if args.tracker is None:
        args.tracker = "single" if args.demo in SCENARIOS else "multi"
    if args.tracker == "multi" and single_only:
        parser.error("--gt-mask-dir and --eval-start-frame need --tracker single")
    if args.tracker == "single" and (args.gt_file or args.det_file):
        parser.error("--gt-file and --det-file need --tracker multi")
    return args


def main() -> None:
    args = parse_args()

    gt_file, gt_mask_dir, eval_start_frame = args.gt_file, None, 0

    if args.demo == "crowd":
        name = "demo_crowd"
        video, gt_file = Path(f"data/{name}.avi"), Path(f"data/{name}_gt.txt")
        generate_crowd(video, gt_file)
    elif args.demo:
        name = f"demo_{args.demo}"
        video, gt_mask_dir = Path(f"data/{name}.avi"), Path(f"data/{name}_masks")
        generate_demo(video, gt_mask_dir, args.demo)
        eval_start_frame = WARMUP_FRAMES
    else:
        video, gt_mask_dir = Path(args.input), args.gt_mask_dir
        name = video.stem if args.tracker == "multi" else f"{video.stem}_single"
        eval_start_frame = args.eval_start_frame
        if args.det_file:
            name = Path(args.det_file).stem

    output_dir = Path(args.output_dir or f"outputs/{name}")
    if args.tracker == "multi":
        summary = run_multi_pipeline(
            video, output_dir, args.segmenter, gt_file, args.det_file, args.detector,
            official_rules=args.input is not None,
        )
    else:
        summary = run_pipeline(
            video, output_dir, args.segmenter, gt_mask_dir, eval_start_frame
        )

    for key, value in summary.items():
        if value is not None:
            print(f"{key:28} {value}")
    print(f"\nSaved to {output_dir}/")


if __name__ == "__main__":
    main()
