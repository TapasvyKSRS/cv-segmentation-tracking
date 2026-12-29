"""
How well does the tracker work on a live camera, with a detector that is slower
than the camera? Uses saved detections and simulates the waiting time.

    python live_test.py --input data/real_video.mp4 \\
        --gt-file data/real_video_gt.txt \\
        --det-file data/real_video_fast.txt --detector rcnn-fast --fps 6.9
"""

from __future__ import annotations

import argparse

from src.live import simulate_live
from src.mot_files import read_mot
from src.mot_metrics import evaluate_tracks
from src.multi_pipeline import DETECTORS


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--gt-file", required=True)
    parser.add_argument("--det-file", required=True)
    parser.add_argument("--detector", choices=list(DETECTORS), default="rcnn-fast")
    parser.add_argument("--fps", type=float, required=True, help="detector speed")
    parser.add_argument("--camera-fps", type=float, help="default: from the video")
    args = parser.parse_args()

    truth, detections = read_mot(args.gt_file), read_mot(args.det_file)
    print(f"{'':34}{'HOTA':>7}{'MOTA':>8}{'IDF1':>7}{'images used':>13}")
    for name, fps, compensate in (
        ("offline, waits for the detector", 1e9, True),
        ("live, without time correction", args.fps, False),
        ("live, with time correction", args.fps, True),
    ):
        result, used = simulate_live(
            args.input, detections, DETECTORS[args.detector], fps,
            args.camera_fps, compensate,
        )
        s = evaluate_tracks(truth, result, drop_unscored=False)
        print(f"{name:34}{s['hota']:7.3f}{s['mota']:8.3f}{s['idf1']:7.3f}{used:13}")


if __name__ == "__main__":
    main()
