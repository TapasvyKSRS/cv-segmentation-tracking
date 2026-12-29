"""
Find people with a learned detector and save them for the tracker.

    python detect.py --input data/real_video.mp4 --output data/real_video_rcnn.txt
    python main.py --input data/real_video.mp4 --det-file data/real_video_rcnn.txt

The detector is slow and the tracker is fast. With the detections in a file, the
detector runs only once, however often the tracker is changed.
"""

from __future__ import annotations

import argparse
import time

import cv2

from src.detector import PersonDetector, load_model
from src.mot_files import write_mot
from src.video import open_video


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input", required=True, help="a video, or images like folder/%%06d.jpg"
    )
    parser.add_argument("--output", required=True, help="text file to write")
    parser.add_argument("--model", choices=["accurate", "fast"], default="accurate")
    parser.add_argument(
        "--image-size", type=int, default=800,
        help="shorter side of the scaled image (default: 800, smaller is faster)",
    )
    parser.add_argument("--device", help="cpu, mps or cuda (default: the fastest)")
    parser.add_argument("--max-frames", type=int, help="stop early, for a quick test")
    args = parser.parse_args()

    cap = open_video(args.input)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_frames:
        total = min(total, args.max_frames)

    detector = PersonDetector(
        load_model(args.model, args.image_size), args.device
    )
    print(
        f"{total} frames, model: {args.model}, image size: {args.image_size}, "
        f"device: {detector.device}"
    )

    detections = {}
    start = time.time()
    while not args.max_frames or len(detections) < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        detections[len(detections) + 1] = detector(frame)

        done = len(detections)
        if done % 25 == 0:
            speed = done / (time.time() - start)
            left = (total - done) / speed / 60
            print(f"{done}/{total}  {speed:.1f} frames/s  {left:.1f} min left", flush=True)
    cap.release()

    if not detections:
        raise RuntimeError(f"No frames could be read from {args.input}")
    write_mot(args.output, detections)
    found = sum(len(boxes) for boxes in detections.values())
    speed = len(detections) / (time.time() - start)
    print(f"{found} people in {len(detections)} frames, {speed:.1f} frames/s")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
