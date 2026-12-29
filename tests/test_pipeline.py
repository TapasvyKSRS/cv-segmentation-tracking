"""Runs the whole pipeline on the synthetic videos."""

import json

import cv2
import pytest

from src.demo_data import WARMUP_FRAMES, generate_demo
from src.pipeline import run_pipeline


@pytest.fixture(scope="module")
def easy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("easy")
    generate_demo(folder / "demo.avi", folder / "masks", "easy")
    return folder


def test_easy_demo_scores(easy, tmp_path):
    summary = run_pipeline(
        easy / "demo.avi", tmp_path,
        gt_mask_dir=easy / "masks", eval_start_frame=WARMUP_FRAMES,
    )
    assert summary["evaluated_frames"] == 100
    assert summary["tracks_started"] == 1
    assert summary["mean_iou"] > 0.9
    assert summary["centroid_success_rate"] == 1.0
    assert json.loads((tmp_path / "metrics.json").read_text()) == summary
    assert (tmp_path / "tracking_error.png").exists()


def test_without_ground_truth_no_empty_plots_are_written(easy, tmp_path):
    summary = run_pipeline(easy / "demo.avi", tmp_path)
    assert summary["mean_iou"] is None
    assert (tmp_path / "results.csv").exists()
    assert not list(tmp_path.glob("*.png"))


def test_hard_demo_hides_the_target(tmp_path):
    generate_demo(tmp_path / "hard.avi", tmp_path / "masks", "hard")
    visible = [
        (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) == 255).any()
        for p in sorted((tmp_path / "masks").glob("*.png"))
    ][WARMUP_FRAMES:]
    assert 0 < visible.count(False) < 30
