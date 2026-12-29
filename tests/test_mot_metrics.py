import pytest

from src.crowd_data import generate_crowd
from src.mot_files import MotBox, read_mot, write_mot
from src.mot_metrics import evaluate_tracks
from src.multi_pipeline import run_multi_pipeline


def walk(track_id, y, frames=range(1, 11), flag=1):
    return {f: [MotBox(track_id, 5.0 * f, y, 20, 60, flag)] for f in frames}


def join(*parts):
    result = {}
    for part in parts:
        for frame, boxes in part.items():
            result.setdefault(frame, []).extend(boxes)
    return result


def test_perfect_result():
    truth = join(walk(1, 0), walk(2, 100))
    # The ID numbers may differ, as long as they stay the same.
    scores = evaluate_tracks(truth, join(walk(8, 0), walk(9, 100)))
    assert (scores["mota"], scores["idf1"], scores["id_switches"]) == (1, 1, 0)


def test_id_switch_in_the_middle():
    result = join(walk(1, 0, range(1, 6)), walk(2, 0, range(6, 11)))
    scores = evaluate_tracks(walk(1, 0), result)
    assert scores["id_switches"] == 1
    assert scores["mota"] == pytest.approx(0.9)  # 1 mistake for 10 objects
    assert scores["idf1"] == pytest.approx(0.5)  # right ID in half the frames


def test_misses_and_false_positives():
    truth = join(walk(1, 0), walk(2, 100))
    scores = evaluate_tracks(truth, join(walk(1, 0), walk(3, 500)))
    assert (scores["misses"], scores["false_positives"]) == (10, 10)
    assert scores["mota"] == 0


def test_boxes_with_flag_0_are_not_scored():
    truth = join(walk(1, 0), walk(2, 100, flag=0))
    for result in (walk(1, 0), join(walk(1, 0), walk(2, 100))):
        scores = evaluate_tracks(truth, result)
        assert scores["mota"] == 1
        assert scores["objects"] == 10


def test_official_mot15_rule_counts_unscored_boxes_as_wrong():
    truth = join(walk(1, 0), walk(2, 100, flag=0))
    result = join(walk(1, 0), walk(2, 100))
    scores = evaluate_tracks(truth, result, drop_unscored=False)
    assert scores["false_positives"] == 10


def test_hota():
    truth = walk(1, 0)
    perfect = evaluate_tracks(truth, walk(7, 0))
    assert (perfect["hota"], perfect["deta"], perfect["assa"]) == (1, 1, 1)

    # Every box is found, but the ID changes in the middle. For each box, the
    # two tracks share 5 of 10 frames, so AssA is 0.5.
    split = join(walk(1, 0, range(1, 6)), walk(2, 0, range(6, 11)))
    scores = evaluate_tracks(truth, split)
    assert scores["deta"] == 1
    assert scores["assa"] == pytest.approx(0.5)
    assert scores["hota"] == pytest.approx(0.5**0.5, abs=1e-4)

    assert evaluate_tracks(truth, {})["hota"] == 0


def test_file_round_trip(tmp_path):
    boxes = join(walk(1, 0), walk(2, 100, flag=0))
    write_mot(tmp_path / "boxes.txt", boxes)
    assert read_mot(tmp_path / "boxes.txt") == boxes


def test_crowd_demo(tmp_path):
    truth_file = tmp_path / "gt.txt"
    generate_crowd(tmp_path / "crowd.avi", truth_file)
    summary = run_multi_pipeline(
        tmp_path / "crowd.avi", tmp_path / "out", truth_path=truth_file
    )
    assert summary["mota"] > 0.7
    assert summary["idf1"] > 0.7
    assert (tmp_path / "out" / "tracked.avi").exists()
    assert (tmp_path / "out" / "tracks.txt").exists()

    # Perfect detections of everyone who is visible, with score 100. Boxes that
    # overlap a lot are still removed as duplicates, so 1.0 is not possible.
    perfect = {
        frame: [box._replace(flag=100) for box in boxes if box.flag]
        for frame, boxes in read_mot(truth_file).items()
    }
    write_mot(tmp_path / "det.txt", perfect)
    with_detections = run_multi_pipeline(
        tmp_path / "crowd.avi", tmp_path / "det",
        truth_path=truth_file, detection_path=tmp_path / "det.txt",
    )
    assert with_detections["mota"] > summary["mota"]
    assert with_detections["idf1"] > 0.9
