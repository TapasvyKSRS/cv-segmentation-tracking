# Object Segmentation and Tracking in Video

A computer-vision pipeline that finds moving people in a video, gives each one
an ID, and measures how well that worked. The Kalman filter, the track logic and
the scores are written from scratch, so every step can be inspected. Hungarian
matching uses SciPy's solver.

![Tracking several people](docs/demo.gif)

*One colour per ID. Circle: not visible, predicted position. Video: PETS 2009,
sequence S2.L1, as used in [MOTChallenge MOT15](https://motchallenge.net/data/MOT15).*

```text
video -> find people -> predict -> match -> IDs -> scores, annotated video
```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py --demo crowd                  # many people, known IDs
python main.py --input data/real_video.mp4   # your own video
python ablation.py                           # what does each part add?

# With a learned detector (first: pip install -r requirements-torch.txt)
python detect.py --input data/real_video.mp4 --output data/real_video_rcnn.txt
python main.py --input data/real_video.mp4 --det-file data/real_video_rcnn.txt

python main.py --demo easy                   # single-object tracker
python main.py --demo hard
python main.py --input data/real_video.mp4 --tracker single
```

Every run has its own folder, for example `outputs/demo_crowd/`:

| File | Content |
|---|---|
| `tracked.avi` | annotated video |
| `metrics.json` | summary |
| `tracks.txt` | multi: all boxes, in MOTChallenge format |
| `results.csv` and plots | single: one row per frame; plots need ground truth |

## How it works

**Segmentation** (`src/segment.py`). MOG2 learns what the background looks like
and marks pixels that differ. Morphological opening and closing then clean the
mask. There is also an optional pretrained DeepLabV3 backend, which is not
fine-tuned: `pip install -r requirements-torch.txt`, then `--segmenter deeplab`.

**Multi-object tracker** (`src/multi_track.py`). In every frame:

1. A Kalman filter predicts where each person should be now.
2. A large blob that contains several predictions is a group. Its members follow
   their predictions until the group splits again.
3. The Hungarian algorithm pairs the other people with the other blobs, with the
   lowest total distance.
4. A new blob gets an ID after 3 frames. A person who is not seen for more than
   20 frames is removed.

**With detections from a file**, three things are added:

- *Duplicate removal:* of two boxes that overlap a lot, the better one stays.
- *Confidence:* very unsure boxes are ignored. An unsure box can continue a track,
  but cannot start one.
- *Appearance* (`src/appearance.py`): colour histograms of the upper body and the
  legs. When several people are close, the clothes help to decide.

**Learned detector** (`src/detector.py`, `detect.py`). Faster R-CNN from
torchvision, pretrained on COCO. It runs on NVIDIA and Apple GPUs.

### Single-object tracker

The first version of this project. It follows one object with two methods.

**Contour tracker** (`src/track.py`). It predicts where the target should be
from its last position and smoothed velocity, and takes the closest blob within
40 px. If there is none, it keeps predicting for up to 10 frames. Then it gives
up and starts a new track with a new ID.

**Optical flow** (`src/optical_flow.py`). Lucas-Kanade follows feature points on
the target, and their median motion moves the centroid. It uses the target's
mask to choose points, so it is not independent of the segmentation.

## Results: real benchmark

PETS09-S2L1 from [MOTChallenge MOT15](https://motchallenge.net/data/MOT15):
795 frames, 19 people.

| Detections | Tracker | HOTA | MOTA | IDF1 | ID switches |
|---|---|---:|---:|---:|---:|
| MOG2 background subtraction | blobs | 0.37 | 0.20 | 0.44 | 42 |
| Supplied with MOT15 | first version | 0.48 | 0.65 | 0.65 | 111 |
| Supplied with MOT15 | final version | 0.60 | **0.80** | **0.87** | **13** |
| Faster R-CNN, ResNet-50 | final version | **0.61** | **0.80** | 0.82 | 14 |
| Faster R-CNN, MobileNetV3 | final version | 0.58 | 0.79 | 0.75 | 17 |

All settings were chosen on other MOT15 training videos, and then tested here
once: on ten videos for the supplied detections, and on five of them for Faster
R-CNN (TUD-Campus, TUD-Stadtmitte, KITTI-13, KITTI-17, ETH-Sunnyday).

On this video, the two detectors are about equally good. On the five development
videos Faster R-CNN is clearly better (mean HOTA 0.53 instead of 0.39), but its
settings were chosen on exactly these videos, so that comparison favours it.

*Calculated with the official tool, [TrackEval](https://github.com/JonathonLuiten/TrackEval).
The scores in this project (`src/mot_metrics.py`) agree with it: HOTA and IDF1
to 0.0001, MOTA to 0.001. ID switches are counted slightly differently.*

**The detections are the bottleneck.** MOG2 gives a good box (IoU of at least
0.5) for only 52% of the people. The rest:

| Why a person was not found | Share of all people |
|---|---:|
| in one blob with others | 31% |
| only a piece, or a box of the wrong size | 12% |
| no blob at all | 5% |

The supplied detections find 91%.

### Offline and live

The scores above are *offline*: the video waits until the detector is done. A
camera does not wait. While the detector is busy, images are skipped, and when it
is done, people have already moved on. `live_test.py` simulates this, with the
speeds that were measured on a MacBook Air:

| Model | Speed | HOTA offline | Live | Live, with time correction |
|---|---:|---:|---:|---:|
| ResNet-50 (`accurate`) | 2.3 images/s | **0.61** | 0.10 | 0.30 |
| MobileNetV3 (`fast`) | 6.9 images/s | 0.58 | 0.31 | **0.47** |

Offline the large model wins, live the small one does. *Time correction* means
that the Kalman filter uses the real time between two images, and that every box
is moved on to where the person should be now. The camera takes 10 images/s.

### What does each part of the tracker add?

With detections, on the benchmark video. One part is switched off at a time:

| | Supplied: HOTA | ID switches | Faster R-CNN: HOTA | ID switches |
|---|---:|---:|---:|---:|
| **Final version** | **0.60** | **13** | **0.61** | **14** |
| Without motion model | 0.40 | 47 | 0.40 | 59 |
| Without duplicate removal | 0.52 | 51 | 0.61 | 14 |
| Without appearance | 0.59 | 13 | 0.61 | 10 |
| All boxes can start tracks | 0.60 | 9 | 0.62 | 13 |
| Greedy instead of Hungarian | 0.60 | 11 | 0.61 | 14 |
| First version, no extras | 0.48 | 109 | 0.51 | 28 |

With background subtraction (HOTA):

| | 20 synthetic crowds | Real video |
|---|---:|---:|
| All parts | **0.73** | **0.37** |
| Without motion model | 0.39 | 0.23 |
| Without merge handling | 0.62 | 0.31 |
| Greedy instead of Hungarian | 0.74 | 0.37 |

- The motion model matters most, with every detector.
- Duplicate removal is important for the supplied detections. Faster R-CNN
  already does it itself.
- For Faster R-CNN, the limit on the score is what counts: without it, there are
  too many wrong boxes.
- Appearance and Hungarian matching bring little on this video.

*This is one video, so small differences mean little.*

To repeat it, download MOT15 and copy `train/PETS09-S2L1/gt/gt.txt` to
`data/real_video_gt.txt` and `det/det.txt` to `data/real_video_det.txt`. The
video is OpenCV's `vtest.avi`, which shows the same 795 frames.

```bash
python main.py --input data/real_video.mp4 --gt-file data/real_video_gt.txt
python main.py --input data/real_video.mp4 --gt-file data/real_video_gt.txt \
    --det-file data/real_video_det.txt --detector mot15
python main.py --input data/real_video.mp4 --gt-file data/real_video_gt.txt \
    --det-file data/real_video_rcnn.txt --detector rcnn
```

## Results: single object

Both demos are synthetic videos with exact ground truth.

| | Easy demo | Hard demo |
|---|---:|---:|
| Mean IoU | 0.961 | 0.802 |
| Mean Dice | 0.979 | 0.875 |
| Contour tracker: success rate | 100% | 75% |
| Optical flow: success rate | 100% | 76% |
| Contour tracker: mean error | 0.57 px | 91.0 px |
| Optical flow: mean error | 0.03 px | 94.1 px |

*Success rate: share of frames with a visible target where the tracker was
within 20 px of it. Frames without an answer count as failures. Values can
differ between OpenCV builds: one on macOS gives a mean IoU of 0.76 in the
hard demo.*

The **easy** demo is one ball on an empty background. It only shows that the
pipeline works. In particular, 0.03 px is a property of that simple scene and
not a real-world accuracy.

The **hard** demo adds a rotating target that changes size, a post, a wall, a
second ball and changing light. The large mean errors come from one failure:
the target stays behind the wall for longer than 10 frames, and the tracker
continues with the other ball.

![Tracking error in the hard demo](docs/hard_tracking_error.png)

## ROS 2 and Docker

`ros2/tracker_node.py` receives camera images and publishes the tracked people
(`vision_msgs/Detection2DArray`, with the person's ID). It always works on the
newest image and uses the time correction from above. `ros2/video_node.py` plays
a video like a camera. Tested with ROS 2 Jazzy.

```bash
docker build -t person-tracker-ros -f ros2/Dockerfile .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/outputs:/app/outputs" \
    person-tracker-ros
```

This writes `outputs/ros2/tracked.avi`. It uses background subtraction, which
needs no PyTorch. For the learned detector, build with `--build-arg TORCH=yes`
and add `ros2 launch ros2/demo.launch.py detector:=fast` to `docker run`. In
Docker on a Mac it can only use the CPU.

Without ROS: `docker build -t person-tracker .` and
`docker run --rm person-tracker`.

## Limitations

- MOG2 needs a static camera, and people who stand still fade into the
  background.
- People who enter side by side are one blob, and get one ID.
- Appearance is only colour. People in similar clothes can still be confused.
- A person who leaves and comes back gets a new ID.
- The benchmark result is for one easy, well-known sequence.

## Roadmap

1. Fine-tuning the detector on other MOT15 videos
2. Learned appearance features instead of colour histograms
3. Faster inference, for example with ONNX

## Tests

```bash
python -m pytest -q
```

The tests cover the metrics, the Kalman filter, matching, each tracker and full
runs on the demo videos.
GitHub Actions runs them on every push.

## Project structure

```text
main.py                command line
ablation.py            measures what each part adds
detect.py              runs the learned detector
live_test.py           simulates a live camera with a slow detector
Dockerfile             the tracker in a container
ros2/                  ROS 2 nodes, launch file and Dockerfile

src/segment.py         MOG2 and DeepLabV3
src/video.py           reading and writing video files
src/visualize.py       drawing

                       MULTI-OBJECT
src/multi_pipeline.py  main loop
src/multi_track.py     tracker
src/kalman.py          Kalman filter
src/matching.py        Hungarian and greedy matching, duplicate removal
src/appearance.py      colour features
src/detector.py        Faster R-CNN
src/live.py            live simulation
src/online.py          detector and tracker for single images, used by ROS 2
src/mot_metrics.py     HOTA, MOTA, IDF1, ID switches
src/mot_files.py       MOTChallenge file format
src/crowd_data.py      synthetic crowds

                       SINGLE OBJECT
src/pipeline.py        main loop, scoring, saving
src/track.py           contour tracker
src/optical_flow.py    Lucas-Kanade tracker
src/metrics.py         IoU, Dice, centroid error, success rate
src/demo_data.py       synthetic videos
src/plot_results.py    plots

tests/                 tests
```
