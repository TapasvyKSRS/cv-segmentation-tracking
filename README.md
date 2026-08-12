# Computer Vision Pipeline for Object Segmentation, Tracking, and Evaluation

A compact end-to-end computer vision project for video segmentation, object tracking, quantitative evaluation, and visualization.

The pipeline follows:

```text
video
→ foreground segmentation
→ mask post-processing
→ contour extraction
→ target association
→ centroid / optical-flow tracking
→ evaluation
→ visualization
```

The project was intentionally developed from a simple baseline into a more robust tracking pipeline by testing failure cases on both synthetic and real video.

---

## What It Implements

* Video loading and frame-wise processing with OpenCV
* Foreground segmentation using MOG2
* Binary mask thresholding
* Morphological mask post-processing
* Contour extraction and bounding-box estimation
* Single-target centroid tracking
* Temporal nearest-neighbour target association
* Constant-velocity motion prediction
* Maximum-jump rejection to reduce identity switching
* Sparse pyramidal Lucas-Kanade optical-flow tracking
* Target-specific optical-flow feature initialization
* Optical-flow feature drift rejection
* Feature reinitialization after tracking loss
* Median optical-flow displacement estimation
* Optical-flow-based centroid propagation
* Trajectory-history management
* Pixel-level IoU evaluation
* Dice-score evaluation
* Contour-centroid tracking error
* Optical-flow tracking error
* Synthetic test-video generation with exact ground-truth masks
* Qualitative validation on a real pedestrian video
* Annotated tracking videos
* CSV result export
* JSON metric summaries
* Tracking-error comparison plots
* Segmentation-performance plots
* Optional PyTorch/Torchvision DeepLabV3 segmentation backend

---

## Project Structure

```text
cv-segmentation-tracking/
├── data/
│   ├── demo.mp4
│   ├── demo_masks/
│   └── real_video.mp4
│
├── outputs/
│   ├── tracked.avi
│   ├── tracked_flow.avi
│   ├── real_tracking_v6.avi
│   ├── results.csv
│   ├── metrics_summary.json
│   ├── tracking_error_comparison.png
│   └── segmentation_metrics.png
│
├── src/
│   ├── __init__.py
│   ├── demo_data.py
│   ├── metrics.py
│   ├── optical_flow.py
│   ├── plot_results.py
│   ├── segment.py
│   ├── track.py
│   └── visualize.py
│
├── tests/
│   └── test_metrics.py
│
├── main.py
├── requirements.txt
├── requirements-torch.txt
└── README.md
```

Some generated videos and outputs may be excluded from a published repository to keep its size small.

---

# Installation

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install the standard dependencies:

```bash
pip install -r requirements.txt
```

The main dependencies are:

```text
NumPy
OpenCV
Matplotlib
PyTest
```

---

# Quick Start

Generate the built-in synthetic video and run the complete pipeline:

```bash
python main.py --generate-demo
```

This generates a synthetic moving-object sequence, ground-truth masks, segmentation results, tracking results, evaluation metrics, and plots.

Typical generated files include:

```text
data/demo.mp4
data/demo_masks/

outputs/tracked.avi
outputs/results.csv
outputs/metrics_summary.json
outputs/tracking_error_comparison.png
outputs/segmentation_metrics.png
```

The current OpenCV configuration writes annotated output videos using MJPG/AVI for reliable cross-platform video writing.

---

# Pipeline Architecture

## A. Foreground Segmentation

File:

```text
src/segment.py
```

The baseline segmentation method uses OpenCV's MOG2 background subtractor.

MOG2 builds an adaptive statistical model of the background and detects pixels whose appearance differs significantly from that model.

Conceptually:

```text
current frame
      ↓
background model
      ↓
foreground detection
      ↓
binary mask
```

The raw foreground result is converted into a binary mask.

Morphological operations are then applied:

```text
Opening
→ removes small isolated foreground noise

Closing
→ fills small holes and gaps inside detected objects
```

The result is a cleaner mask for downstream contour extraction.

---

## B. Contour Extraction and Target Association

File:

```text
src/track.py
```

External contours are extracted from the cleaned foreground mask.

Small contours are rejected using a minimum-area threshold.

For the initial target detection, the largest valid contour is selected.

For subsequent frames, the tracker does not simply select the largest contour again. Instead, it maintains temporal information about the previously tracked object.

The tracker estimates:

```text
previous centroid
+
estimated velocity
        ↓
predicted next position
```

Among the currently detected contours, the candidate closest to this predicted position is selected.

This reduces target switching when several moving objects are visible.

Large unrealistic jumps are rejected using a maximum-distance threshold.

If the tracked object disappears for several frames, the tracker can reset and reacquire a new valid target.

---

## C. Contour-Centroid Tracking

The centroid of a selected contour is computed using image moments.

```text
cx = M10 / M00
cy = M01 / M00
```

The resulting centroid represents the approximate center of the segmented target.

Successive centroid positions are stored to create a trajectory.

The tracker also estimates motion between consecutive frames:

```text
measured velocity
=
current centroid - previous centroid
```

The velocity estimate is smoothed over time:

```text
smoothed velocity
=
0.7 × previous velocity
+
0.3 × measured velocity
```

This creates a lightweight constant-velocity prediction model.

It is simpler than a Kalman filter but provides useful temporal information for target association.

---

## D. Lucas-Kanade Optical-Flow Tracking

File:

```text
src/optical_flow.py
```

A second tracking method uses sparse pyramidal Lucas-Kanade optical flow.

Instead of relying only on the segmented contour centroid, this method follows distinctive visual feature points across consecutive frames.

Feature points are detected using:

```python
cv2.goodFeaturesToTrack(...)
```

Their motion is estimated using:

```python
cv2.calcOpticalFlowPyrLK(...)
```

The optical-flow tracker is restricted to the currently selected target.

The process is approximately:

```text
selected object
      ↓
target-specific mask
      ↓
detect visual feature points
      ↓
track points into next frame
      ↓
reject drifting points
      ↓
estimate object displacement
      ↓
update optical-flow centroid
```

Feature points that move outside the currently selected target mask are rejected.

If all useful features are lost, new features are initialized inside the current target region.

---

## E. Optical-Flow Motion Estimation

The object centroid is not calculated simply as the average position of the feature points.

Instead, corresponding feature points from two consecutive frames are used to calculate motion:

```text
displacement
=
new feature position - old feature position
```

The median displacement across valid features is used as the estimated object motion.

The median is preferred over the mean because it is more robust to individual drifting feature points.

Conceptually:

```text
Feature 1: (+5, +3)
Feature 2: (+5, +2)
Feature 3: (+6, +3)
Feature 4: (+35, -20)   ← possible drift

Median motion ≈ (+5, +3)
```

That displacement is then applied to the previously tracked object centroid.

This gives an optical-flow-based estimate of target motion while keeping the object centroid concept separate from the distribution of feature points.

---

# Target-Specific Optical Flow

During real-video testing, initializing optical flow using the complete foreground mask caused feature points to appear on several moving people.

The pipeline was therefore changed so optical flow receives only the mask of the currently selected target.

Conceptually:

```text
all moving objects
      ↓
contour tracker
      ↓
selected target
      ↓
target bounding region
      ↓
target-specific foreground mask
      ↓
optical-flow features
```

This makes the contour tracker and optical-flow tracker operate on the same selected object.

---

# Optical-Flow Drift Rejection

Tracked feature points can gradually drift away from the object.

To reduce this problem, each new optical-flow point is checked against the current target mask.

```text
new feature point
       ↓
inside target mask?
     /         \
   yes          no
   keep       reject
```

If all feature points are rejected or lost, the tracker initializes a new set of features on the current target.

---

# Trajectory Management

Both tracking methods maintain a history of centroid locations for visualization.

Large jumps between unrelated locations should not be connected by a trajectory line.

The optical-flow tracker therefore checks the distance between consecutive trajectory positions.

If the jump exceeds a threshold, the previous trajectory history is cleared and a new track begins.

The maximum history length is also limited so very old positions are not permanently displayed.

---

# Evaluation

File:

```text
src/metrics.py
```

The synthetic experiment provides exact pixel-level ground-truth masks.

This allows both segmentation and tracking to be evaluated quantitatively.

---

## Intersection over Union — IoU

IoU measures the overlap between a predicted segmentation mask and the ground-truth mask.

```text
                 intersection
IoU = --------------------------------
                  union
```

Equivalently:

```text
|Prediction ∩ Ground Truth|
---------------------------
|Prediction ∪ Ground Truth|
```

The score ranges from:

```text
0 → no overlap
1 → perfect overlap
```

---

## Dice Score

Dice also measures segmentation overlap.

```text
             2 × intersection
Dice = ------------------------------
        prediction + ground truth
```

Again:

```text
0 → no overlap
1 → perfect overlap
```

Dice is typically numerically slightly higher than IoU for the same prediction.

---

## Centroid Tracking Error

Both tracking methods can be compared with the known ground-truth object centroid in the synthetic sequence.

For predicted centroid:

```text
(px, py)
```

and ground-truth centroid:

```text
(gx, gy)
```

the Euclidean tracking error is:

```text
sqrt(
    (px - gx)^2 +
    (py - gy)^2
)
```

The result is measured in pixels.

The project reports:

* contour-centroid tracking error
* Lucas-Kanade optical-flow tracking error

---

# Synthetic Demo

File:

```text
src/demo_data.py
```

A synthetic sequence is included so that the exact ground truth is known.

The scene contains:

* a static background
* a moving object
* controlled visual texture
* mild image noise
* exact pixel-level segmentation masks

The moving object contains internal visual features so Lucas-Kanade optical flow has stable points to track.

---

## MOG2 Warm-Up

MOG2 requires time to establish its background model.

The first 20 synthetic frames therefore contain only the static scene.

```text
Frames 0–19
→ background initialization

Frames 20+
→ moving target
→ segmentation
→ tracking
→ evaluation
```

Evaluation begins after this initialization period.

This is an explicit part of the experimental protocol and is not used to hide failed predictions.

---

# Synthetic Evaluation Results

The built-in synthetic sequence contains:

```text
120 total frames
20 background-initialization frames
100 evaluated frames
```

Current results:

| Metric                           |      Result |
| -------------------------------- | ----------: |
| Mean IoU                         |  **0.9662** |
| Mean Dice                        |  **0.9815** |
| Mean contour-centroid error      | **1.24 px** |
| Mean optical-flow centroid error | **0.00 px** |

These values are measured on the controlled synthetic sequence.

They should **not** be interpreted as general real-world tracking performance.

The optical-flow error reaches approximately zero because the synthetic target follows deterministic motion and contains controlled feature points that move consistently with the object's ground-truth position.

The purpose of this experiment is primarily to verify that the segmentation, tracking, evaluation, and visualization pipeline behaves correctly under known conditions.

---

# Result Visualization

The annotated output video contains:

* segmentation-mask overlay
* selected target bounding box
* contour centroid
* contour-centroid trajectory
* Lucas-Kanade feature points
* optical-flow centroid
* optical-flow trajectory
* frame-level IoU and Dice when ground truth is available

The pipeline also produces:

```text
outputs/results.csv
outputs/metrics_summary.json
outputs/tracking_error_comparison.png
outputs/segmentation_metrics.png
```

---

# Tracking Error Comparison

The generated tracking plot compares:

```text
Contour-centroid tracker
vs.
Lucas-Kanade optical-flow tracker
```

The synthetic sequence demonstrates that the contour-centroid estimate can contain small segmentation-dependent deviations, while optical flow can closely reproduce the controlled motion when stable feature points are available.

---

# Segmentation Performance Plot

The segmentation plot displays:

```text
IoU vs. frame
Dice vs. frame
```

MOG2 initially requires a short adaptation period when the moving object first appears.

After adaptation, segmentation becomes stable and IoU/Dice remain close to 1 for most of the synthetic sequence.

---

# Real-Video Validation

The pipeline was additionally tested using a real OpenCV pedestrian video containing several moving people.

This experiment was important because it exposed failure modes that were not visible in the controlled synthetic test.

The initial implementation simply selected the largest foreground contour in every frame.

This caused the tracker to switch between different people:

```text
Frame 1 → Person A
Frame 2 → Person B
Frame 3 → Person C
```

The resulting trajectory contained unrealistic large jumps.

---

## Improvements Introduced After Real-Video Testing

The real-video experiment motivated several improvements:

### 1. Temporal Nearest-Neighbour Association

The tracker remembers the previous target position rather than treating every frame independently.

### 2. Constant-Velocity Prediction

The previous motion is used to predict the target's likely position in the next frame.

### 3. Maximum-Jump Rejection

Candidates that appear unrealistically far from the predicted target position are rejected.

### 4. Missed-Frame Handling

The tracker can temporarily tolerate missing detections before resetting the target.

### 5. Target-Specific Optical Flow

Lucas-Kanade features are initialized only inside the currently selected target region.

### 6. Optical-Flow Drift Filtering

Tracked feature points that leave the target mask are discarded.

### 7. Feature Reinitialization

If all optical-flow features are lost, new features are detected on the currently selected target.

### 8. Robust Motion Estimation

Median feature displacement is used instead of directly averaging feature positions.

### 9. Trajectory Reset

Large spatial jumps start a new trajectory instead of connecting unrelated target positions.

---

# Real-Video Evaluation

The real pedestrian sequence does not provide the pixel-level ground-truth masks and target trajectory used by this project.

Therefore, the real-video experiment is used for **qualitative robustness evaluation**, not for reporting IoU, Dice, or centroid-error benchmark numbers.

This distinction is important:

```text
Synthetic sequence
→ quantitative evaluation

Real pedestrian sequence
→ qualitative robustness evaluation
```

---

# Running on a Real Video

Place a compatible video inside:

```text
data/
```

For example:

```text
data/real_video.mp4
```

Run:

```bash
python main.py \
  --input data/real_video.mp4 \
  --output-video outputs/real_tracking.mp4 \
  --output-csv outputs/real_results.csv \
  --segmenter mog2 \
  --gt-mask-dir "" \
  --eval-start-frame 20
```

When ground-truth masks are unavailable, segmentation and tracking metrics requiring ground truth are not calculated.

The current OpenCV writer may save the final annotated video as an AVI file using MJPG encoding.

---

# Optional PyTorch Segmentation Backend

The project also contains an optional semantic segmentation backend using Torchvision DeepLabV3 with a ResNet-50 backbone.

Install the additional dependencies:

```bash
pip install -r requirements-torch.txt
```

Then run:

```bash
python main.py \
  --input data/my_video.mp4 \
  --segmenter deeplab \
  --gt-mask-dir ""
```

DeepLabV3 is used with pretrained weights.

The model is **not trained or fine-tuned as part of this project**.

The purpose of this backend is to demonstrate that the tracking and evaluation pipeline is modular and can accept masks generated by either classical or learned segmentation methods.

---

# Why Both Classical and Learned Segmentation?

The MOG2 implementation provides a transparent classical computer-vision baseline.

Its assumptions and failure modes can be inspected directly.

The optional DeepLabV3 backend demonstrates that the downstream components:

```text
tracking
evaluation
visualization
```

do not depend on a single segmentation method.

Conceptually:

```text
              ┌── MOG2
video ────────┤
              └── DeepLabV3
                    ↓
                   mask
                    ↓
               same tracking
                    ↓
               same evaluation
```

---

# Tests

Run:

```bash
python -m pytest -q
```

Expected result:

```text
3 passed
```

The tests currently verify the main evaluation functions, including:

* identical-mask IoU/Dice behavior
* disjoint-mask IoU/Dice behavior
* Euclidean centroid-error calculation

---

# Current Limitations

* MOG2 assumes a mostly stationary camera.
* Major illumination changes can affect foreground segmentation.
* The pipeline maintains one selected target rather than simultaneous identities for all detected objects.
* Nearest-neighbour and constant-velocity association can still fail when objects cross closely.
* Long occlusions can cause the tracked identity to be lost.
* Lucas-Kanade optical flow requires sufficiently textured visual features.
* Optical-flow tracking may degrade under very fast motion, blur, or severe appearance changes.
* The constant-velocity model does not explicitly represent uncertainty.
* The optional DeepLabV3 backend is generic and has not been fine-tuned for a task-specific dataset.
* Tracking operates in 2-D image coordinates.
* Pixel displacement is not converted into metric 3-D motion.
* The real-video experiment currently provides qualitative rather than ground-truth quantitative evaluation.

---

# Natural Next Improvements

Possible future extensions include:

1. Kalman filtering for probabilistic motion estimation
2. Hungarian assignment for multi-object association
3. Explicit track IDs for simultaneous multi-object tracking
4. Appearance embeddings for preserving identity during crossings
5. Track-confidence estimation
6. Better long-term occlusion handling
7. Camera-motion compensation
8. Learned or task-specific segmentation
9. Multi-object trackers such as SORT/DeepSORT/ByteTrack-style association
10. Conversion from pixel-space motion to metric 3-D motion using camera calibration and depth information

---

# Development Progression

An important aspect of this project is that the final design was not implemented all at once.

The project evolved through testing:

```text
Basic segmentation
        ↓
Largest-contour tracking
        ↓
Synthetic evaluation
        ↓
Real-video testing
        ↓
Identity-switching observed
        ↓
Temporal association added
        ↓
Velocity prediction added
        ↓
Optical flow added
        ↓
Feature drift observed
        ↓
Target-specific masking added
        ↓
Drift rejection added
        ↓
Robust displacement estimation added
        ↓
Trajectory cleanup added
```

This iterative process helped identify actual failure cases rather than assuming the original baseline was sufficient.

---

# 30-Second Interview Explanation

> I built a small end-to-end computer-vision pipeline because I wanted to understand the complete chain from video pixels to tracking and quantitative evaluation. I started with MOG2 foreground segmentation, morphological cleanup, contour extraction, and centroid tracking. I created a synthetic sequence with exact ground-truth masks so I could evaluate segmentation using IoU and Dice and tracking using centroid error. I then tested the pipeline on a real multi-person video, where the original largest-contour approach showed identity switching. I improved it with temporal association, constant-velocity prediction, and a second Lucas-Kanade optical-flow tracker using target-specific feature selection, drift rejection, and reinitialization. The project remains deliberately lightweight, but it gave me an end-to-end system where I could observe failure cases, improve the design, and compare tracking approaches.

---

# Why This Project?

The objective was not to create a production-scale multi-object tracker.

Instead, the goal was to build a compact system where every major component could be understood and tested:

```text
segmentation
→ object extraction
→ temporal association
→ motion estimation
→ optical flow
→ evaluation
→ visualization
```

This makes the pipeline useful as a practical study of classical computer vision and tracking fundamentals.

---

# Resume-Safe Description

**Computer Vision Pipeline for Object Segmentation, Tracking, and Evaluation — Independent Project**

* Built a modular Python/OpenCV video pipeline for foreground segmentation, morphological mask processing, contour extraction, temporal target association, and trajectory visualization.
* Implemented contour-centroid and Lucas-Kanade optical-flow tracking with constant-velocity prediction, target-specific feature selection, drift rejection, and feature reinitialization.
* Evaluated segmentation and tracking using IoU, Dice, and centroid error on synthetic ground truth and qualitatively validated robustness on a real pedestrian sequence.
* Added CSV/JSON result export, annotated videos, automated metric plots, and an optional pretrained PyTorch/Torchvision DeepLabV3 segmentation backend.

---

## Important Reporting Note

Synthetic metrics and real-video observations should be reported separately.

The synthetic results:

```text
Mean IoU:                 0.9662
Mean Dice:                0.9815
Mean centroid error:      1.24 px
Mean optical-flow error:  0.00 px
```

belong specifically to the controlled synthetic evaluation.

They should not be presented as benchmark performance on the real pedestrian sequence.

The real-video experiment is used to demonstrate qualitative behavior and expose practical tracking limitations.

---
