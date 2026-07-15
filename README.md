# Human Pose Estimation for Sports Performance Analysis
### Using a Deep CNN + Graph Network (ST-GCN)

Manually reviewing match footage frame-by-frame to judge an athlete's
technique is slow and subjective. This project builds an automated pipeline
that takes a raw sports video and outputs objective, quantitative
performance analysis: joint angles, movement speed, left/right symmetry,
smoothness, and a technique/action classification — with a skeleton-overlay
annotated video and a written report.

## 1. Architecture

```
 Raw video
     │
     ▼
┌─────────────────────────┐
│  Deep CNN (Keypoint     │   pose_extraction/extract_keypoints.py
│  R-CNN, ResNet-50+FPN,  │   -> per-frame 17-joint (COCO) skeleton:
│  pretrained on COCO)    │      (x, y, confidence) per joint
└─────────────────────────┘
     │  pose sequence (T, 17, 3)
     ▼
┌─────────────────────────┐
│  ST-GCN Graph Network   │   models/stgcn.py + models/graph.py
│  - Spatial graph conv    │   -> learns joint-relationship patterns
│    over the skeleton     │      (posture) AND motion dynamics (temporal
│  - Temporal conv over    │      conv) jointly
│    frames                │   -> predicted technique/action class
└─────────────────────────┘
     │
     ▼
┌─────────────────────────┐
│  Biomechanical metrics   │   utils/angles.py
│  (rule-based, from raw   │   -> joint angles, peak joint speed,
│  keypoints, no training  │      L/R symmetry, movement smoothness
│  needed)                 │
└─────────────────────────┘
     │
     ▼
 Annotated video + plots + JSON/text performance report
     (analyze_performance.py)
```

**Why a pretrained CNN for pose extraction, rather than training one from
scratch?** Pose-estimation backbones need COCO-keypoints-scale data
(100k+ annotated images) to train well. Re-using a strong pretrained
Keypoint R-CNN (transfer learning) to get the skeleton, then training your
own graph network *on top* of that for the sports-specific task
(technique classification + performance metrics), is standard practice and
is where the actual project-specific deep learning work goes.

**Why a graph network (ST-GCN) rather than a plain CNN/LSTM on
keypoints?** Body joints aren't independent — an elbow angle only makes
sense in relation to the shoulder and wrist. Representing the skeleton as a
graph (models/graph.py builds the adjacency matrix from anatomical
connections) lets the network's spatial convolutions mix information
between joints that are actually connected, while temporal convolutions
separately model motion across frames. This is the standard formulation
from Yan et al., *"Spatial Temporal Graph Convolutional Networks for
Skeleton-Based Action Recognition"* (AAAI 2018).

## 2. Project structure

```
sports-pose-analysis/
├── config.py                    # all paths, classes, hyperparameters
├── requirements.txt
├── data/
│   ├── download_dataset.py       # instructions for getting PennAction / your own data
│   ├── organize_pennaction.py    # converts raw PennAction release -> project folder layout
│   ├── prepare_data.py           # runs CNN pose extraction over all videos, builds splits
│   └── raw_videos/<class>/*.mp4  # put your videos here (see section 3)
├── pose_extraction/
│   └── extract_keypoints.py      # CNN (Keypoint R-CNN) pose extractor
├── models/
│   ├── graph.py                  # skeleton adjacency matrix construction
│   └── stgcn.py                  # ST-GCN model definition
├── utils/
│   ├── angles.py                 # joint angle / velocity / symmetry / smoothness metrics
│   └── visualization.py          # skeleton overlay drawing, plots
├── train.py                      # trains the ST-GCN classifier
├── evaluate.py                   # accuracy, confusion matrix, classification report
├── analyze_performance.py        # END-TO-END: video in -> full report out
├── demo.py                       # thin CLI wrapper: `python demo.py video.mp4`
├── checkpoints/                  # trained model weights land here
└── outputs/                      # annotated videos, plots, reports land here
```

## 3. Setup

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended for training the ST-GCN and speeds up pose
extraction significantly, but everything also runs on CPU (slower).

### Getting a dataset

You asked to focus on a specific sport (e.g. cricket / football /
badminton). Be aware: **public datasets that combine pose AND
technique/action labels are limited for these specific sports.** Two
practical options, both supported out of the box by this codebase:

**Option A — quick working demo (recommended to get something running fast):**
Use the **PennAction** dataset (Zhang et al., ICCV 2013), which has
labelled clips for racket/bat/throw sports actions that plug directly into
`config.SPORT_CLASSES`: `tennis_serve`, `tennis_swing`, `baseball_pitch`,
`baseball_swing`, `golf_swing`.
```bash
# 1. Download from http://dreamdragon.github.io/PennAction/ and unzip
# 2. Convert it into this project's folder layout:
python data/organize_pennaction.py --src /path/to/PennAction
```

**Option B — your actual target sport (cricket/football/badminton):**
Collect short clips (5–10 sec each) per technique you care about, e.g.:
- Cricket: `cover_drive`, `pull_shot`, `yorker_bowling`
- Football: `penalty_kick`, `header`, `throw_in`
- Badminton: `smash`, `clear`, `drop_shot`

Place them in `data/raw_videos/<class_name>/*.mp4`, then update
`SPORT_CLASSES` in `config.py` to match your class names. Nothing else in
the pipeline needs to change — the CNN pose extractor, ST-GCN, and metrics
all work on any skeleton sequence regardless of sport.

### Extract poses and build train/val/test splits
```bash
python data/prepare_data.py --stride 1
```
This runs the CNN pose extractor over every video and saves the results in
`data/processed/`, plus `train.csv` / `val.csv` / `test.csv`.

## 4. Training the ST-GCN classifier

```bash
python train.py --epochs 50 --batch_size 8
```
Saves the best checkpoint (by validation accuracy) to
`checkpoints/best_model.pt`.

## 5. Evaluation

```bash
python evaluate.py --checkpoint checkpoints/best_model.pt --split test
```
Prints test accuracy and a per-class classification report, and saves a
confusion matrix plot to `outputs/confusion_matrix.png`.

## 6. Full performance analysis on a new video

```bash
python analyze_performance.py --video path/to/clip.mp4
# or simply:
python demo.py path/to/clip.mp4
```

This is the main deliverable. It produces, in `outputs/`:
- `<name>_annotated.mp4` — video with skeleton overlay drawn on every frame
- `<name>_angles.png` — joint-angle-over-time plot
- `<name>_dashboard.png` — bar-chart summary of angles/symmetry/smoothness
- `<name>_report.json` — all metrics in machine-readable form
- `<name>_report.txt` — human-readable summary, e.g.:

```
Performance Analysis Report: cover_drive_clip3
==================================================
Predicted technique/action: tennis_swing  (confidence: 87.4%)
Frames analyzed: 96

Average joint angles (degrees):
  - left_elbow           :  142.3
  - right_elbow          :   98.1
  ...
Peak left wrist speed:  612.4 px/s
Knee angle symmetry (L vs R, lower=better):  6.2 deg
```

If no trained checkpoint exists yet, `analyze_performance.py` still runs —
it just skips the technique classification step and reports the
biomechanical metrics only, since those are computed directly from
keypoints and need no training.

## 7. Metrics explained

| Metric | What it measures | Why it matters |
|---|---|---|
| Joint angles (elbow, knee, shoulder, torso lean) | Geometric angle at each joint per frame | Core technique indicators (e.g. elbow extension on a drive/serve) |
| Range of motion | Max − min angle across the clip | How fully a joint is used through the motion |
| Peak wrist speed | Frame-to-frame joint displacement × fps | Proxy for bat/racket/foot speed at contact |
| L/R symmetry | Mean abs. difference between left/right joint angles | Flags compensation patterns / imbalance |
| Movement smoothness | Mean absolute jerk (3rd derivative of position) | Lower = more controlled, less jerky motion |

## 8. Notes and limitations

- Pose extraction quality depends on camera angle, occlusion, and video
  resolution — works best with a mostly-unobstructed side or 3/4 view of
  the athlete.
- The CNN pose backbone is pretrained on COCO (general human poses), not
  sport-specific, so quirks like a bat or racket in-hand are not modeled as
  keypoints themselves — only body joints are tracked.
- The ST-GCN classifier's accuracy depends entirely on how much labelled
  data you provide for your target classes; the biomechanical-metrics half
  of the pipeline (angles/speed/symmetry) requires no training data at all
  and works immediately on any video.

## 9. References

- Yan, S., Xiong, Y., Lin, D. (2018). *Spatial Temporal Graph Convolutional
  Networks for Skeleton-Based Action Recognition.* AAAI.
- Zhang, W., Zhu, M., Derpanis, K. (2013). *From Actemes to Action: A
  Strongly-supervised Representation for Detailed Action Understanding.* ICCV.
  (PennAction dataset)
- He, K. et al. (2017). *Mask R-CNN* (Keypoint R-CNN is the keypoint-detection
  variant used by torchvision's pretrained pose backbone here).
