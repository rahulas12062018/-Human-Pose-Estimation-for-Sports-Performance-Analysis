"""
config.py
Central configuration for the Sports Pose Analysis project.
Edit SPORT_CLASSES and paths here to adapt the pipeline to your own sport/dataset.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_VIDEO_DIR = os.path.join(PROJECT_ROOT, "data", "raw_videos")        # data/raw_videos/<class_name>/*.mp4
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")        # extracted keypoint sequences (.npz)
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

# ---------------------------------------------------------------------------
# Skeleton / keypoint format
# ---------------------------------------------------------------------------
# We use the standard COCO 17-keypoint format because it's what torchvision's
# pretrained Keypoint R-CNN (our CNN pose backbone) outputs.
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
NUM_JOINTS = len(KEYPOINT_NAMES)  # 17

# Skeleton connectivity (edges) used to build the graph adjacency matrix
SKELETON_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),                 # head
    (0, 5), (0, 6),                                  # nose to shoulders
    (5, 6),                                          # shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),                 # arms
    (5, 11), (6, 12), (11, 12),                      # torso
    (11, 13), (13, 15), (12, 14), (14, 16),          # legs
]

# Joint index shortcuts, used by utils/angles.py for biomechanical metrics
JOINT_IDX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

# ---------------------------------------------------------------------------
# Action / performance classes
# ---------------------------------------------------------------------------
# NOTE: Public pose+action datasets rarely have cricket/football/badminton
# labels out of the box. PennAction (link in data/download_dataset.py) ships
# racket/bat/throwing actions that map cleanly onto this pipeline, so it's
# listed here as the ready-to-run demo configuration.
#
# To adapt this to cricket, football, badminton etc: record/collect short
# clips per technique, put them in data/raw_videos/<class_name>/*.mp4 using
# the same folder layout, then just replace SPORT_CLASSES below with your
# class names (e.g. "cover_drive", "yorker_bowling", "penalty_kick",
# "smash_shot") and rerun data/prepare_data.py + train.py. Nothing else in
# the pipeline needs to change.
SPORT_CLASSES = [
    "tennis_serve",
    "tennis_swing",
    "baseball_pitch",
    "baseball_swing",
    "golf_swing",
]
NUM_CLASSES = len(SPORT_CLASSES)

# ---------------------------------------------------------------------------
# Sequence / model hyperparameters
# ---------------------------------------------------------------------------
SEQ_LEN = 60          # fixed number of frames per clip fed to the ST-GCN (pad/sample as needed)
IN_CHANNELS = 3        # (x, y, confidence) per joint
BATCH_SIZE = 8
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DEVICE = "cuda"  # falls back to "cpu" automatically at runtime if no GPU

# Pose extraction
POSE_CONF_THRESHOLD = 0.5   # min detection confidence to keep a person
FRAME_SAMPLE_STRIDE = 1     # process every Nth frame (raise to speed up extraction)
