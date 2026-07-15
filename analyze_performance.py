"""
analyze_performance.py

The main deliverable script: takes a raw sports video and produces a full
objective performance analysis, replacing manual frame-by-frame review.

Pipeline:
    1. CNN pose extraction (pose_extraction/extract_keypoints.py) -> per-frame
       17-joint skeleton sequence.
    2. (optional) ST-GCN classification (models/stgcn.py + trained checkpoint)
       -> predicted technique/action label + confidence.
    3. Biomechanical metrics (utils/angles.py) -> joint angles over time,
       peak wrist speed, left/right symmetry, movement smoothness.
    4. Outputs:
        - outputs/<name>_annotated.mp4   (video with skeleton overlay)
        - outputs/<name>_angles.png      (joint angle time-series plot)
        - outputs/<name>_dashboard.png   (metrics dashboard)
        - outputs/<name>_report.json     (all numbers, machine-readable)
        - outputs/<name>_report.txt      (human-readable summary)

Usage:
    python analyze_performance.py --video path/to/match_clip.mp4 \
        [--checkpoint checkpoints/best_model.pt]
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import OUTPUT_DIR, SEQ_LEN, IN_CHANNELS, SPORT_CLASSES
from pose_extraction.extract_keypoints import PoseExtractor
from utils.angles import summarize_performance, compute_all_angles
from utils.visualization import render_annotated_video, plot_angle_series, plot_metrics_dashboard
from models.stgcn import STGCN


def classify_technique(seq, checkpoint_path, device):
    """Runs the trained ST-GCN classifier on a pose sequence, if a checkpoint
    is available. Returns (label, confidence) or (None, None) if no
    checkpoint is found (metrics-only mode still works without one)."""
    if not os.path.exists(checkpoint_path):
        print(f"[INFO] No checkpoint found at {checkpoint_path} - skipping "
              f"technique classification, biomechanical metrics only.")
        return None, None

    ckpt = torch.load(checkpoint_path, map_location=device)
    class_names = ckpt["classes"]
    model = STGCN(num_classes=len(class_names), in_channels=IN_CHANNELS).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # normalize + resample to SEQ_LEN, matching train.py's PoseSequenceDataset
    from config import JOINT_IDX
    hip_mid = (seq[:, JOINT_IDX["left_hip"], :2] + seq[:, JOINT_IDX["right_hip"], :2]) / 2.0
    shoulder_mid = (seq[:, JOINT_IDX["left_shoulder"], :2] + seq[:, JOINT_IDX["right_shoulder"], :2]) / 2.0
    torso_len = np.clip(np.linalg.norm(shoulder_mid - hip_mid, axis=1, keepdims=True), 1e-3, None)

    seq_norm = seq.copy()
    seq_norm[:, :, 0] = (seq[:, :, 0] - hip_mid[:, 0:1]) / torso_len
    seq_norm[:, :, 1] = (seq[:, :, 1] - hip_mid[:, 1:2]) / torso_len

    T = seq_norm.shape[0]
    idx = np.round(np.linspace(0, T - 1, SEQ_LEN)).astype(int)
    seq_resampled = seq_norm[idx]
    x = np.transpose(seq_resampled, (2, 0, 1))[None, ...]  # (1, 3, SEQ_LEN, 17)
    x = torch.from_numpy(x).float().to(device)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1)[0]
        pred_idx = probs.argmax().item()

    return class_names[pred_idx], float(probs[pred_idx])


def build_text_report(name, label, confidence, summary):
    lines = [
        f"Performance Analysis Report: {name}",
        "=" * 50,
    ]
    if label is not None:
        lines.append(f"Predicted technique/action: {label}  (confidence: {confidence:.1%})")
    lines.append(f"Frames analyzed: {summary['num_frames']}")
    lines.append("")
    lines.append("Average joint angles (degrees):")
    for k, v in summary["angles_mean"].items():
        lines.append(f"  - {k:22s}: {v:6.1f}")
    lines.append("")
    lines.append("Range of motion per joint (degrees):")
    for k, v in summary["angles_range"].items():
        lines.append(f"  - {k:22s}: {v:6.1f}")
    lines.append("")
    lines.append(f"Peak left wrist speed:  {summary['wrist_speed_max_left']:.1f} px/s")
    lines.append(f"Peak right wrist speed: {summary['wrist_speed_max_right']:.1f} px/s")
    lines.append(f"Knee angle symmetry (L vs R, lower=better):  {summary['knee_symmetry_deg']:.1f} deg")
    lines.append(f"Elbow angle symmetry (L vs R, lower=better): {summary['elbow_symmetry_deg']:.1f} deg")
    lines.append(f"Left wrist movement smoothness (lower=smoother):  {summary['smoothness_left_wrist']:.1f}")
    lines.append(f"Right wrist movement smoothness (lower=smoother): {summary['smoothness_right_wrist']:.1f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to input sports video")
    parser.add_argument("--checkpoint", default=os.path.join("checkpoints", "best_model.pt"))
    parser.add_argument("--fps", type=float, default=None, help="Override FPS for velocity calcs")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"[1/4] Extracting pose sequence with CNN backbone from '{args.video}' ...")
    extractor = PoseExtractor(device=device)
    seq = extractor.extract_video(args.video)
    print(f"      -> {seq.shape[0]} frames, {seq.shape[1]} joints")

    import cv2
    cap = cv2.VideoCapture(args.video)
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    print("[2/4] Classifying technique with ST-GCN (graph network) ...")
    label, confidence = classify_technique(seq, args.checkpoint, device)
    if label:
        print(f"      -> Predicted: {label} ({confidence:.1%} confidence)")

    print("[3/4] Computing biomechanical metrics (angles, speed, symmetry, smoothness) ...")
    summary = summarize_performance(seq, fps=fps)
    angles = compute_all_angles(seq)

    print("[4/4] Rendering outputs (annotated video, plots, report) ...")
    render_annotated_video(args.video, seq, os.path.join(OUTPUT_DIR, f"{name}_annotated.mp4"))
    plot_angle_series(angles, os.path.join(OUTPUT_DIR, f"{name}_angles.png"), fps=fps)
    plot_metrics_dashboard(summary, os.path.join(OUTPUT_DIR, f"{name}_dashboard.png"))

    report_json = {
        "video": args.video,
        "predicted_technique": label,
        "confidence": confidence,
        **summary,
    }
    with open(os.path.join(OUTPUT_DIR, f"{name}_report.json"), "w") as f:
        json.dump(report_json, f, indent=2)

    text_report = build_text_report(name, label, confidence, summary)
    with open(os.path.join(OUTPUT_DIR, f"{name}_report.txt"), "w") as f:
        f.write(text_report)

    print("\n" + text_report)
    print(f"\nAll outputs saved in: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
