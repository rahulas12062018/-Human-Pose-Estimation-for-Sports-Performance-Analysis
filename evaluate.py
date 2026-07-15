"""
evaluate.py

Loads a trained ST-GCN checkpoint and evaluates it on the held-out test
split, producing accuracy, a confusion matrix, and a per-class precision/
recall/F1 classification report.

Usage:
    python evaluate.py --checkpoint checkpoints/best_model.pt
"""

import os
import sys
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import PROCESSED_DIR, OUTPUT_DIR, IN_CHANNELS
from train import PoseSequenceDataset
from models.stgcn import STGCN


def plot_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.colorbar(im)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join("checkpoints", "best_model.pt"))
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(args.checkpoint, map_location=device)
    class_names = ckpt["classes"]

    model = STGCN(num_classes=len(class_names), in_channels=IN_CHANNELS).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    csv_path = os.path.join(PROCESSED_DIR, f"{args.split}.csv")
    dataset = PoseSequenceDataset(csv_path)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\n{args.split.upper()} accuracy: {acc:.4f}\n")

    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    print("Confusion matrix:\n", cm)

    report = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0)
    print("\nClassification report:\n", report)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plot_confusion_matrix(cm, class_names, os.path.join(OUTPUT_DIR, "confusion_matrix.png"))

    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(f"{args.split.upper()} accuracy: {acc:.4f}\n\n")
        f.write(report)
    print(f"Report saved -> {os.path.join(OUTPUT_DIR, 'classification_report.txt')}")


if __name__ == "__main__":
    main()
