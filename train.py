"""
train.py

Trains the ST-GCN model (models/stgcn.py) on the pose sequences produced by
data/prepare_data.py, to classify sports technique/action from skeleton
motion. This trained classifier is also used inside analyze_performance.py
to auto-label which technique a new clip most resembles.

Usage:
    python train.py --epochs 50 --batch_size 8
"""

import os
import sys
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import (PROCESSED_DIR, CHECKPOINT_DIR, SPORT_CLASSES, SEQ_LEN,
                     IN_CHANNELS, BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE,
                     WEIGHT_DECAY)
from models.stgcn import STGCN


class PoseSequenceDataset(Dataset):
    """
    Loads (T, 17, 3) keypoint sequences saved as .npy files, normalizes
    coordinates, and resamples/pads every clip to a fixed length (SEQ_LEN)
    so they can be batched together.
    """

    def __init__(self, csv_path, seq_len=SEQ_LEN):
        self.seq_len = seq_len
        self.samples = []  # list of (filepath, label_idx)
        self.class_to_idx = {c: i for i, c in enumerate(SPORT_CLASSES)}

        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                label = row["label"]
                if label in self.class_to_idx:
                    self.samples.append((row["filepath"], self.class_to_idx[label]))

    def __len__(self):
        return len(self.samples)

    def _resample(self, seq):
        """Linearly resample the temporal axis to exactly self.seq_len frames."""
        T = seq.shape[0]
        if T == self.seq_len:
            return seq
        idx = np.linspace(0, T - 1, self.seq_len)
        idx = np.round(idx).astype(int)
        return seq[idx]

    def _normalize(self, seq):
        """
        Normalizes x,y coordinates to be roughly scale/translation invariant:
        centers on the hip midpoint and scales by torso length. Confidence
        (3rd channel) is left as-is.
        """
        from config import JOINT_IDX
        hip_mid = (seq[:, JOINT_IDX["left_hip"], :2] + seq[:, JOINT_IDX["right_hip"], :2]) / 2.0
        shoulder_mid = (seq[:, JOINT_IDX["left_shoulder"], :2] + seq[:, JOINT_IDX["right_shoulder"], :2]) / 2.0
        torso_len = np.linalg.norm(shoulder_mid - hip_mid, axis=1, keepdims=True)
        torso_len = np.clip(torso_len, 1e-3, None)

        seq_norm = seq.copy()
        seq_norm[:, :, 0] = (seq[:, :, 0] - hip_mid[:, 0:1]) / torso_len
        seq_norm[:, :, 1] = (seq[:, :, 1] - hip_mid[:, 1:2]) / torso_len
        return seq_norm

    def __getitem__(self, index):
        path, label = self.samples[index]
        seq = np.load(path).astype(np.float32)   # (T, 17, 3)
        seq = self._normalize(seq)
        seq = self._resample(seq)                  # (SEQ_LEN, 17, 3)

        # rearrange to (C, T, V) as expected by STGCN
        seq = np.transpose(seq, (2, 0, 1))         # (3, SEQ_LEN, 17)
        return torch.from_numpy(seq).float(), label


def run_epoch(model, loader, optimizer, criterion, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(dim=1) == y).sum().item()
            total += x.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train_csv = os.path.join(PROCESSED_DIR, "train.csv")
    val_csv = os.path.join(PROCESSED_DIR, "val.csv")
    if not os.path.exists(train_csv):
        raise FileNotFoundError(
            f"{train_csv} not found. Run data/prepare_data.py first to build the dataset splits."
        )

    train_ds = PoseSequenceDataset(train_csv)
    val_ds = PoseSequenceDataset(val_csv)
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = STGCN(num_classes=len(SPORT_CLASSES), in_channels=IN_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, criterion, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, criterion, device, train=False)

        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            torch.save({
                "model_state": model.state_dict(),
                "classes": SPORT_CLASSES,
                "val_acc": val_acc,
                "epoch": epoch,
            }, ckpt_path)
            print(f"  -> New best model saved (val_acc={val_acc:.3f}) -> {ckpt_path}")

    print(f"Training complete. Best val accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    main()
