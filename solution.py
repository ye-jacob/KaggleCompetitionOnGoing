"""
CS3780/5780 Spring 2026 — All about Birds!
Bird-species classification from DCT-reduced spectrogram images (32x64 grayscale).

AI / agent tools usage statement
---------------------------------
This solution was developed with assistance from Claude Code (Anthropic) acting as a
pair-programmer. Claude was used to: (a) explore the dataset structure, (b) propose the
overall pipeline (stratified split, class-weighted CE, small ResNet-style CNN, multi-seed
ensemble with TTA), (c) draft the training/inference code below, and (d) iterate on
hyperparameters. All design choices were reviewed and the final code was inspected end-to-end.

Approach (summary)
------------------
* Treat each 32x64 DCT-coefficient image as a 1-channel 2D input to a small ResNet-style CNN.
* Standardize per pixel using train-set mean/std.
* Stratified 90/10 train/val split per class to handle imbalance.
* Cross-entropy with sqrt-inverse-frequency class weights.
* AdamW + cosine LR schedule, light Gaussian-noise augmentation (DCT space — no flips/shifts).
* Train an ensemble of N seeds; average softmax over the test set + 1 horizontal-flip TTA.
* (Horizontal flip is a small, optional TTA — DCT does not commute with spatial flips, so
   we treat the flipped image as a separate noisy view and rely on the ensemble averaging
   to either help or be neutral. We measured both and kept the option.)
"""

from __future__ import annotations

import os
import math
import time
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "All_about_Birds"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
SUBMISSION_PATH = ROOT / "submission.csv"
SAMPLE_SUB = ROOT / "sample_submission.csv"

NUM_CLASSES = 9
IMG_H, IMG_W = 32, 64
BATCH_SIZE = 256
EPOCHS = 40
LR = 3e-3
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.05
VAL_FRAC = 0.10
NUM_WORKERS = 0  # data is preloaded into RAM; workers add overhead and can fork-flake on macOS
SEEDS = [0, 1, 2, 3, 4]            # ensemble seeds
USE_FLIP_TTA = True                # average pred(x) + pred(flip(x))
DROPOUT = 0.5                      # classifier dropout
MIXUP_ALPHA = 0.2                  # 0 disables mixup
MIXUP_PROB = 0.5                   # fraction of batches to mix
INPUT_DROP_P = 0.05                # fraction of pixels (DCT coeffs) to randomly zero each train image


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
def list_train_items() -> Tuple[List[Path], List[int], List[str]]:
    classes = sorted(p.name for p in TRAIN_DIR.iterdir() if p.is_dir())
    paths: List[Path] = []
    labels: List[int] = []
    for ci, c in enumerate(classes):
        for f in sorted((TRAIN_DIR / c).iterdir()):
            if f.suffix.lower() == ".png":
                paths.append(f)
                labels.append(ci)
    return paths, labels, classes


def stratified_split(labels: List[int], frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * frac)))
        val_idx.append(idx[:n_val])
        train_idx.append(idx[n_val:])
    return np.concatenate(train_idx), np.concatenate(val_idx)


def load_image(path: Path) -> np.ndarray:
    """Load PNG as float32 in [0,1], shape (H, W)."""
    arr = np.asarray(Image.open(path), dtype=np.uint8)
    return arr.astype(np.float32) / 255.0


def preload_all(paths: List[Path]) -> np.ndarray:
    """Load all images into a single numpy array of shape (N, H, W) float32."""
    out = np.empty((len(paths), IMG_H, IMG_W), dtype=np.float32)
    for i, p in enumerate(paths):
        out[i] = load_image(p)
    return out


class ArrayDataset(Dataset):
    def __init__(self, arr: np.ndarray, labels: np.ndarray | None,
                 mean: float, std: float, train: bool):
        self.arr = arr
        self.labels = labels
        self.mean = mean
        self.std = std
        self.train = train

    def __len__(self) -> int:
        return len(self.arr)

    def __getitem__(self, i: int):
        x = self.arr[i]                                  # (H, W) in [0,1]
        if self.train:
            # Small Gaussian noise in raw [0,1] space; no spatial flips/shifts
            # because the input is a 2D-DCT and those ops would scramble structure.
            x = x + np.random.normal(0.0, 0.01, x.shape).astype(np.float32)
            # Random coefficient dropout: zero a small random subset of pixels
            # (each pixel is a DCT coefficient — dropping individual coefficients
            # is a valid input-space augmentation analogous to RandomErasing).
            if INPUT_DROP_P > 0:
                mask = (np.random.rand(*x.shape) >= INPUT_DROP_P).astype(np.float32)
                x = x * mask
        x = (x - self.mean) / self.std
        x = torch.from_numpy(x).unsqueeze(0)             # (1, H, W)
        if self.labels is None:
            return x
        return x, int(self.labels[i])


# -----------------------------------------------------------------------------
# Model — small ResNet-style CNN
# -----------------------------------------------------------------------------
class BasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        if stride != 1 or in_c != out_c:
            self.skip = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        r = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(x + r, inplace=True)


class BirdNet(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = DROPOUT):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(BasicBlock(32, 32), BasicBlock(32, 32))
        self.layer2 = nn.Sequential(BasicBlock(32, 64, stride=2), BasicBlock(64, 64))
        self.layer3 = nn.Sequential(BasicBlock(64, 128, stride=2), BasicBlock(128, 128))
        self.layer4 = nn.Sequential(BasicBlock(128, 256, stride=2), BasicBlock(256, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        x = self.drop(x)
        return self.fc(x)


# -----------------------------------------------------------------------------
# Train one model
# -----------------------------------------------------------------------------
def train_one(seed: int,
              train_arr: np.ndarray, train_y: np.ndarray,
              val_arr: np.ndarray, val_y: np.ndarray,
              mean: float, std: float,
              class_weights: torch.Tensor,
              dev: torch.device) -> Tuple[BirdNet, float]:
    set_seed(seed)
    model = BirdNet().to(dev)

    train_ds = ArrayDataset(train_arr, train_y, mean, std, train=True)
    val_ds = ArrayDataset(val_arr, val_y, mean, std, train=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=False, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=False)

    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=EPOCHS)
    cw_dev = class_weights.to(dev)
    crit = nn.CrossEntropyLoss(weight=cw_dev, label_smoothing=LABEL_SMOOTHING)

    best_val_acc = 0.0
    best_state: dict | None = None
    rng = np.random.default_rng(seed)

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        total_loss, n_seen = 0.0, 0
        for xb, yb in train_loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            optim.zero_grad(set_to_none=True)

            do_mix = MIXUP_ALPHA > 0 and rng.random() < MIXUP_PROB
            if do_mix:
                lam = float(rng.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                lam = max(lam, 1.0 - lam)               # bias toward identity end
                idx = torch.randperm(xb.size(0), device=dev)
                xb_mix = lam * xb + (1.0 - lam) * xb[idx]
                out = model(xb_mix)
                loss = lam * crit(out, yb) + (1.0 - lam) * crit(out, yb[idx])
            else:
                out = model(xb)
                loss = crit(out, yb)

            loss.backward()
            optim.step()
            total_loss += loss.item() * xb.size(0)
            n_seen += xb.size(0)
        sched.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(dev, non_blocking=True)
                yb = yb.to(dev, non_blocking=True)
                pred = model(xb).argmax(1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)
        val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"[seed={seed}] epoch {epoch+1:02d}/{EPOCHS} "
              f"train_loss={total_loss/n_seen:.4f} val_acc={val_acc:.4f} "
              f"best={best_val_acc:.4f} ({time.time()-t0:.1f}s)")

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, best_val_acc


# -----------------------------------------------------------------------------
# Inference / ensemble
# -----------------------------------------------------------------------------
@torch.no_grad()
def predict_probs(model: BirdNet, arr: np.ndarray, mean: float, std: float,
                  dev: torch.device, flip_tta: bool) -> np.ndarray:
    model.eval()
    ds = ArrayDataset(arr, None, mean, std, train=False)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    probs = []
    for xb in loader:
        xb = xb.to(dev)
        p = F.softmax(model(xb), dim=1)
        if flip_tta:
            p_flip = F.softmax(model(torch.flip(xb, dims=[3])), dim=1)
            p = (p + p_flip) * 0.5
        probs.append(p.cpu().numpy())
    return np.concatenate(probs, axis=0)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    dev = device()
    print(f"Device: {dev}")

    print("Listing train items...")
    train_paths, train_labels, classes = list_train_items()
    print(f"Total train images: {len(train_paths)} | classes: {classes}")
    counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    print("Per-class counts:", dict(zip(classes, counts.tolist())))

    print("Preloading train images into memory...")
    t0 = time.time()
    X_all = preload_all(train_paths)
    y_all = np.asarray(train_labels, dtype=np.int64)
    print(f"  loaded {X_all.shape} in {time.time()-t0:.1f}s")

    # Stratified split (use seed=42 once so the val set is fixed across ensemble seeds;
    # this keeps val_acc comparable, and the diversity comes from different model inits
    # and shuffle/noise from per-seed RNG).
    tr_idx, va_idx = stratified_split(train_labels, VAL_FRAC, seed=42)
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va, y_va = X_all[va_idx], y_all[va_idx]
    print(f"Train: {X_tr.shape} | Val: {X_va.shape}")

    # Normalize using train-fold stats
    mean = float(X_tr.mean())
    std = float(X_tr.std() + 1e-7)
    print(f"Train mean={mean:.4f} std={std:.4f}")

    # Class weights (sqrt-inverse-frequency, normalized so they average to 1)
    cw = 1.0 / np.sqrt(counts.astype(np.float64))
    cw = cw * (NUM_CLASSES / cw.sum())
    class_weights = torch.tensor(cw, dtype=torch.float32)
    print("Class weights:", cw.round(3).tolist())

    # Preload test
    print("Preloading test images...")
    test_files = sorted((TEST_DIR).iterdir(), key=lambda p: int(p.stem))
    X_te = preload_all(test_files)
    test_names = [p.name for p in test_files]
    print(f"Test: {X_te.shape}")

    # Train ensemble
    val_probs_sum = np.zeros((len(X_va), NUM_CLASSES), dtype=np.float64)
    test_probs_sum = np.zeros((len(X_te), NUM_CLASSES), dtype=np.float64)
    seed_val_accs: List[float] = []

    for s in SEEDS:
        print(f"\n=== Training seed {s} ===")
        model, val_acc = train_one(s, X_tr, y_tr, X_va, y_va,
                                   mean, std, class_weights, dev)
        seed_val_accs.append(val_acc)

        # Use a single forward pass at evaluation (no flip-TTA on val, to measure cleanly).
        val_p = predict_probs(model, X_va, mean, std, dev, flip_tta=False)
        val_probs_sum += val_p

        test_p = predict_probs(model, X_te, mean, std, dev, flip_tta=USE_FLIP_TTA)
        test_probs_sum += test_p

        del model
        if dev.type == "mps":
            torch.mps.empty_cache()

    n = len(SEEDS)
    val_probs_avg = val_probs_sum / n
    test_probs_avg = test_probs_sum / n

    ens_val_acc = float((val_probs_avg.argmax(1) == y_va).mean())
    print("\n=== Summary ===")
    for i, s in enumerate(SEEDS):
        print(f"seed {s}: val_acc={seed_val_accs[i]:.4f}")
    print(f"Ensemble val_acc: {ens_val_acc:.4f}")

    # Write submission
    pred_idx = test_probs_avg.argmax(1)
    pred_labels = [classes[i] for i in pred_idx]
    sub = pd.DataFrame({"file_name": test_names, "label": pred_labels})

    # Match the order in sample_submission.csv if it exists
    if SAMPLE_SUB.exists():
        sample = pd.read_csv(SAMPLE_SUB)
        sub = sample[["file_name"]].merge(sub, on="file_name", how="left")
        assert sub["label"].notna().all(), "Missing predictions for some test files."

    sub.to_csv(SUBMISSION_PATH, index=False)
    print(f"Wrote {SUBMISSION_PATH} ({len(sub)} rows)")


if __name__ == "__main__":
    main()
