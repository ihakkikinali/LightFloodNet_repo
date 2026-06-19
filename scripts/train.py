#!/usr/bin/env python3
"""Minimal LightFloodNet training script.

This script is intended as a clean, reproducible starting point. It follows the
reported training setup but keeps paths and preprocessing parameters configurable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from lightfloodnet.dataset import Sen1Floods11Dataset
from lightfloodnet.losses import FocalTverskyLoss
from lightfloodnet.metrics import compute_binary_metrics
from lightfloodnet.model import LightFloodNet, count_parameters
from lightfloodnet.preprocessing import PreprocessConfig
from lightfloodnet.utils import ensure_dir, get_device, set_seed


def build_augmentations():
    """Build the training augmentation pipeline if Albumentations is installed."""

    try:
        import albumentations as A
    except ImportError:
        return None

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.10, rotate_limit=15, p=0.4),
            A.GaussNoise(p=0.3),
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightFloodNet.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/train"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--clip-min-db", type=float, default=-30.0)
    parser.add_argument("--clip-max-db", type=float, default=0.0)
    parser.add_argument("--ratio-max", type=float, default=4.0)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


@torch.no_grad()
def validate(model: LightFloodNet, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    scores = []
    for batch in loader:
        x = batch["image"].to(device)
        y = batch["mask"]
        pred = torch.softmax(model(x), dim=1).argmax(dim=1).cpu()
        for i in range(pred.shape[0]):
            scores.append(compute_binary_metrics(pred[i], y[i]).iou)
    return float(sum(scores) / max(len(scores), 1))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    output_dir = ensure_dir(args.output_dir)
    cfg = PreprocessConfig(args.clip_min_db, args.clip_max_db, args.ratio_max)

    train_set = Sen1Floods11Dataset(args.data_root, args.train_csv, preprocess=cfg, augment=build_augmentations())
    val_set = Sen1Floods11Dataset(args.data_root, args.val_csv, preprocess=cfg, augment=None)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=args.num_workers)

    model = LightFloodNet().to(device)
    print(f"Trainable parameters: {count_parameters(model):,}")
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = FocalTverskyLoss(tversky_alpha=0.3, tversky_beta=0.7)
    scaler = GradScaler(enabled=device.type == "cuda")

    best_iou = -1.0
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            x = batch["image"].to(device)
            y = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu().item())
        scheduler.step()

        val_iou = validate(model, val_loader, device)
        mean_loss = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch:03d}: loss={mean_loss:.4f}, val_iou={val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            bad_epochs = 0
            torch.save(model.state_dict(), output_dir / "lightfloodnet_best.pth")
        else:
            bad_epochs += 1
            if epoch > 5 and bad_epochs >= args.patience:
                print("Early stopping triggered.")
                break

    print(f"Best validation IoU: {best_iou:.4f}")
    print(f"Best checkpoint: {output_dir / 'lightfloodnet_best.pth'}")


if __name__ == "__main__":
    main()
