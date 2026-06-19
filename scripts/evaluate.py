#!/usr/bin/env python3
"""Evaluate LightFloodNet on a Sen1Floods11-style CSV split."""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import torch
from torch.utils.data import DataLoader

from lightfloodnet.dataset import Sen1Floods11Dataset
from lightfloodnet.metrics import compute_binary_metrics
from lightfloodnet.model import load_checkpoint
from lightfloodnet.preprocessing import PreprocessConfig
from lightfloodnet.tta import predict_mask
from lightfloodnet.utils import ensure_dir, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LightFloodNet.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True, help="CSV split file.")
    parser.add_argument("--weights", type=Path, default=Path("weights/lightfloodnet_best.pth"))
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation.csv"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--clip-min-db", type=float, default=-30.0)
    parser.add_argument("--clip-max-db", type=float, default=0.0)
    parser.add_argument("--ratio-max", type=float, default=4.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    cfg = PreprocessConfig(args.clip_min_db, args.clip_max_db, args.ratio_max)
    dataset = Sen1Floods11Dataset(args.data_root, args.csv, preprocess=cfg)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = load_checkpoint(args.weights, device=device)

    rows = []
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"]
        preds = predict_mask(model, images, threshold=args.threshold, use_tta=not args.no_tta).cpu()
        for i in range(preds.shape[0]):
            metrics = compute_binary_metrics(preds[i], masks[i]).as_dict()
            metrics["image_path"] = batch["image_path"][i]
            metrics["mask_path"] = batch["mask_path"][i]
            rows.append(metrics)

    df = pd.DataFrame(rows)
    ensure_dir(args.output.parent)
    df.to_csv(args.output, index=False)
    print(df[["iou", "f1", "precision", "recall"]].mean().to_string())
    print(f"Saved per-chip results: {args.output}")


if __name__ == "__main__":
    main()
