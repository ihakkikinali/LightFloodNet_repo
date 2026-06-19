#!/usr/bin/env python3
"""Run LightFloodNet inference on a single Sentinel-1 chip."""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from lightfloodnet import PreprocessConfig, load_checkpoint, read_sentinel1_input
from lightfloodnet.tta import predict_proba
from lightfloodnet.utils import ensure_dir, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on one Sentinel-1 chip.")
    parser.add_argument("--input", type=Path, required=True, help="Path to a two-band Sentinel-1 GeoTIFF or .npy file.")
    parser.add_argument("--weights", type=Path, default=Path("weights/lightfloodnet_best.pth"))
    parser.add_argument("--output", type=Path, default=Path("outputs/prediction_mask.tif"))
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, or cuda.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-tta", action="store_true", help="Disable test-time augmentation.")
    parser.add_argument("--clip-min-db", type=float, default=-30.0)
    parser.add_argument("--clip-max-db", type=float, default=0.0)
    parser.add_argument("--ratio-max", type=float, default=4.0)
    return parser.parse_args()


def write_mask(path: Path, mask: np.ndarray, reference: Path) -> None:
    """Write a binary mask, preserving GeoTIFF metadata when possible."""

    ensure_dir(path.parent)
    if path.suffix.lower() == ".npy":
        np.save(path, mask.astype(np.uint8))
        return

    try:
        import rasterio

        with rasterio.open(reference) as src:
            meta = src.meta.copy()
        meta.update(count=1, dtype="uint8")
        with rasterio.open(path, "w", **meta) as dst:
            dst.write(mask.astype(np.uint8), 1)
    except ImportError:
        fallback = path.with_suffix(".npy")
        np.save(fallback, mask.astype(np.uint8))
        print(f"rasterio is not installed. Saved NumPy mask instead: {fallback}")


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    cfg = PreprocessConfig(
        clip_min_db=args.clip_min_db,
        clip_max_db=args.clip_max_db,
        ratio_max=args.ratio_max,
    )
    model = load_checkpoint(args.weights, device=device)
    image = read_sentinel1_input(args.input, cfg)
    x = torch.from_numpy(image).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = predict_proba(model, x, use_tta=not args.no_tta)
    flood_prob = prob[0, 1].detach().cpu().numpy()
    mask = (flood_prob >= args.threshold).astype(np.uint8)
    write_mask(args.output, mask, args.input)
    print(f"Saved prediction mask: {args.output}")


if __name__ == "__main__":
    main()
