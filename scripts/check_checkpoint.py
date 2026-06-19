#!/usr/bin/env python3
"""Check that the provided checkpoint is compatible with LightFloodNet."""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from lightfloodnet import LightFloodNet, count_parameters, load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a LightFloodNet checkpoint.")
    parser.add_argument("--weights", type=Path, default=Path("weights/lightfloodnet_best.pth"))
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_checkpoint(args.weights, device="cpu")
    n_params = count_parameters(model)
    x = torch.zeros(1, 3, args.height, args.width)
    with torch.no_grad():
        y = model(x)
    print(f"Checkpoint loaded: {args.weights}")
    print(f"Trainable parameters: {n_params:,} ({n_params / 1e6:.2f} M)")
    print(f"Input shape:  {tuple(x.shape)}")
    print(f"Output shape: {tuple(y.shape)}")


if __name__ == "__main__":
    main()
