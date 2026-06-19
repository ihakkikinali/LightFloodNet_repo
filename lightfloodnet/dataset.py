"""Dataset utilities for Sen1Floods11-style flood segmentation data."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .preprocessing import PreprocessConfig, read_raster, read_sentinel1_input


_IMAGE_COLUMNS = ("image", "image_path", "s1", "s1_path", "S1", "filename", "file", "chip", "chip_id", "id")
_MASK_COLUMNS = ("mask", "mask_path", "label", "label_path", "gt", "gt_path", "target", "target_path")


def _first_existing_column(row: pd.Series, candidates: Iterable[str]) -> Optional[str]:
    for col in candidates:
        if col in row.index and pd.notna(row[col]):
            return col
    return None


@lru_cache(maxsize=4096)
def _glob_one(root: str, filename: str) -> Optional[str]:
    hits = list(Path(root).rglob(filename))
    return str(hits[0]) if hits else None


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(str(value))
    if path.is_absolute() and path.exists():
        return path
    candidate = root / path
    if candidate.exists():
        return candidate
    hit = _glob_one(str(root), path.name)
    if hit is not None:
        return Path(hit)
    return candidate


def infer_mask_path(image_path: Path) -> Path:
    """Infer a hand-labelled mask path from a Sen1Floods11 S1 path."""

    s = str(image_path)
    replacements = [
        ("S1Hand", "LabelHand"),
        ("s1", "label"),
        ("S1", "Label"),
        ("image", "mask"),
        ("images", "masks"),
    ]
    for old, new in replacements:
        candidate = Path(s.replace(old, new))
        if candidate != image_path and candidate.exists():
            return candidate
    stem = image_path.stem.replace("_S1Hand", "_LabelHand").replace("_S1", "_Label")
    return image_path.with_name(stem + image_path.suffix)


class Sen1Floods11Dataset(Dataset):
    """Flexible Sen1Floods11-style dataset reader.

    The CSV may contain explicit image/mask paths or a chip identifier. If no mask
    column is present, the mask path is inferred from the image path using common
    Sen1Floods11 naming conventions.
    """

    def __init__(
        self,
        root: str | Path,
        csv_path: str | Path,
        preprocess: PreprocessConfig = PreprocessConfig(),
        augment=None,
    ) -> None:
        self.root = Path(root)
        self.csv_path = Path(csv_path)
        self.df = pd.read_csv(self.csv_path)
        if len(self.df.columns) == 1 and self.df.columns[0].startswith("Unnamed"):
            self.df.columns = ["image"]
        self.preprocess = preprocess
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def _paths_from_row(self, row: pd.Series) -> Tuple[Path, Path]:
        image_col = _first_existing_column(row, _IMAGE_COLUMNS) or row.index[0]
        image_value = str(row[image_col])
        image_path = _resolve_path(self.root, image_value)

        mask_col = _first_existing_column(row, _MASK_COLUMNS)
        if mask_col is not None:
            mask_path = _resolve_path(self.root, str(row[mask_col]))
        else:
            mask_path = infer_mask_path(image_path)
        return image_path, mask_path

    def __getitem__(self, index: int) -> Dict[str, Tensor | str]:
        row = self.df.iloc[index]
        image_path, mask_path = self._paths_from_row(row)
        image = read_sentinel1_input(image_path, self.preprocess)
        mask_arr, _ = read_raster(mask_path)
        mask = mask_arr[0] if mask_arr.ndim == 3 else mask_arr
        mask = mask.astype(np.int64)

        if self.augment is not None:
            augmented = self.augment(image=np.moveaxis(image, 0, -1), mask=mask)
            image = np.moveaxis(augmented["image"], -1, 0).astype(np.float32)
            mask = augmented["mask"].astype(np.int64)

        return {
            "image": torch.from_numpy(image).float(),
            "mask": torch.from_numpy(mask).long(),
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        }
