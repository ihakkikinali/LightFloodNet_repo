"""Input preprocessing utilities for Sentinel-1 SAR chips."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class PreprocessConfig:
    """Preprocessing parameters used to construct the 3-channel input tensor."""

    clip_min_db: float = -30.0
    clip_max_db: float = 0.0
    ratio_max: float = 4.0
    eps: float = 1e-6


def scale_db(channel: np.ndarray, cfg: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Clip a SAR dB channel and linearly rescale it to [0, 1]."""

    clipped = np.clip(channel.astype(np.float32), cfg.clip_min_db, cfg.clip_max_db)
    return (clipped - cfg.clip_min_db) / (cfg.clip_max_db - cfg.clip_min_db)


def make_three_channel_input(
    vv_db: np.ndarray,
    vh_db: np.ndarray,
    cfg: PreprocessConfig = PreprocessConfig(),
) -> np.ndarray:
    """Create the LightFloodNet input tensor from VV and VH backscatter channels.

    The first two channels are clipped and min-max scaled VV/VH inputs. The third
    channel is a bounded normalised polarisation-contrast feature.
    """

    vv = scale_db(vv_db, cfg)
    vh = scale_db(vh_db, cfg)
    contrast = np.clip(vh / (vv + cfg.eps), 0.0, cfg.ratio_max) / cfg.ratio_max
    return np.stack([vv, vh, contrast], axis=0).astype(np.float32)


def to_tensor(array: np.ndarray) -> Tensor:
    """Convert a channel-first NumPy array to a float32 Torch tensor."""

    if array.ndim != 3:
        raise ValueError(f"Expected a 3D channel-first array, got shape {array.shape}.")
    return torch.from_numpy(array).float()


def read_raster(path: str | Path) -> Tuple[np.ndarray, dict]:
    """Read a raster or NumPy file.

    Returns a channel-first array and a metadata dictionary. GeoTIFF metadata is
    returned when rasterio is available; otherwise an empty dictionary is used.
    """

    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if arr.ndim == 2:
            arr = arr[None, ...]
        elif arr.ndim == 3 and arr.shape[-1] <= 8:
            arr = np.moveaxis(arr, -1, 0)
        return arr.astype(np.float32), {}

    try:
        import rasterio

        with rasterio.open(path) as src:
            arr = src.read().astype(np.float32)
            meta = src.meta.copy()
        return arr, meta
    except ImportError as exc:
        raise ImportError(
            "rasterio is required to read GeoTIFF files. Install it with `pip install rasterio`."
        ) from exc


def read_sentinel1_input(path: str | Path, cfg: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Read a two-band Sentinel-1 chip and return a 3-channel LightFloodNet input."""

    arr, _ = read_raster(path)
    if arr.ndim != 3 or arr.shape[0] < 2:
        raise ValueError(
            f"Expected at least two SAR bands (VV and VH) in {path}, got shape {arr.shape}."
        )
    vv_db, vh_db = arr[0], arr[1]
    return make_three_channel_input(vv_db, vh_db, cfg)
