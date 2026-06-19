# LightFloodNet

**LightFloodNet** is a lightweight CBAM-guided encoder-decoder architecture with depthwise separable convolutions for Sentinel-1 SAR flood extent mapping. It is designed for resource-conscious flood segmentation workflows while maintaining U-Net-level segmentation performance on the Sen1Floods11 geographic test split.

This repository contains a clean Python implementation, inference/evaluation/training scripts, and the provided best model checkpoint.

## Main results reported in the article

| Model | Params | File size | GFLOPs | Inference / chip | Peak GPU memory |
|---|---:|---:|---:|---:|---:|
| Standard U-Net | 7.76 M | 29.6 MB | 61.1 | 42 ms | 3.8 GB |
| LightFloodNet | 1.57 M | 5.98 MB | 2.1 | 18 ms | 1.1 GB |
| Ratio (U-Net / LightFloodNet) | 4.9× | 4.9× | 29× | 2.3× | 3.5× |

On the Sen1Floods11 geographically unseen test regions, the article reports the following LightFloodNet test performance:

| Method | IoU | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| LightFloodNet + TTA | 0.5399 | 0.6736 | 0.7554 | 0.6993 |

## Repository structure

```text
LightFloodNet/
├── configs/
│   └── lightfloodnet.yaml
├── examples/
│   └── data_layout.md
├── lightfloodnet/
│   ├── __init__.py
│   ├── dataset.py
│   ├── losses.py
│   ├── metrics.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── tta.py
│   └── utils.py
├── scripts/
│   ├── check_checkpoint.py
│   ├── evaluate.py
│   ├── infer.py
│   └── train.py
├── weights/
│   └── lightfloodnet_best.pth
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/your-username/LightFloodNet.git
cd LightFloodNet
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For CUDA-enabled inference/training, install the PyTorch build that matches your CUDA version from the official PyTorch instructions.

## Check the checkpoint

```bash
python scripts/check_checkpoint.py --weights weights/lightfloodnet_best.pth
```

Expected output includes approximately **1.57 M** trainable parameters and an output tensor of shape `[1, 2, 512, 512]` for a `[1, 3, 512, 512]` input.

## Data

The model was developed for the public Sen1Floods11 benchmark. Download the dataset from the official Cloud to Street repository:

```text
https://github.com/cloudtostreet/Sen1Floods11
```

Recommended local layout and CSV requirements are described in [`examples/data_layout.md`](examples/data_layout.md).

## Inference on a single Sentinel-1 chip

```bash
python scripts/infer.py \
  --input data/Sen1Floods11/path/to/USA_170264_S1Hand.tif \
  --weights weights/lightfloodnet_best.pth \
  --output outputs/USA_170264_prediction.tif
```

Disable test-time augmentation if needed:

```bash
python scripts/infer.py \
  --input data/Sen1Floods11/path/to/USA_170264_S1Hand.tif \
  --weights weights/lightfloodnet_best.pth \
  --output outputs/USA_170264_prediction.tif \
  --no-tta
```

## Evaluation

```bash
python scripts/evaluate.py \
  --data-root data/Sen1Floods11 \
  --csv data/Sen1Floods11/flood_handlabeled_data_test.csv \
  --weights weights/lightfloodnet_best.pth \
  --output outputs/test_metrics.csv
```

The evaluation script reports chip-level IoU, F1, precision, and recall, excluding invalid pixels labelled as `-1`.

## Training

```bash
python scripts/train.py \
  --data-root data/Sen1Floods11 \
  --train-csv data/Sen1Floods11/flood_handlabeled_data_train.csv \
  --val-csv data/Sen1Floods11/flood_handlabeled_data_val.csv \
  --output-dir outputs/train
```

The training script uses:

- AdamW optimizer
- cosine annealing learning-rate schedule
- mixed precision when CUDA is available
- Focal + Tversky loss
- Albumentations geometric/noise augmentation when Albumentations is installed
- early stopping based on validation IoU

## Model input

LightFloodNet expects a three-channel tensor:

1. clipped and min-max scaled VV backscatter;
2. clipped and min-max scaled VH backscatter;
3. a bounded normalised VV/VH contrast feature.

The default preprocessing parameters are configurable:

```bash
--clip-min-db -30.0 --clip-max-db 0.0 --ratio-max 4.0
```

If your original training run used different clipping limits, set them explicitly in the command line or edit `configs/lightfloodnet.yaml`.

## Checkpoint note

The included checkpoint is a raw PyTorch state dictionary compatible with `lightfloodnet.model.LightFloodNet`. It is stored at:

```text
weights/lightfloodnet_best.pth
```

## AI contribution statement

OpenAI GPT-5 was used solely for Python code error checking and debugging. It was not used for study design, data analysis, interpretation of results, or manuscript writing.

## Citation

If you use this repository, please cite the associated article:

```bibtex
@article{kinalioglu2026lightfloodnet,
  title = {LightFloodNet: A Lightweight CBAM-Guided Deep Learning Architecture with Depthwise Separable Convolutions for SAR-Based Flood Extent Mapping},
  author = {Kınalıoğlu, İsmail Hakkı},
  journal = {Turkish Journal of Remote Sensing},
  year = {2026},
  note = {Accepted}
}
```

## License

The code is released under the MIT License. The Sen1Floods11 dataset is distributed separately by Cloud to Street under its own licence. Sentinel-1 imagery is provided through the European Space Agency and the Copernicus Programme.
