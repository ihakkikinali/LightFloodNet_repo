# Expected data layout

The scripts are intentionally flexible, but the following layout is recommended:

```text
data/Sen1Floods11/
├── flood_handlabeled_data_train.csv
├── flood_handlabeled_data_val.csv
├── flood_handlabeled_data_test.csv
└── ... image and label folders from the Sen1Floods11 release ...
```

Each split CSV may contain either:

1. explicit image and mask columns, for example `image_path,mask_path`; or
2. image/chip identifiers using common column names such as `image`, `s1`, `S1`, `filename`, `chip_id`, or `id`.

If no mask column is present, `lightfloodnet.dataset.Sen1Floods11Dataset` attempts to infer the label path using common Sen1Floods11 naming conventions such as:

```text
USA_170264_S1Hand.tif -> USA_170264_LabelHand.tif
S1Hand -> LabelHand
images -> masks
```

If your local Sen1Floods11 copy uses a different folder layout, the most robust solution is to create split CSV files with explicit `image_path` and `mask_path` columns relative to `--data-root`.
