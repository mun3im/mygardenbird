# Benchmark Summaries

Pretrained-CNN and from-scratch-CNN benchmarks for the MyGardenBird v2.0
16 kHz dataset (15 species, DOI
[10.5281/zenodo.24217498](https://doi.org/10.5281/zenodo.24217498)).

| Summary | Dataset | Species | Models | Experiments |
|---|---|---|---|---|
| [`v2_16khz_15species.md`](v2_16khz_15species.md) | MyGardenBird v2.0 | 15 | EfficientNet-B0, ResNet-50, MobileNetV3-Small, MynaNet v1 | 36/36 (full 3-seed × 3-augmentation sweep complete) |
| [`v2_44khz_15species.md`](v2_44khz_15species.md) | MyGardenBird v2.0 (44.1 kHz) | 15 | EfficientNet-B0, MobileNetV3-Small, ResNet-50, MynaNet 1o/1q-16mel (VGG16 pending) | 46/54 (VGG16 in progress on CPU) |
| [`split_ablation_v2_16khz.md`](split_ablation_v2_16khz.md) | MyGardenBird v2.0 | 15 | EfficientNet-B0, ResNet-50, MobileNetV3-Small, VGG16 | 36/36 (4 models × 3 augmentations × 3 split strategies, seed 42, complete) |

## Accuracy vs. Model Size

Measured params (not literature/architecture tables) vs. test accuracy,
mean ± std over 3 seeds, best augmentation (Mixup α=0.2) per model:

![Accuracy vs params (v2.0)](accuracy_vs_params_full_sweep.svg)

| Model | Params | Test Acc (Mixup α=0.2) | Acc/Param (%/M) |
|---|---:|---:|---:|
| MynaNet v1 (INT8) | 0.33M | 91.19% ± 1.20% | **277.3** |
| MobileNetV3-Small | 1.24M | 88.53% ± 0.76% | 71.4 |
| EfficientNet-B0 | 4.38M | **91.72% ± 0.29%** | 20.9 |
| VGG16 (seed 42 only) | 14.85M | 90.30% | 6.1 |
| ResNet-50 | 24.12M | 90.72% ± 0.89% | 3.8 |

MynaNet v1 — a from-scratch depthwise-separable CNN sized for Cortex-M7
deployment — gets within 0.53 pp of EfficientNet-B0 at 13× fewer params than
MobileNetV3-Small and 73× fewer than ResNet-50, the best accuracy-per-param
trade-off of the four. VGG16 is not part of the 3-seed main sweep — its
number above is seed 42 only, from the split-ablation sweep's source-grouped
split (see below), shown here for size comparison. Full per-augmentation
breakdown and per-class details in
[`v2_16khz_15species.md`](v2_16khz_15species.md).

### 44.1 kHz

Same comparison on the 44.1 kHz edition (VGG16 still running on CPU; its
points show the seeds finished so far). Details in
[`v2_44khz_15species.md`](v2_44khz_15species.md).

![Accuracy vs params (44.1 kHz)](accuracy_vs_params_44khz.svg)

## Split-approach Ablation

Same model/augmentation/seed, only the train/val/test split assignment
changes — quantifying how much a leakage-prone split inflates accuracy,
across all four Stage 9 CNNs including VGG16:

![Split ablation (v2.0, Mixup 0.2)](split_ablation_mixup0.2.svg)

No-partition (clip-level random, leakage-prone) splits inflate accuracy by
**4–14 points** over either grouped split, across all 12 model ×
augmentation cells. Full 36-run matrix and findings in
[`split_ablation_v2_16khz.md`](split_ablation_v2_16khz.md).

## Regenerating the Plots

```bash
cd benchmark_summaries
python3 accuracy_vs_params_full_sweep_figure.py
python3 split_ablation_figure.py
python3 accuracy_vs_params_44khz_figure.py
```

## Regenerating the Underlying Data

Each CNN row is one run of
[`pipeline/Stage9_train_mygardenbird_multifeature.py`](../pipeline/Stage9_train_mygardenbird_multifeature.py),
which trains a single (model, augmentation, seed) configuration end-to-end and
writes `results.json` + `classification_report.txt` + `confusion_matrix.png`
+ `training_curves.png` to `--output_dir`. For example, to reproduce the
EfficientNet-B0 + Mixup α=0.2, seed 42 run:

```bash
python3 pipeline/Stage9_train_mygardenbird_multifeature.py \
    --model efficientnetb0 \
    --feature mel \
    --splits_csv metadata16khz/splits_mip_80_10_10.csv \
    --dataset_root /path/to/mygardenbird16khz \
    --mixup 0.2 \
    --seed 42 \
    --output_dir ./results_v2_16k_efficientnetb0
```

`--model` accepts `mobilenetv3s`, `resnet50`, `efficientnetb0`; omit
`--mixup` for the no-augmentation runs or pass `--specaug` for SpecAugment.
The full 36-run sweep (4 models × 3 augmentations × 3 seeds — MynaNet v1
via `mynanet_v1.py` with `--specaugment`/`--mixup`, the other three via
Stage9) is driven by a shell loop over those cells.

Note that the splits file referenced above ships with the dataset deposit
rather than with this repository; see the deposit's `metadata16khz/`.
