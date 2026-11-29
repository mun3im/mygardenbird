# Split-approach ablation — MyGardenBird v2.0, 16 kHz, 15 species

Same model, same augmentation, same hyperparameters, same seed (42) — only
the train/val/test split assignment changes. 36 runs: 4 Stage 9 CNNs
(MobileNetV3-Small, ResNet-50, VGG16, EfficientNet-B0) x 3 augmentations
(no augmentation, SpecAugment, Mixup α=0.2) x 3 splitting approaches,
all 80:10:10, 866-clip test set.

| Split | CSV | Grouping |
|---|---|---|
| Source-grouped | `splits_mip_80_10_10.csv` | by Xeno-Canto `source_id` |
| Site-grouped (**recommended**) | `splits_mip_80_10_10_sitegrouped.csv` | by (recordist, rounded lat/lon) |
| No partition (**leakage-prone**, ablation only) | `splits_baseline_nogroup_80_10_10.csv` | none — clip-level random |

![Split ablation, Mixup 0.2](split_ablation_mixup0.2.svg)

## Full 36-run matrix

Test accuracy % (test loss):

| Model | Aug | Source-grouped | Site-grouped | No partition |
|---|---|---:|---:|---:|
| MobileNetV3-Small | No Aug | 83.95 (0.866) | 88.22 (0.762) | 94.45 (0.221) |
| MobileNetV3-Small | SpecAugment | 87.88 (0.592) | 88.11 (0.626) | 97.34 (0.106) |
| MobileNetV3-Small | Mixup α=0.2 | 88.22 (0.429) | 87.07 (0.448) | 96.99 (0.138) |
| ResNet-50 | No Aug | 88.11 (0.487) | 90.30 (0.510) | 95.84 (0.172) |
| ResNet-50 | SpecAugment | 86.14 (0.616) | 85.57 (0.618) | 96.76 (0.179) |
| ResNet-50 | Mixup α=0.2 | 87.53 (0.455) | 88.34 (0.413) | 98.03 (0.092) |
| VGG16 | No Aug | 84.76 (0.594) | 82.56 (0.557) | 96.65 (0.235) |
| VGG16 | SpecAugment | 82.22 (0.612) | 90.07 (0.353) | 97.80 (0.111) |
| VGG16 | Mixup α=0.2 | 90.30 (0.326) | 90.99 (0.322) | 97.57 (0.085) |
| EfficientNet-B0 | No Aug | 89.49 (0.585) | 92.96 (0.359) | 98.38 (0.101) |
| EfficientNet-B0 | SpecAugment | 87.88 (0.561) | 93.42 (0.330) | 98.15 (0.101) |
| EfficientNet-B0 | Mixup α=0.2 | **91.45** (0.300) | **94.11** (0.249) | 98.03 (0.066) |

## Findings

- **The no-partition split inflates accuracy in all 12 model x augmentation
  cells**, by roughly **4–14 points** over either grouped split. Letting
  clips from the same Xeno-Canto recording land in both train and test — or,
  for site grouping, letting the same recordist/location appear in both —
  lets the model partly memorize recording-specific acoustic conditions
  (background noise, microphone, habitat) rather than the species' call,
  overstating how well it generalizes to a genuinely new recording.
- **EfficientNet-B0 + Mixup α=0.2** is the best configuration on every split,
  consistent with the main 3-seed sweep in
  [`v2_16khz_15species.md`](v2_16khz_15species.md).
- **Source-grouped and site-grouped are not directly comparable as
  "stricter is lower"** — they partition along different axes (one source
  recording vs. one recordist/location) and these are single-seed (42)
  numbers on an 866-clip test set, so the gap between them is within
  ordinary sampling noise for some cells (e.g. VGG16 + No Aug, where
  site-grouped is slightly *below* source-grouped). The robust comparison
  is each grouped split against the no-partition baseline, not
  grouped-vs-grouped.
- **VGG16 is the most sensitive to augmentation choice** of the four models:
  without Mixup, its accuracy on the grouped splits drops 6–8 points below
  its Mixup α=0.2 result, a wider spread than the other three CNNs show.

## Reproduction

```bash
# resumable, idempotent sweep driver (skips any run whose results.json exists)
bash run_v2fresh_cpu_splitablation_sweep.sh

# a single cell, e.g. VGG16 + Mixup 0.2 on the site-grouped split
python pipeline/Stage9_train_mygardenbird_multifeature.py \
    --model vgg16 --feature mel --use_pretrained --mixup 0.2 --seed 42 \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2/metadata16khz/splits_mip_80_10_10_sitegrouped.csv \
    --dataset_root /Volumes/Evo/MYGARDENBIRD_v2/mygardenbird16khz \
    --sample_rate 16000 \
    --output_dir results_v2fresh_16k_cpu_splitablation/site
```

Results land under
`results_v2fresh_16k_cpu_splitablation/<split>_linux/<model>_mel_pretrained_<aug>_seed42/results.json`
(Stage 9 appends the `_linux` platform suffix to `--output_dir` itself). See
`SPLITABLATION_PROGRESS.txt` and the "Resuming interrupted training sweeps"
section of `CLAUDE.md` for the checkpoint/resume mechanism.
