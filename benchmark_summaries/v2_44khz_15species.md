# MyGardenBird v2.0 — 44.1 kHz, 15 species

Benchmarks on the 44.1 kHz subset of the current dataset release
([v2.0](https://doi.org/10.5281/zenodo.24217498)): 15 species, 8,290 clips,
source-disjoint 80:10:10 MIP split (`metadata44khz/splits_mip_80_10_10.csv`),
mel spectrogram features at the native 44.1 kHz rate (CNNs; MynaNet resamples
to 16 kHz, see below), 829 test clips.

Same protocol as the 16 kHz sweep
([`v2_16khz_15species.md`](v2_16khz_15species.md)): 3 seeds (42, 100, 786)
× 3 augmentations, ImageNet-pretrained, GPU.

**Status:** complete — 54/54 runs (4 CNNs × 9 at true 44.1 kHz, plus MynaNet
1o + 1q-16mel × 9). The CNNs were rerun after the correction below.

## Correction (2026-12-06): earlier CNN numbers were not 44.1 kHz

An earlier version of this page reported CNN results for this dataset as
44.1 kHz. They were not: Stage 9's sample-rate auto-detection only looked for
`*.wav` directly under `--dataset_root`, but the clips live in per-species
subfolders, so it silently fell back to its 16 kHz default and resampled every
clip to 16 kHz. Those numbers measured the 44.1 kHz edition's clips at 16 kHz
processing, not 44.1 kHz features, and have been withdrawn. The detection is
fixed, and the rerun passes `--sample_rate 44100` explicitly
(`run_v2fresh_gpu_44khz_true_mainsweep.sh`).

## CNN results (true 44.1 kHz)

Test accuracy, mean ± std over 3 seeds (42, 100, 786), 829 test clips:

| Model | Params | No Aug | SpecAugment | Mixup α=0.2 |
|---|---:|---:|---:|---:|
| MobileNetV3-Small | 1.24M | 79.29% ± 0.21% | 84.52% ± 0.79% | **85.08% ± 0.15%** |
| EfficientNet-B0 | 4.38M | 90.99% ± 0.06% | 91.23% ± 1.78% | **93.97% ± 0.26%** |
| ResNet-50 | 24.12M | 90.55% ± 1.08% | 89.14% ± 0.97% | **91.11% ± 0.86%** |
| VGG16 | 14.85M | 83.07% ± 0.41% | 85.89% ± 1.35% | **89.99% ± 0.74%** |

Per-run results: `../results_v2_44k_<model>_<aug>_seed<N>_linux/`.

### Δ accuracy, 44.1 kHz − 16 kHz

Difference in mean test accuracy (percentage points), 44.1 kHz table above
minus the 16 kHz table in [`v2_16khz_15species.md`](v2_16khz_15species.md):

| Model | No Aug | SpecAugment | Mixup α=0.2 |
|---|---:|---:|---:|
| MobileNetV3-Small | −5.89 | −3.47 | −3.45 |
| EfficientNet-B0 | +0.61 | +0.31 | +2.25 |
| ResNet-50 | +3.98 | +1.84 | +0.39 |
| VGG16 | −2.61 | +0.86 | −1.00 |

## MynaNet (from-scratch, INT8)

INT8 TFLite test accuracy, mean ± std over 3 seeds (42, 100, 786), 829 test clips:

| Variant | No Aug | SpecAugment | Mixup α=0.2 |
|---|---:|---:|---:|
| 1o (64 mels, global norm) | 89.75% ± 0.62% | 89.83% ± 1.01% | **90.91% ± 0.74%** |
| 1q-16mel (16 mels, DrongoNet norm) | 89.95% ± 0.84% | 89.51% ± 0.86% | **91.15% ± 0.32%** |

- Mixup is best for both variants. The 16-mel variant (sized to fit Cortex-M)
  matches the 64-mel one, within seed noise.
- Caveat: `pipeline/Stage9c_mynanet.py` resamples the 44.1 kHz clips to
  16 kHz internally, so the MynaNet numbers are on the 44.1 kHz edition's
  clips and split, not on 44.1 kHz features.
- Results are in `../results_mygardenbird_1_linux/1o_mbv3_matchbox_15sp_*_split80:10:10_linux/`
  (`classification_report_int8.txt`). These dir names carry no sample rate,
  so a 16 kHz run of the same config would overwrite them.

Reproduce with `run_v2fresh_gpu_44khz_mynanet.sh`.

## Reproduction

```bash
python pipeline/Stage9_train_mygardenbird_multifeature.py \
    --model efficientnetb0 --feature mel --mixup 0.2 --seed 42 --use_pretrained \
    --sample_rate 44100 \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2/metadata44khz/splits_mip_80_10_10.csv \
    --dataset_root /Volumes/Evo/MYGARDENBIRD_v2/mygardenbird44khz
```
