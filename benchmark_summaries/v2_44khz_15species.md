# MyGardenBird v2.0 — 44.1 kHz, 15 species (in progress)

Benchmarks on the 44.1 kHz subset of the current dataset release
([v2.0](https://doi.org/10.5281/zenodo.24217498)): 15 species, 8,290 clips,
source-disjoint 80:10:10 MIP split (`metadata44khz/splits_mip_80_10_10.csv`),
mel spectrogram features at the native 44.1 kHz rate, 829 test clips.

Same protocol as the 16 kHz sweep
([`v2_16khz_15species.md`](v2_16khz_15species.md)): 3 seeds (42, 100, 786)
× 3 augmentations, ImageNet-pretrained, GPU.

**Status:** MobileNetV3-Small, EfficientNet-B0 and ResNet-50 (27 runs)
and MynaNet 1o + 1q-16mel (18 runs) complete; VGG16 running on CPU (1/9 done).

## Results

![Accuracy vs params (44.1 kHz)](accuracy_vs_params_44khz.svg)

Mean ± std test accuracy over 3 seeds:

| Model | Params | No Aug | SpecAugment | Mixup α=0.2 |
|---|---:|---:|---:|---:|
| MobileNetV3-Small | 1.24M | 85.28% ± 0.78% | **89.95% ± 0.60%** | 89.14% ± 0.69% |
| EfficientNet-B0 | 4.38M | 91.15% ± 1.34% | 92.28% ± 1.11% | **93.33% ± 0.83%** |
| ResNet-50 | 24.12M | 89.79% ± 0.44% | 89.71% ± 0.35% | **91.76% ± 0.60%** |
| VGG16 | 14.85M | *running (CPU)* | *pending* | *pending* |

Compared with 16 kHz (best augmentation per model):

| Model | 16 kHz | 44.1 kHz | Δ |
|---|---:|---:|---:|
| MobileNetV3-Small | 88.53% (Mixup) | 89.95% (SpecAugment) | +1.42 pp |
| EfficientNet-B0 | 91.72% (Mixup) | 93.33% (Mixup) | +1.61 pp |
| ResNet-50 | 90.72% (Mixup) | 91.76% (Mixup) | +1.04 pp |

- All three finished models score higher at 44.1 kHz than at 16 kHz, by
  1.0–1.6 pp. The two editions differ in clip count (8,290 vs 8,655) and test
  set (829 vs 866 clips), so this is not a controlled sample-rate ablation.
- For MobileNetV3-Small, SpecAugment edges out Mixup at 44.1 kHz; at 16 kHz
  Mixup was best for every model.

Per-run results: `../results_v2_44k_<model>_<aug>_seed<N>_linux/`.

## MynaNet (from-scratch, INT8)

INT8 TFLite test accuracy, mean ± std over 3 seeds (42, 100, 786), 829 test clips:

| Variant | No Aug | SpecAugment | Mixup α=0.2 |
|---|---:|---:|---:|
| 1o (64 mels, global norm) | 89.75% ± 0.62% | 89.83% ± 1.01% | **90.91% ± 0.74%** |
| 1q-16mel (16 mels, DrongoNet norm) | 89.95% ± 0.84% | 89.51% ± 0.86% | **91.15% ± 0.32%** |

- Mixup is best for both variants. The 16-mel variant (sized to fit Cortex-M)
  matches the 64-mel one, within seed noise.
- Best MynaNet (91.15%) falls between MobileNetV3-Small and EfficientNet-B0.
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
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2/metadata44khz/splits_mip_80_10_10.csv \
    --dataset_root /Volumes/Evo/MYGARDENBIRD_v2/mygardenbird44khz
```
