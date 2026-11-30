# MyGardenBird v2.0 — 16 kHz, 15 species

Benchmarks on the current dataset release
([v2.0](https://doi.org/10.5281/zenodo.24217498), DOI 10.5281/zenodo.24217498):
15 species, 8,655 clips, CC BY-NC-ND and CC BY-SA sources excluded throughout,
source-disjoint 80:10:10 MIP split (`metadata16khz/splits_mip_80_10_10.csv`;
grouped by source recording only -- the site-disjoint partition is
`splits_mip_80_10_10_sitegrouped.csv`), class sizes 432–600 (not uniform —
11/15 classes reach 600; 4 fall short for lack of further usable regional
recordings).

Full 3-seed (42, 100, 786) × 3-augmentation sweep, mel spectrogram
features, 866 test clips — 45/45 runs complete (includes VGG16, added
after the original 36-run sweep using the same source-grouped split).

## Results

Mean ± std test accuracy over 3 seeds:

| Model | Params | No Aug | SpecAugment | Mixup α=0.2 (best) | Acc/Param (%/M) |
|---|---:|---:|---:|---:|---:|
| MynaNet v1 (INT8 TFLite) | 328.8K | 89.49% ± 1.00% | 90.45% ± 0.92% | **91.19% ± 1.20%** | **277.3** |
| MobileNetV3-Small | 1.24M | 85.18% ± 0.80% | 87.99% ± 0.62% | **88.53% ± 0.76%** | 71.4 |
| EfficientNet-B0 | 4.38M | 90.38% ± 0.43% | 90.92% ± 0.42% | **91.72% ± 0.29%** | 20.9 |
| VGG16 | 14.85M | 85.68% ± 0.87% | 85.03% ± 2.01% | **90.99% ± 0.68%** | 6.1 |
| ResNet-50 | 24.12M | 86.57% ± 0.76% | 87.30% ± 2.01% | **90.72% ± 0.89%** | 3.8 |

VGG16's seed 42 cell comes from the split-ablation sweep's source-grouped
split (see [`split_ablation_v2_16khz.md`](split_ablation_v2_16khz.md)),
which uses the same split CSV as this sweep; seeds 100/786 were run
afterward to complete 3-seed coverage. Acc/Param uses the Mixup α=0.2
column.

![Accuracy vs params](accuracy_vs_params_full_sweep.svg)

- **Mixup α=0.2 is the best augmentation for every model** — consistent
  with the pattern seen in the superseded editions.
- **EfficientNet-B0** is the strongest of the four architectures, but only
  by **0.53 pp** over MynaNet v1.
- **MynaNet v1**, a from-scratch depthwise-separable CNN designed for
  Cortex-M7 deployment, needs only 328.8K params (13× fewer than
  MobileNetV3-Small, 73× fewer than ResNet-50) yet beats both of them
  and sits within 0.53 pp of EfficientNet-B0 — the best accuracy-per-parameter
  trade-off of the four.
- The three hardest classes across every model are **Pied Fantail**,
  **Common Myna**, and **Ornate Sunbird**, which also have the smallest
  sample counts or the fewest unique source recordings (see per-class
  `support` in each model's classification report) — consistent with the
  BirdNET zero-shot pass flagging many of the same species for review
  (see `../birdnet_results/flagged_for_manual_review.csv`).
- **BirdNET assigns many Scarlet-backed Flowerpecker clips to Ornate Sunbird,
  but at very low confidence** (124/600 Flowerpecker clips called Sunbird,
  vs. 5/600 the other way). On those clips the median score is 0.0025 for
  the Sunbird label and 0.0006 for the Flowerpecker label, and 97% have a
  maximum score below 0.05, so the assignment is a low-confidence argmax
  rather than evidence of acoustic confusion or mislabelling. Dataset-wide,
  19.9% of clips score below 0.05 and accuracy on the rest is 99.2%. This
  is a limit of the external validator on this class, as described in the
  dataset paper's Technical Validation.

## Per-model classification reports

Each (model, augmentation, seed) triple has its own results directory;
best-augmentation (mixup0.2), seed 42 examples:

- `../results_v2_16k_mobilenetv3s_mixup0.2_seed42_linux/mobilenetv3s_mel_pretrained_mixup0.2_seed42/classification_report.txt`
- `../results_v2_16k_efficientnetb0_mixup0.2_seed42_linux/efficientnetb0_mel_pretrained_mixup0.2_seed42/classification_report.txt`
- `../results_v2_16k_resnet50_mixup0.2_seed42_linux/resnet50_mel_pretrained_mixup0.2_seed42/classification_report.txt`
- `../results_linux/v1_dscnn_se_res_att_wide_mels80_drop05_rand42_warm50_mixup0.2_split80:10:10_linux/classification_report_{fp32,int8}.txt`

Swap `seed42` for `seed100`/`seed786` and `mixup0.2` for `noaug`/`specaug`
(MynaNet: `_specaugment`) to find any of the other 36 runs.

## Reproduction

```bash
# CNN backbones (Stage 9)
python pipeline/Stage9_train_mygardenbird_multifeature.py \
    --model {mobilenetv3s,efficientnetb0,resnet50,vgg16} --feature mel --mixup 0.2 --seed 42 \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2/metadata16khz/splits_mip_80_10_10.csv \
    --dataset_root /Volumes/Evo/MYGARDENBIRD_v2/mygardenbird16khz

# MynaNet v1
python mynanet_v1.py \
    --splits_csv /Volumes/Evo/MYGARDENBIRD_v2/metadata16khz/splits_mip_80_10_10.csv \
    --flat_dir /Volumes/Evo/MYGARDENBIRD_v2/mygardenbird16khz \
    --mixup 0.2 --random_seed 42
```
