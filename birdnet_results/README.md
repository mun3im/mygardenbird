# BirdNET zero-shot validation — MyGardenBird v2.0, all clips

This folder holds Stage 7 (`pipeline/Stage7_eval_birdnet.py`) output for the
MyGardenBird v2.0 release
([10.5281/zenodo.24217498](https://doi.org/10.5281/zenodo.24217498)). BirdNET
v2.4 was run zero-shot on **every clip**, at both sample rates, with no
train/val/test split. The run checks label quality using a validator that
never saw the data. It is not a fine-tuned classifier and is not comparable
to the CNN test-set results in
[`../benchmark_summaries/`](../benchmark_summaries/).

- **16 kHz:** the files at the top level of this folder.
- **44.1 kHz:** the same set of files in [`44khz/`](44khz/).

## Headline results

| Metric | 16 kHz | 44.1 kHz |
|---|---:|---:|
| Clips evaluated | 8,655 | 8,290 |
| Clips per class | 432–600 | 409–591 |
| Restricted accuracy (argmax over the 15 target species) | **95.05%** | **95.75%** |
| Macro one-vs-rest AUC | **0.9881** | **0.9877** |
| Macro F1 | 0.9509 | 0.9585 |
| Unrestricted top-1 accuracy (argmax over all ~6K BirdNET labels) | 71.58% | 76.01% |
| Unrestricted out-of-set rate (top-1 not one of the 15 species) | 27.97% | 23.52% |

The 44.1 kHz edition is a subset of the 16 kHz one, not an upsampling of it.
Per-class precision, recall, F1 and AUC are in each folder's
`classification_report.txt`.

**Restricted vs. unrestricted.** The restricted metrics answer the question
"given these 15 species, does BirdNET agree with our label?" That is the
label-quality check. The unrestricted numbers show how often BirdNET's overall
top label falls outside the target set. That rate is highest for species that
are under-represented in BirdNET's training data. At 16 kHz these are
Scarlet-backed Flowerpecker (89%), Pied Fantail (58%) and Common Iora (52%).
At 44.1 kHz they are Scarlet-backed Flowerpecker (70%), Common Myna (50%) and
Common Iora (49%). This is a limit of the validator, not evidence of
mislabelling.

## Confusion matrices

| 16 kHz | 44.1 kHz |
|---|---|
| ![16 kHz confusion matrix](confusion_matrix.png) | ![44.1 kHz confusion matrix](44khz/confusion_matrix.png) |

Rows are ground truth and columns are BirdNET's restricted prediction.

## Ornate Sunbird / Scarlet-backed Flowerpecker

This pair is the largest off-diagonal cell at both sample rates, and the
confusion runs almost entirely in one direction:

| | 16 kHz | 44.1 kHz |
|---|---:|---:|
| Flowerpecker clips assigned to Sunbird | 124 / 600 | 78 / 589 |
| Sunbird clips assigned to Flowerpecker | 5 / 600 | 4 / 567 |
| Median Sunbird score on the Flowerpecker→Sunbird clips | 0.0025 | 0.0062 |
| Median Flowerpecker score on the same clips | 0.0006 | 0.0016 |
| Share of those clips with max target-species score < 0.05 | 97% | 89% |

BirdNET's scores on these clips are very low. It finds almost no evidence for
either species, and the Sunbird label wins the argmax by a tiny margin. This
is a **low-confidence argmax**, not evidence of acoustic confusion or
mislabelling. Across the whole dataset, 19.9% of 16 kHz clips (16.0% at
44.1 kHz) score below 0.05. Restricted accuracy on the remaining clips is
99.2% at both sample rates. The dataset paper's Technical Validation section
explains it in the same way.

## Files

Each sample rate has the same files. Row counts are 16 kHz / 44.1 kHz.

| File | Rows | Contents |
|---|---:|---|
| `results.json` | — | Accuracy, macro and per-class AUC, and unrestricted top-1 / out-of-set rates (overall and per class) |
| `classification_report.txt` | — | Human-readable per-class precision / recall / F1 / AUC |
| `confusion_matrix.png` | — | 15×15 restricted confusion matrix |
| `per_clip_results.csv` | 8,655 / 8,290 | One row per clip (see columns below) |
| `flagged_for_manual_review.csv` | 428 / 352 | Every clip where the restricted prediction ≠ ground truth, with `source_id`, Xeno-Canto URL and BirdNET's unrestricted top-1 label. Sorted by (ground truth, prediction, −confidence) for re-review |
| `sunbird_flowerpecker_confusion_clips.csv` | 124 / 78 | The Flowerpecker→Sunbird clips: `source_id`, Xeno-Canto URL, both species' scores and Stage 6 QC metrics (SNR, RMS, clipping, silence) |
| `sunbird_flowerpecker_confusion_sources.csv` | 43 / 21 | The same clips grouped by source recording: count, country and Xeno-Canto quality grade |

### `per_clip_results.csv` columns

| Column | Meaning |
|---|---|
| `filepath` | Clip path at evaluation time (`.../<species>/xc<source_id>_<onset_ms>.wav`) |
| `ground_truth` | Dataset label |
| `predicted` | Argmax over the 15 target-species scores |
| `correct` | `1` if `predicted == ground_truth` |
| `max_conf` | Score of `predicted` |
| `unrestricted_top1`, `unrestricted_top1_conf` | BirdNET's top label over all classes (`Scientific name_Common name`) and its score |
| `top1_in_target_set` | `1` if the unrestricted top-1 is one of the 15 species |
| `top1_matches_truth` | `1` if the unrestricted top-1 equals the ground truth |
| `score_<Species>` | Sigmoid score for each of the 15 target species |

Scores are BirdNET's per-class sigmoid outputs for the clip's single 3-second
window. They are independent per class, so they do not sum to 1.

## Reproduction

```bash
pip install birdnet_analyzer && python -m birdnet_analyzer.download_models

for rate in 16 44; do
  python pipeline/Stage7_eval_birdnet.py \
      --audio_dir /Volumes/Evo/MYGARDENBIRD_v2/mygardenbird${rate}khz \
      --output_dir birdnet_results/v2_${rate}khz_run \
      --export_audit_queue
done
```

Leaving out `--splits_csv` evaluates all clips. The location prior defaults
to Kuala Lumpur (`--lat 3.139 --lon 101.687`). Bootstrap confidence
intervals come from `pipeline/Stage7b_bootstrap_birdnet_ci.py`.
