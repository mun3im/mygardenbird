#!/bin/bash
# ============================================================================
# v2.0-fresh (Zenodo) 16kHz, 15-species -- split-ratio ablation
# EfficientNetB0 + Mixup 0.2, seed 42 only, on the 75:10:15 and 70:15:15
# ratios x all 3 partitioning methods (source-grouped/filename, site-grouped,
# no-partition/baseline) -- 6 runs total. GPU (tf215_gpu env). Idempotent:
# skips any run whose results.json already exists.
# ============================================================================
set -uo pipefail

PY=~/miniconda3/envs/tf215_gpu/bin/python
REPO_DIR="$HOME/Dropbox/Conda/MyGardenBird"
DATASET_ROOT="/Volumes/Evo/MYGARDENBIRD_v2/mygardenbird16khz"
META_DIR="/Volumes/Evo/MYGARDENBIRD_v2/metadata16khz"
OUT_ROOT="$REPO_DIR/results_v2fresh_16k_gpu_ratioablation"
PROGRESS="$REPO_DIR/RATIOABLATION_PROGRESS.txt"

cd "$REPO_DIR" || exit 1

SEED=42
MODEL=efficientnetb0

declare -A SPLIT_CSV=(
  [75_10_15_filename]="$META_DIR/splits_mip_75_10_15.csv"
  [75_10_15_site]="$META_DIR/splits_mip_75_10_15_sitegrouped.csv"
  [75_10_15_baseline]="$META_DIR/splits_baseline_nogroup_75_10_15.csv"
  [70_15_15_filename]="$META_DIR/splits_mip_70_15_15.csv"
  [70_15_15_site]="$META_DIR/splits_mip_70_15_15_sitegrouped.csv"
  [70_15_15_baseline]="$META_DIR/splits_baseline_nogroup_70_15_15.csv"
)

declare -A OUT_DIR=(
  [75_10_15_filename]="75_10_15"
  [75_10_15_site]="75_10_15_site"
  [75_10_15_baseline]="75_10_15_baseline"
  [70_15_15_filename]="70_15_15"
  [70_15_15_site]="70_15_15_site"
  [70_15_15_baseline]="70_15_15_baseline"
)

for key in 75_10_15_filename 75_10_15_site 75_10_15_baseline \
           70_15_15_filename 70_15_15_site 70_15_15_baseline; do
    csv="${SPLIT_CSV[$key]}"
    base_dir="$OUT_ROOT/${OUT_DIR[$key]}"
    run_dir="${base_dir}_linux/${MODEL}_mel_pretrained_mixup0.2_seed${SEED}"
    tag="split=${key} model=${MODEL} aug=mixup0.2"

    if [ -f "$run_dir/results.json" ]; then
        echo "[SKIP] $tag -- results.json already present"
        continue
    fi
    if [ ! -f "$csv" ]; then
        echo "[WAIT] $tag -- $csv not generated yet"
        continue
    fi

    echo "[RUN]  $tag"
    echo "$(date -Is) START $tag" >> "$PROGRESS"

    "$PY" pipeline/Stage9_train_mygardenbird_multifeature.py \
        --model "$MODEL" \
        --feature mel \
        --splits_csv "$csv" \
        --dataset_root "$DATASET_ROOT" \
        --sample_rate 16000 \
        --seed "$SEED" \
        --use_pretrained \
        --output_dir "$base_dir" \
        --mixup 0.2
    rc=$?

    if [ $rc -eq 0 ] && [ -f "$run_dir/results.json" ]; then
        echo "$(date -Is) DONE  $tag" >> "$PROGRESS"
        echo "[DONE] $tag"
    else
        echo "$(date -Is) FAIL  $tag (exit $rc)" >> "$PROGRESS"
        echo "[FAIL] $tag (exit $rc)"
    fi
done

echo "Ratio-ablation sweep finished (or all remaining runs skipped/waiting)."
