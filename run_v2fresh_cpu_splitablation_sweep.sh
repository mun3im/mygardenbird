#!/bin/bash
# ============================================================================
# v2.0-fresh (Zenodo) 16kHz, 15-species -- split-approach ablation sweep
# 4 models x 3 augmentations x seed 42, x 3 splitting approaches = 36 runs
# GPU (tf215_gpu env). Idempotent: skips any run whose results.json
# already exists, so this script can be re-launched after any interruption
# to resume exactly where it left off. See CLAUDE.md "Resuming interrupted
# training sweeps" for the checkpoint file this reads/writes.
# ============================================================================
set -uo pipefail

PY=~/miniconda3/envs/tf215_gpu/bin/python
REPO_DIR="$HOME/Dropbox/Conda/MyGardenBird"
DATASET_ROOT="/Volumes/Evo/MYGARDENBIRD_v2/mygardenbird16khz"
META_DIR="/Volumes/Evo/MYGARDENBIRD_v2/metadata16khz"
OUT_ROOT="$REPO_DIR/results_v2fresh_16k_cpu_splitablation"
PROGRESS="$REPO_DIR/SPLITABLATION_PROGRESS.txt"

cd "$REPO_DIR" || exit 1

declare -A SPLIT_CSV=(
  [filename]="$META_DIR/splits_mip_80_10_10.csv"
  [site]="$META_DIR/splits_mip_80_10_10_sitegrouped.csv"
  [baseline]="$META_DIR/splits_baseline_nogroup_80_10_10.csv"
)

MODELS=(mobilenetv3s resnet50 efficientnetb0 vgg16)
SEED=42

run_one() {
    local split_name="$1" model="$2" aug_name="$3"
    shift 3
    local aug_flags=("$@")

    # Stage9 appends "_linux" to --output_dir itself and creates its own
    # <model>_mel_pretrained_<aug>_seed<N> subdir inside it -- pass only the
    # split-level base dir, not the full per-run path, or it double-nests.
    local base_dir="$OUT_ROOT/${split_name}"
    local run_dir="${base_dir}_linux/${model}_mel_pretrained_${aug_name}_seed${SEED}"
    local tag="split=${split_name} model=${model} aug=${aug_name}"

    if [ -f "$run_dir/results.json" ]; then
        echo "[SKIP] $tag -- results.json already present"
        return
    fi

    echo "[RUN]  $tag"
    echo "$(date -Is) START $tag" >> "$PROGRESS"

    "$PY" pipeline/Stage9_train_mygardenbird_multifeature.py \
        --model "$model" \
        --feature mel \
        --splits_csv "${SPLIT_CSV[$split_name]}" \
        --dataset_root "$DATASET_ROOT" \
        --sample_rate 16000 \
        --seed "$SEED" \
        --use_pretrained \
        --output_dir "$base_dir" \
        "${aug_flags[@]}"
    local rc=$?

    if [ $rc -eq 0 ] && [ -f "$run_dir/results.json" ]; then
        echo "$(date -Is) DONE  $tag" >> "$PROGRESS"
        echo "[DONE] $tag"
    else
        echo "$(date -Is) FAIL  $tag (exit $rc)" >> "$PROGRESS"
        echo "[FAIL] $tag (exit $rc)"
    fi
}

# Priority block: headline split-ablation figure (README) is EfficientNetB0 +
# mixup0.2 across the three splitting approaches (no-partition baseline,
# source/fileid-grouped, site-grouped). Run these three first so the figure
# can be built as soon as possible; everything else below is postponed
# behind this block but still runs automatically afterward (idempotent skip).
for split_name in baseline filename site; do
    run_one "$split_name" efficientnetb0 mixup0.2 --mixup 0.2
done

for split_name in filename site baseline; do
    for model in "${MODELS[@]}"; do
        run_one "$split_name" "$model" noaug
        run_one "$split_name" "$model" specaug --specaug
        run_one "$split_name" "$model" mixup0.2 --mixup 0.2
    done
done

echo "Split-ablation sweep finished (or all remaining runs skipped as already done)."
