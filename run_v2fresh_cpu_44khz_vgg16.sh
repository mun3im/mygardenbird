#!/bin/bash
# ============================================================================
# v2.0-fresh (Zenodo) 44kHz, 15-species -- VGG16 only, CPU
# Split off from run_v2fresh_gpu_44khz_mainsweep.sh so the GPU stays free
# for the MynaNet ablation (1o + 1q-16mel) instead of waiting on VGG16.
# 3 seeds (42, 100, 786) x 3 augmentations (noaug, specaug, mixup0.2) = 9
# runs, CPU-only (--force_cpu). Same output-dir convention as the GPU
# sweep, so it slots into the same results_v2_44k_vgg16_*_linux rows.
# Idempotent: skips any run whose results.json exists.
# ============================================================================
set -uo pipefail

PY=~/miniconda3/envs/tf215_gpu/bin/python
REPO_DIR="$HOME/Dropbox/Conda/MyGardenBird"
DATASET_ROOT="/Volumes/Evo/MYGARDENBIRD_v2/mygardenbird44khz"
SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD_v2/metadata44khz/splits_mip_80_10_10.csv"
PROGRESS="$REPO_DIR/VGG16_44K_CPU_PROGRESS.txt"

cd "$REPO_DIR" || exit 1

MODEL=vgg16

run_one() {
    local aug_name="$1" seed="$2"
    shift 2
    local aug_flags=("$@")

    local base_dir="$REPO_DIR/results_v2_44k_${MODEL}_${aug_name}_seed${seed}"
    local run_dir="${base_dir}_linux/${MODEL}_mel_pretrained_${aug_name}_seed${seed}"
    local tag="model=${MODEL} aug=${aug_name} seed=${seed}"

    if [ -f "$run_dir/results.json" ]; then
        echo "[SKIP] $tag -- results.json already present"
        return
    fi

    echo "[RUN]  $tag"
    echo "$(date -Is) START $tag" >> "$PROGRESS"

    "$PY" pipeline/Stage9_train_mygardenbird_multifeature.py \
        --model "$MODEL" \
        --feature mel \
        --splits_csv "$SPLITS_CSV" \
        --dataset_root "$DATASET_ROOT" \
        --seed "$seed" \
        --use_pretrained \
        --force_cpu \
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

for seed in 42 100 786; do
    run_one noaug "$seed"
    run_one specaug "$seed" --specaug
    run_one mixup0.2 "$seed" --mixup 0.2
done

echo "VGG16 44kHz CPU sweep finished (or all remaining runs skipped as already done)."
