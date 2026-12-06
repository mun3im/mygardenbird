#!/bin/bash
# ============================================================================
# v2.0-fresh (Zenodo) 44kHz, 15-species -- main sweep (CNN backbones only)
# 4 models (mobilenetv3s, efficientnetb0, resnet50, vgg16) x 3 augmentations
# (noaug, specaug, mixup0.2) x 3 seeds (42, 100, 786) = 36 runs, GPU
# (tf215_gpu env), source-grouped 80:10:10 split.
#
# RERUN (2026-12-06): the first 44kHz sweep silently resampled to 16 kHz
# (Stage 9's sample-rate auto-detect only globbed top-level *.wav; clips are
# in species subfolders). This rerun passes --sample_rate 44100 explicitly
# (and the auto-detect is fixed). Old runs archived in
# ~/mygardenbird_results/archive_44k_edition_resampled16k/. VGG16 last.
# Uses the Stage 9 mel cache (~/mygardenbird_cache/stage9_mel).
#
# Idempotent: skips any run whose results.json exists.
# ============================================================================
set -uo pipefail

PY=~/miniconda3/envs/tf215_gpu/bin/python
REPO_DIR="$HOME/Dropbox/Conda/MyGardenBird"
DATASET_ROOT="/Volumes/Evo/MYGARDENBIRD_v2/mygardenbird44khz"
SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD_v2/metadata44khz/splits_mip_80_10_10.csv"
PROGRESS="$REPO_DIR/MAINSWEEP44K_TRUE_PROGRESS.txt"

cd "$REPO_DIR" || exit 1

run_one() {
    local model="$1" aug_name="$2" seed="$3"
    shift 3
    local aug_flags=("$@")

    local base_dir="$REPO_DIR/results_v2_44k_${model}_${aug_name}_seed${seed}"
    local run_dir="${base_dir}_linux/${model}_mel_pretrained_${aug_name}_seed${seed}"
    local tag="model=${model} aug=${aug_name} seed=${seed}"

    if [ -f "$run_dir/results.json" ]; then
        echo "[SKIP] $tag -- results.json already present"
        return
    fi

    echo "[RUN]  $tag"
    echo "$(date -Is) START $tag" >> "$PROGRESS"

    "$PY" pipeline/Stage9_train_mygardenbird_multifeature.py \
        --model "$model" \
        --feature mel \
        --splits_csv "$SPLITS_CSV" \
        --dataset_root "$DATASET_ROOT" \
        --seed "$seed" \
        --use_pretrained \
        --sample_rate 44100 \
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

for model in mobilenetv3s efficientnetb0 resnet50 vgg16; do
    for seed in 42 100 786; do
        run_one "$model" noaug "$seed"
        run_one "$model" specaug "$seed" --specaug
        run_one "$model" mixup0.2 "$seed" --mixup 0.2
    done
done

echo "44kHz main sweep finished (or all remaining runs skipped as already done)."
