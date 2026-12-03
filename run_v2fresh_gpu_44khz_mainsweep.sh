#!/bin/bash
# ============================================================================
# v2.0-fresh (Zenodo) 44kHz, 15-species -- main sweep (CNN backbones only)
# 4 models (mobilenetv3s, efficientnetb0, resnet50, vgg16) x 3 augmentations
# (noaug, specaug, mixup0.2) x 3 seeds (42, 100, 786) = 36 runs, GPU
# (tf215_gpu env), source-grouped 80:10:10 split.
#
# MynaNet v1 is NOT included here: mynanet_v1.py has no --sample_rate flag
# and its output_dir naming has no sample-rate component, so a 44kHz run
# would land in the same results_linux/v1_dscnn_se_res_att_wide_... dirs
# as the existing 16kHz results and overwrite them. Run it separately
# with care if/when needed.
#
# NOTE (2026-12-03): VGG16 was pulled out to run_v2fresh_cpu_44khz_vgg16.sh
# on CPU instead, so the GPU goes straight to the MynaNet ablation after
# ResNet-50 rather than waiting on VGG16. This running process's `for model`
# word list was already fixed in memory before this edit landed, so killing
# it right as it logs "START model=vgg16" (watched for externally) is what
# actually skips VGG16 here -- this comment doesn't change that by itself.
#
# Idempotent: skips any run whose results.json exists.
# ============================================================================
set -uo pipefail

PY=~/miniconda3/envs/tf215_gpu/bin/python
REPO_DIR="$HOME/Dropbox/Conda/MyGardenBird"
DATASET_ROOT="/Volumes/Evo/MYGARDENBIRD_v2/mygardenbird44khz"
SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD_v2/metadata44khz/splits_mip_80_10_10.csv"
PROGRESS="$REPO_DIR/MAINSWEEP44K_PROGRESS.txt"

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

for model in mobilenetv3s efficientnetb0 resnet50; do
    for seed in 42 100 786; do
        run_one "$model" noaug "$seed"
        run_one "$model" specaug "$seed" --specaug
        run_one "$model" mixup0.2 "$seed" --mixup 0.2
    done
done

echo "44kHz main sweep finished (or all remaining runs skipped as already done)."
