#!/bin/bash
# ============================================================================
# v2.0-fresh (Zenodo) 44kHz, 15-species -- MynaNet variants 1o and 1q-16mel
# Runs AFTER the 36-run CNN main sweep (run_v2fresh_gpu_44khz_mainsweep.sh).
#
# pipeline/Stage9c_mynanet.py always resamples input audio to its own
# TARGET_SR=16000 internally (librosa.load(..., sr=TARGET_SR)), so pointing
# --flat_dir at the 44kHz source audio is safe -- it just uses the 44kHz
# files as the (higher-quality) source for the same 16kHz feature pipeline
# MynaNet is designed/deployed at; this matches how MynaNet was already
# treated as a fixed-spec baseline in the 16kHz benchmark table.
#
# Variants:
#   1o        = script's default architecture/front-end (n_mels=64,
#               front_end=64x184, normalization=global) -- best acc/param.
#   1q-16mel  = n_mels=16, normalization=drongonet (matches 1q's own
#               per-clip/time-major convention per the script's docstring),
#               front_end stays 64x184 (time-resolution preset name is
#               independent of n_mels) -- the variant that fits Cortex-M.
#
# 3 seeds (42, 100, 786) x 3 augmentations (noaug, specaug, mixup0.2) per
# variant = 18 runs total. Output dirs are self-disambiguating (n_mels,
# front_end, normalization, n_classes all baked into the folder name by
# the script itself), so this can't collide with prior MynaNet results.
#
# Not idempotent (Stage9c's output dir name is computed from inside the
# script itself, not easily predicted from bash) -- if interrupted, check
# MYNANET44K_PROGRESS.txt for the last DONE and comment out completed
# variant/seed combos in the loop below before relaunching.
# ============================================================================
set -uo pipefail

PY=~/miniconda3/envs/tf215_gpu/bin/python
REPO_DIR="$HOME/Dropbox/Conda/MyGardenBird"
FLAT_DIR="/Volumes/Evo/MYGARDENBIRD_v2/mygardenbird44khz"
SPLITS_CSV="/Volumes/Evo/MYGARDENBIRD_v2/metadata44khz/splits_mip_80_10_10.csv"
PROGRESS="$REPO_DIR/MYNANET44K_PROGRESS.txt"

cd "$REPO_DIR" || exit 1

run_one() {
    local variant="$1" aug_name="$2" seed="$3"
    shift 3
    local variant_flags=()
    if [ "$variant" = "1q-16mel" ]; then
        variant_flags=(--n_mels 16 --normalization drongonet)
    fi
    local aug_flags=("$@")
    local tag="variant=${variant} aug=${aug_name} seed=${seed}"

    echo "[RUN]  $tag"
    echo "$(date -Is) START $tag" >> "$PROGRESS"

    "$PY" pipeline/Stage9c_mynanet.py \
        --splits_csv "$SPLITS_CSV" \
        --flat_dir "$FLAT_DIR" \
        --random_seed "$seed" \
        "${variant_flags[@]}" \
        "${aug_flags[@]}"
    local rc=$?

    if [ $rc -eq 0 ]; then
        echo "$(date -Is) DONE  $tag" >> "$PROGRESS"
        echo "[DONE] $tag"
    else
        echo "$(date -Is) FAIL  $tag (exit $rc)" >> "$PROGRESS"
        echo "[FAIL] $tag (exit $rc)"
    fi
}

for variant in 1o 1q-16mel; do
    for seed in 42 100 786; do
        run_one "$variant" noaug "$seed"
        run_one "$variant" specaug "$seed" --specaugment
        run_one "$variant" mixup0.2 "$seed" --mixup 0.2
    done
done

echo "44kHz MynaNet (1o + 1q-16mel) sweep finished."
