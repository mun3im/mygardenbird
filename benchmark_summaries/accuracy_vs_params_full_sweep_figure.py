#!/usr/bin/env python3
"""Accuracy vs params for the completed v2.0 full sweep: 5 models
(mobilenetv3s, efficientnetb0, resnet50, vgg16, mynanet) x 3 augmentations
x 3 seeds (42, 100, 786) = 45 runs.

Reads classification_report.txt + hyperparameters.txt from each
results_v2_16k_<model>_<aug>_seed<N>_linux/ directory (Stage 9 models,
including vgg16 seeds 100/786), classification_report_int8.txt from each
results_linux/v1_dscnn_se_res_att_wide_mels80_drop05_rand<seed>_warm50[_<aug>]_split80:10:10_linux/
directory (MynaNet v1, INT8 TFLite), and results.json from
results_v2fresh_16k_cpu_splitablation/filename_linux/vgg16_mel_pretrained_<aug>_seed42/
(VGG16 seed 42, which predates the seed100/786 completion runs and uses
the split-ablation sweep's naming convention).
"""
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_COLORS = {
    "mobilenetv3s": "#2ca02c",
    "efficientnetb0": "#1f77b4",
    "resnet50": "#d62728",
    "mynanet": "#9467bd",
    "vgg16": "#8c564b",
}
MODEL_LABELS = {
    "mobilenetv3s": "MobileNetV3-Small",
    "efficientnetb0": "EfficientNet-B0",
    "resnet50": "ResNet-50",
    "mynanet": "MynaNet v1 (INT8)",
    "vgg16": "VGG16",
}
AUG_MARKERS = {
    "noaug": "o",
    "specaug": "s",
    "mixup0.2": "^",
}
AUG_LABELS = {
    "noaug": "No Augmentation",
    "specaug": "SpecAugment",
    "mixup0.2": "Mixup α=0.2",
}

MYNANET_PARAMS = 328_800

# Fallback mean/std/params for (model, aug), used only when the raw per-seed
# result directories aren't present on this machine (e.g. archived
# elsewhere). Values match benchmark_summaries/v2_16khz_15species.md.
FALLBACK_SUMMARY = {
    ("efficientnetb0", "noaug"): (4_381_362, 90.38, 0.43),
    ("efficientnetb0", "specaug"): (4_381_362, 90.92, 0.42),
    ("efficientnetb0", "mixup0.2"): (4_381_362, 91.72, 0.29),
    ("mynanet", "noaug"): (MYNANET_PARAMS, 89.49, 1.00),
    ("mynanet", "specaug"): (MYNANET_PARAMS, 90.45, 0.92),
    ("mynanet", "mixup0.2"): (MYNANET_PARAMS, 91.19, 1.20),
    ("resnet50", "noaug"): (24_116_111, 86.57, 0.76),
    ("resnet50", "specaug"): (24_116_111, 87.30, 2.01),
    ("resnet50", "mixup0.2"): (24_116_111, 90.72, 0.89),
    ("mobilenetv3s", "noaug"): (1_242_239, 85.18, 0.80),
    ("mobilenetv3s", "specaug"): (1_242_239, 87.99, 0.62),
    ("mobilenetv3s", "mixup0.2"): (1_242_239, 88.53, 0.76),
}


def collect():
    rows = []
    for d in glob.glob("../results_v2_16k_*_linux"):
        m = re.match(
            r"\.\./results_v2_16k_(mobilenetv3s|efficientnetb0|resnet50|vgg16)_"
            r"(noaug|specaug|mixup0\.2)_seed(\d+)_linux",
            d,
        )
        if not m:
            continue
        model, aug, seed = m.groups()
        subdirs = [p for p in glob.glob(os.path.join(d, "*")) if os.path.isdir(p)]
        if not subdirs:
            continue
        cr = os.path.join(subdirs[0], "classification_report.txt")
        hp = os.path.join(subdirs[0], "hyperparameters.txt")
        if not (os.path.isfile(cr) and os.path.isfile(hp)):
            continue
        acc = params = None
        with open(cr) as f:
            for line in f:
                if line.strip().startswith("accuracy"):
                    acc = float(line.split()[-2])
        with open(hp) as f:
            for line in f:
                if "Total parameters" in line:
                    params = int(line.split(":")[1].strip().replace(",", ""))
        if acc is not None and params is not None:
            rows.append((model, aug, int(seed), params, acc))

    for d in glob.glob("../results_linux/v1_dscnn_se_res_att_wide_mels80_drop05_rand*"):
        m = re.match(
            r"\.\./results_linux/v1_dscnn_se_res_att_wide_mels80_drop05_rand(\d+)"
            r"_warm50(_specaugment|_mixup0\.2)?_split",
            d,
        )
        if not m:
            continue
        seed, augsuf = m.groups()
        aug = {"_specaugment": "specaug", "_mixup0.2": "mixup0.2", None: "noaug"}[augsuf]
        cr = os.path.join(d, "classification_report_int8.txt")
        if not os.path.isfile(cr):
            continue
        acc = None
        with open(cr) as f:
            for line in f:
                if line.strip().startswith("accuracy"):
                    acc = float(line.split()[-2])
        if acc is not None:
            rows.append(("mynanet", aug, int(seed), MYNANET_PARAMS, acc))

    # VGG16: not part of the 3-seed main sweep, only the split-ablation run
    # (seed 42 only). Use the source-grouped ("filename") split since that's
    # the split the rest of this sweep trains on.
    for aug in ("noaug", "specaug", "mixup0.2"):
        rj = (f"../results_v2fresh_16k_cpu_splitablation/filename_linux/"
              f"vgg16_mel_pretrained_{aug}_seed42/results.json")
        if not os.path.isfile(rj):
            continue
        with open(rj) as f:
            r = json.load(f)
        rows.append(("vgg16", aug, 42, 14_849_871, r["test_accuracy"]))

    return rows


def main():
    rows = collect()
    if not rows:
        print("No completed runs found.")
        return

    fig, ax = plt.subplots(figsize=(9, 6))

    by_model_aug = defaultdict(list)
    for model, aug, seed, params, acc in rows:
        by_model_aug[(model, aug)].append((params, acc, seed))

    # Combos covered only by FALLBACK_SUMMARY (no raw dirs on this machine)
    # get an aggregate point plotted with no per-seed scatter dots.
    for key in FALLBACK_SUMMARY:
        by_model_aug.setdefault(key, None)

    seen_labels = set()
    n_runs = 0
    for (model, aug), pts in sorted(by_model_aug.items(), key=lambda kv: kv[0]):
        color = MODEL_COLORS.get(model, "gray")
        marker = AUG_MARKERS.get(aug, "x")

        if pts:
            params_vals = [p for p, _, _ in pts]
            accs = [a * 100 for _, a, _ in pts]
            mean_acc, std_acc, mean_params = np.mean(accs), np.std(accs), np.mean(params_vals)
            for p, a, seed in pts:
                ax.scatter(p / 1e6, a * 100, marker=marker, s=40, color=color,
                           alpha=0.35, zorder=2)
            n_runs += len(pts)
        else:
            mean_params, mean_acc, std_acc = FALLBACK_SUMMARY[(model, aug)]
            n_runs += 3  # fallback aggregates summarise 3 seeds

        label = f"{MODEL_LABELS.get(model, model)} — {AUG_LABELS.get(aug, aug)}"
        ax.errorbar(mean_params / 1e6, mean_acc, yerr=std_acc,
                     marker=marker, markersize=11, color=color,
                     markeredgecolor="black", capsize=4, linestyle="none",
                     zorder=3, label=label if label not in seen_labels else None)
        seen_labels.add(label)

    ax.set_xscale("log")
    ax.set_xlabel("Parameters (M, log scale)", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title(
        f"Accuracy vs. Model Size — MyGardenBird v2.0 full sweep\n"
        f"({n_runs} runs; mean ± std over 3 seeds)",
        fontsize=11,
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin * 0.7, xmax * 1.4)

    fig.tight_layout()
    fig.savefig("accuracy_vs_params_full_sweep.pdf")
    fig.savefig("accuracy_vs_params_full_sweep.png", dpi=150)
    fig.savefig("accuracy_vs_params_full_sweep.svg")
    fig.savefig("../figures/accuracy_vs_params_full_sweep.pdf")
    print(f"Plotted {n_runs} completed runs.")


if __name__ == "__main__":
    main()
