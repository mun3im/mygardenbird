#!/usr/bin/env python3
"""Accuracy vs params for the v2.0 44.1 kHz sweep (15 species, 829 test clips).

Stage 9 CNNs: results_v2_44k_<model>_<aug>_seed<N>_linux/*/{classification_report,hyperparameters}.txt
MynaNet 1o / 1q-16mel (INT8): results_mygardenbird_1_linux/1o_mbv3_matchbox_15sp_
  mels{64,16}_64x184_{globalnorm,dgnorm}_drop05_rand<seed>_warm50[_<aug>]_split80:10:10_linux/
  classification_report_int8.txt (Stage9c_mynanet.py resamples to 16 kHz internally).
Combos with fewer than 3 seeds (VGG16 while it runs on CPU) are plotted and
labelled with their seed count.
"""
import glob
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = {  # key: (label, color)
    "mobilenetv3s": ("MobileNetV3-Small", "#2ca02c"),
    "efficientnetb0": ("EfficientNet-B0", "#1f77b4"),
    "resnet50": ("ResNet-50", "#d62728"),
    "vgg16": ("VGG16", "#8c564b"),
    "mynanet_1o": ("MynaNet 1o, 64 mels (INT8)", "#9467bd"),
    "mynanet_1q16": ("MynaNet 1q, 16 mels (INT8)", "#e377c2"),
}
AUGS = {"noaug": ("No Augmentation", "o"), "specaug": ("SpecAugment", "s"),
        "mixup0.2": ("Mixup α=0.2", "^")}
MYNANET_PARAMS = 120_887  # model_summary.txt, same for both variants


def report_acc(path):
    with open(path) as f:
        for line in f:
            if line.strip().startswith("accuracy"):
                return float(line.split()[-2]) * 100


def collect():
    rows = []
    for d in glob.glob("../results_v2_44k_*_linux"):
        m = re.search(r"results_v2_44k_(\w+?)_(noaug|specaug|mixup0\.2)_seed(\d+)_linux$", d)
        sub = glob.glob(os.path.join(d, "*", "classification_report.txt"))
        if not (m and sub):
            continue
        hp = os.path.join(os.path.dirname(sub[0]), "hyperparameters.txt")
        params = None
        with open(hp) as f:
            for line in f:
                if "Total parameters" in line:
                    params = int(line.split(":")[1].strip().replace(",", ""))
        rows.append((m.group(1), m.group(2), params, report_acc(sub[0])))
    for d in glob.glob("../results_mygardenbird_1_linux/1o_mbv3_matchbox_15sp_*_split80:10:10_linux"):
        m = re.search(r"mels(\d+)_.*_rand\d+_warm50(_specaugment|_mixup0\.2)?_split", d)
        cr = os.path.join(d, "classification_report_int8.txt")
        if not (m and os.path.isfile(cr)):
            continue
        model = "mynanet_1o" if m.group(1) == "64" else "mynanet_1q16"
        aug = {"_specaugment": "specaug", "_mixup0.2": "mixup0.2", None: "noaug"}[m.group(2)]
        rows.append((model, aug, MYNANET_PARAMS, report_acc(cr)))
    return rows


def main():
    groups = defaultdict(list)
    for model, aug, params, acc in collect():
        groups[(model, aug)].append((params, acc))

    fig, ax = plt.subplots(figsize=(9, 6))
    n_runs = 0
    for model in MODELS:
        for aug in AUGS:
            pts = groups.get((model, aug))
            if not pts:
                continue
            label, color = MODELS[model]
            auglabel, marker = AUGS[aug]
            # nudge the two MynaNet variants apart (identical param counts)
            x = pts[0][0] / 1e6 * (1.08 if model == "mynanet_1q16" else 1.0)
            accs = [a for _, a in pts]
            ax.scatter([x] * len(accs), accs, marker=marker, s=40, color=color, alpha=0.35, zorder=2)
            note = "" if len(accs) == 3 else f" (n={len(accs)})"
            ax.errorbar(x, np.mean(accs), yerr=np.std(accs), marker=marker, markersize=11,
                        color=color, markeredgecolor="black", capsize=4, linestyle="none",
                        zorder=3, label=f"{label} — {auglabel}{note}")
            n_runs += len(accs)

    ax.set_xscale("log")
    ax.set_xlabel("Parameters (M, log scale)", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title("Accuracy vs. Model Size — MyGardenBird v2.0, 44.1 kHz\n"
                 f"({n_runs} runs; mean ± std over seeds)", fontsize=11)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin * 0.7, xmax * 1.4)
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"accuracy_vs_params_44khz.{ext}", **({"dpi": 150} if ext == "png" else {}))
    print(f"Plotted {n_runs} runs.")


if __name__ == "__main__":
    main()
