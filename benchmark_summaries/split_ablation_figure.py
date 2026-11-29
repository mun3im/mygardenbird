#!/usr/bin/env python3
"""Split-approach ablation figure: how train/val/test split grouping affects
measured accuracy, across all four Stage 9 CNNs, Mixup alpha=0.2, seed 42.

Reads directly from
../results_v2fresh_16k_cpu_splitablation/<split>_linux/<model>_mel_pretrained_mixup0.2_seed42/results.json
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SPLITS = ["filename", "site", "baseline"]
SPLIT_LABELS = {
    "filename": "Source-grouped\n(recommended)",
    "site": "Site-grouped\n(recordist/location)",
    "baseline": "No partition\n(leakage-prone)",
}
SPLIT_COLORS = {
    "filename": "#1f77b4",
    "site": "#2ca02c",
    "baseline": "#d62728",
}
MODEL_ORDER = ["mobilenetv3s", "resnet50", "vgg16", "efficientnetb0"]
MODEL_LABELS = {
    "mobilenetv3s": "MobileNetV3-Small",
    "resnet50": "ResNet-50",
    "vgg16": "VGG16",
    "efficientnetb0": "EfficientNet-B0",
}
AUG = "mixup0.2"
SEED = 42
ROOT = "../results_v2fresh_16k_cpu_splitablation"


def collect():
    data = {}
    for split in SPLITS:
        for model in MODEL_ORDER:
            path = os.path.join(
                ROOT, f"{split}_linux",
                f"{model}_mel_pretrained_{AUG}_seed{SEED}", "results.json",
            )
            if not os.path.isfile(path):
                continue
            with open(path) as f:
                r = json.load(f)
            data[(split, model)] = r["test_accuracy"] * 100
    return data


def main():
    data = collect()
    if not data:
        print("No results found.")
        return

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(MODEL_ORDER))
    width = 0.26

    for i, split in enumerate(SPLITS):
        vals = [data.get((split, m), np.nan) for m in MODEL_ORDER]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, color=SPLIT_COLORS[split],
                       edgecolor="black", label=SPLIT_LABELS[split])
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v),
                            textcoords="offset points", xytext=(0, 3),
                            ha="center", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODEL_ORDER], fontsize=10)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_ylim(75, 100)
    ax.set_title(
        "Split grouping inflates accuracy — MyGardenBird v2.0, 15 species, 16 kHz\n"
        "Mixup α=0.2, seed 42, all four Stage 9 CNNs",
        fontsize=11,
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=9, loc="lower right")

    fig.tight_layout()
    fig.savefig("split_ablation_mixup0.2.pdf")
    fig.savefig("split_ablation_mixup0.2.png", dpi=150)
    fig.savefig("split_ablation_mixup0.2.svg")
    fig.savefig("../figures/split_ablation_mixup0.2.pdf")
    print(f"Plotted {len(data)}/{len(SPLITS) * len(MODEL_ORDER)} cells.")


if __name__ == "__main__":
    main()
