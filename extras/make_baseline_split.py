#!/usr/bin/env python3
"""Naive clip-level random 80/10/10 split, ignoring source_id/site grouping.

Ablation baseline for comparing against the MIP source-grouped and
site-grouped splitters: clips from the same recording can land in
different splits here, which is exactly the leakage the other two
splitters are designed to prevent.
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-csv", required=True)
    ap.add_argument("--recordings-csv", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--train_ratio", type=float, default=0.80)
    ap.add_argument("--val_ratio", type=float, default=0.10)
    ap.add_argument("--test_ratio", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    source_to_species = {}
    with open(args.recordings_csv, newline="") as f:
        for row in csv.DictReader(f):
            source_to_species[row["source_id"]] = row["species_common"]

    by_species = defaultdict(list)
    with open(args.clips_csv, newline="") as f:
        for row in csv.DictReader(f):
            species = source_to_species[row["source_id"]]
            by_species[species].append(row["file_id"])

    rng = random.Random(args.seed)
    rows = []
    stats = {}
    for species, file_ids in sorted(by_species.items()):
        file_ids = list(file_ids)
        rng.shuffle(file_ids)
        n = len(file_ids)
        n_train = round(n * args.train_ratio)
        n_val = round(n * args.val_ratio)
        n_test = n - n_train - n_val
        for fid in file_ids[:n_train]:
            rows.append((fid, "train"))
        for fid in file_ids[n_train:n_train + n_val]:
            rows.append((fid, "val"))
        for fid in file_ids[n_train + n_val:]:
            rows.append((fid, "test"))
        stats[species] = (n_train, n_val, n_test, n)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        f.write(
            f"# split_ratio={int(args.train_ratio*100)}:{int(args.val_ratio*100)}:"
            f"{int(args.test_ratio*100)} seed={args.seed} objective=naive_random_no_grouping\n"
        )
        w = csv.writer(f)
        w.writerow(["file_id", "split"])
        for fid, split in rows:
            w.writerow([fid, split])

    stats_path = out_path.with_name(out_path.stem + "_stats.txt")
    with open(stats_path, "w") as f:
        f.write("=" * 80 + "\nFINAL STATISTICS (naive clip-level random split, NO grouping)\n" + "=" * 80 + "\n\n")
        f.write("Per-Class Breakdown:\n")
        f.write(f"{'Class':<35}{'Train':>8}{'Val':>8}{'Test':>8}{'Total':>8}\n")
        f.write("-" * 80 + "\n")
        for species, (tr, va, te, tot) in sorted(stats.items()):
            f.write(f"{species:<35}{tr:>8}{va:>8}{te:>8}{tot:>8}\n")

    print(f"Wrote {len(rows)} rows to {out_path}")
    print(f"Stats written to {stats_path}")


if __name__ == "__main__":
    main()
