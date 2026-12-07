#!/usr/bin/env python3
"""Descriptive data-quality tables for MyGardenBird v2.0 (numbers only).

Items:
  6. Per-species coverage: recordings, recordists, sites, countries, clips per
     recording; and the same per split (80:10:10 source-disjoint MIP split).
  7. SNR / RMS by species and by split (from clips.csv, both editions).
  8. Per-species spectral energy split 0-8 kHz vs 8-22.05 kHz (44.1 kHz edition).

Site = (recordist, lat rounded to 2 dp, lon rounded to 2 dp), the same key
Stage8_splitter_mip.py uses for site grouping.

Usage:
  python extras/data_quality_report.py --root /Volumes/Evo/MYGARDENBIRD_v2 \
      --out benchmark_summaries/data_quality_v2.md
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

SPLITS = ["train", "val", "test"]


def read_split(path):
    return pd.read_csv(path, comment="#")


def load(root, edition):
    md = os.path.join(root, f"metadata{edition}")
    clips = pd.read_csv(os.path.join(md, "clips.csv"))
    qc = pd.read_csv(os.path.join(md, "qc_report.csv"))
    qc["file_id"] = qc["file"].str.replace(".wav", "", regex=False)
    clips = clips.merge(qc[["file_id", "species"]], on="file_id", how="left")
    sp = read_split(os.path.join(md, "splits_mip_80_10_10.csv"))
    clips = clips.merge(sp, on="file_id", how="left")
    rec = pd.read_csv(os.path.join(root, "project_csv", "recordings.csv"))
    rec = rec[["source_id", "recordist", "latitude", "longitude", "country"]]
    clips = clips.merge(rec, on="source_id", how="left")
    clips["site"] = (clips["recordist"].astype(str) + "|"
                     + pd.to_numeric(clips["latitude"], errors="coerce").round(2).astype(str) + "|"
                     + pd.to_numeric(clips["longitude"], errors="coerce").round(2).astype(str))
    return clips


def coverage(df):
    g = df.groupby("species")
    cpr = df.groupby(["species", "source_id"]).size()
    out = pd.DataFrame({
        "clips": g.size(),
        "recordings": g["source_id"].nunique(),
        "recordists": g["recordist"].nunique(),
        "sites": g["site"].nunique(),
        "countries": g["country"].nunique(),
        "clips/rec median": cpr.groupby("species").median(),
        "clips/rec max": cpr.groupby("species").max(),
        "max rec share %": (cpr.groupby("species").max() / g.size() * 100).round(1),
    })
    return out


def split_coverage(df):
    rows = []
    for s in SPLITS:
        d = df[df["split"] == s]
        g = d.groupby("species")
        rows.append(pd.DataFrame({
            (s, "clips"): g.size(),
            (s, "recs"): g["source_id"].nunique(),
            (s, "recordists"): g["recordist"].nunique(),
            (s, "sites"): g["site"].nunique(),
        }))
    return pd.concat(rows, axis=1).fillna(0).astype(int)


def snr_tables(df):
    by_sp = df.groupby("species")["snr_db"].describe(percentiles=[.25, .5, .75])[
        ["mean", "std", "25%", "50%", "75%"]].round(2)
    by_sp_split = df.pivot_table(index="species", columns="split", values="snr_db",
                                 aggfunc="median")[SPLITS].round(2)
    by_split = df.groupby("split")[["snr_db", "rms_db"]].agg(["mean", "median", "std"]).round(2).loc[SPLITS]
    return by_sp, by_sp_split, by_split


def _band_energy(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    spec = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    tot = spec.sum()
    if tot <= 0:
        return np.nan, np.nan, np.nan
    lo = spec[f < 8000].sum() / tot
    hi = spec[f >= 8000].sum() / tot
    # spectral centroid (Hz)
    cen = (spec * f).sum() / tot
    return lo, hi, cen


def band_energy(root, df, workers):
    paths = [os.path.join(root, "mygardenbird44khz", s, f + ".wav")
             for s, f in zip(df["species"], df["file_id"])]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_band_energy, paths, chunksize=64))
    e = pd.DataFrame(res, columns=["lo", "hi", "centroid"], index=df.index)
    d = pd.concat([df[["species", "split"]], e], axis=1)
    d["hi_db"] = 10 * np.log10(d["hi"] / d["lo"])
    t = d.groupby("species").agg(
        clips=("hi", "size"),
        **{"energy ≥8 kHz % (median)": ("hi", lambda x: round(np.median(x) * 100, 2)),
           "energy ≥8 kHz % (mean)": ("hi", lambda x: round(np.mean(x) * 100, 2)),
           "energy ≥8 kHz % (p90)": ("hi", lambda x: round(np.percentile(x, 90) * 100, 2)),
           "≥8 kHz vs <8 kHz dB (median)": ("hi_db", lambda x: round(np.median(x), 2)),
           "centroid Hz (median)": ("centroid", lambda x: int(np.median(x)))})
    tsplit = d.pivot_table(index="species", columns="split", values="hi",
                           aggfunc=lambda x: round(np.median(x) * 100, 2))[SPLITS]
    return t, tsplit


def md(df, index=True):
    """Minimal markdown table writer (avoids a tabulate dependency)."""
    def name(c):
        return " ".join(map(str, c)) if isinstance(c, tuple) else str(c)
    cols = [name(c) for c in df.columns]
    head = ([str(df.index.name or "")] if index else []) + cols
    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join(["---"] + ["---:"] * len(cols) if index else ["---:"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        cells = ([str(idx)] if index else []) + [
            (f"{v:g}" if isinstance(v, (float, np.floating)) else str(v)) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/Volumes/Evo/MYGARDENBIRD_v2")
    ap.add_argument("--out", default="benchmark_summaries/data_quality_v2.md")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    c44 = load(a.root, "44khz")
    c16 = load(a.root, "16khz")
    for name, c in (("44khz", c44), ("16khz", c16)):
        miss = c[["species", "split", "recordist"]].isna().sum().to_dict()
        print(name, len(c), "missing:", miss)

    L = ["# MyGardenBird v2.0 — data-quality tables", "",
         "Descriptive statistics only. Generated by `extras/data_quality_report.py` "
         "from `metadata{16,44}khz/clips.csv`, `qc_report.csv`, "
         "`splits_mip_80_10_10.csv` and `project_csv/recordings.csv`.", "",
         "Site = (recordist, latitude and longitude rounded to 2 decimal places), "
         "the key used by `Stage8_splitter_mip.py` for site grouping.", ""]

    for name, c in (("16 kHz", c16), ("44.1 kHz", c44)):
        cov = coverage(c)
        tot = pd.DataFrame({"clips": [len(c)], "recordings": [c.source_id.nunique()],
                            "recordists": [c.recordist.nunique()], "sites": [c.site.nunique()],
                            "countries": [c.country.nunique()]}, index=["all species"])
        L += [f"## 1. Coverage per species ({name})", "",
              "`clips/rec` = clips contributed per source recording; "
              "`max rec share %` = largest single recording's share of the species' clips.", "",
              md(cov), "", md(tot), "",
              f"### Coverage per split ({name}, 80:10:10 source-disjoint MIP)", "",
              md(split_coverage(c)), ""]

    for name, c in (("16 kHz", c16), ("44.1 kHz", c44)):
        sp, sps, spl = snr_tables(c)
        L += [f"## 2. SNR / RMS ({name})", "", "### SNR (dB) per species", "", md(sp), "",
              "### Median SNR (dB) per species per split", "", md(sps), "",
              "### SNR and RMS (dB) per split", "", md(spl), ""]

    t, ts = band_energy(a.root, c44, a.workers)
    L += ["## 3. Spectral energy above vs below 8 kHz (44.1 kHz edition)", "",
          "Per clip: power spectrum of the full 3 s clip (FFT); share of total "
          "power at ≥ 8 kHz, the ratio of ≥ 8 kHz to < 8 kHz power in dB, and "
          "the spectral centroid. 8 kHz is the Nyquist frequency of the 16 kHz edition.", "",
          md(t), "", "### Median share of power ≥ 8 kHz (%) per species per split", "",
          md(ts), ""]

    with open(a.out, "w") as f:
        f.write("\n".join(L))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
