#!/usr/bin/env python3
"""Score every clip for visual cleanliness of its mel spectrogram.

Per clip (16 kHz edition, same mel params as the figure):
  frame_db   = per-frame mean power in dB
  floor_db   = 20th percentile of frame_db       (background level)
  peak_db    = 95th percentile of frame_db       (call level)
  contrast   = peak_db - floor_db
  active     = fraction of frames > floor_db + 10 dB
  dropout    = any frame more than 40 dB below the median frame
               (digital silence / gaps / zero-padding)
Cleanest = highest contrast among clips with no dropout and
0.2 <= active <= 0.85 (enough call present, not wall-to-wall noise).
Writes clip_scores_<edition>.csv next to this script.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

N_FFT, HOP, N_MELS = 1024, 256, 128


def score(args):
    path, sr = args
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP,
                                       n_mels=N_MELS, fmax=sr // 2)
    f = 10 * np.log10(S.mean(axis=0) + 1e-12)
    floor, peak, med = np.percentile(f, 20), np.percentile(f, 95), np.median(f)
    return (peak - floor, float(np.mean(f > floor + 10)), bool(np.any(f < med - 40)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/Volumes/Evo/MYGARDENBIRD_v2")
    ap.add_argument("--edition", default="16khz")
    a = ap.parse_args()
    sr = 16000 if a.edition == "16khz" else 44100
    qc = pd.read_csv(Path(a.root) / f"metadata{a.edition}" / "qc_report.csv")
    qc["file_id"] = qc["file"].str.replace(".wav", "", regex=False)
    paths = [str(Path(a.root) / f"mygardenbird{a.edition}" / s / f) for s, f in zip(qc.species, qc.file)]
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        res = list(ex.map(score, [(p, sr) for p in paths], chunksize=32))
    qc[["contrast_db", "active", "dropout"]] = pd.DataFrame(res, index=qc.index)
    out = Path(__file__).resolve().parent / f"clip_scores_{a.edition}.csv"
    qc[["species", "file_id", "snr_db", "is_clipped", "contrast_db", "active", "dropout"]].to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
