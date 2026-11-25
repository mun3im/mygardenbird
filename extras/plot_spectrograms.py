#!/usr/bin/env python3
"""
plot_spectrograms.py -- representative mel-spectrogram per species (paper Fig. 4).

For each species, the clip whose SNR is closest to the per-species median is
shown. Clip metadata comes from clips.csv joined to recordings.csv on
source_id, so a recordings.csv listing only retained sources restricts the
selection to that subset; audio is read from the species folders under
--wav-dir. Folder names that differ from the species label in recordings.csv
(e.g. a folder created before a taxonomic rename) are resolved through
FOLDER_ALIASES, then case-insensitively.

Usage:
  python plot_spectrograms.py [--recordings PATH] [--clips PATH]
                              [--wav-dir DIR] [--out-dir DIR]
"""
import argparse
from pathlib import Path

import librosa
import librosa.display
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_RECORDINGS = "/Volumes/Evo/MYGARDENBIRD/project_csv/recordings.csv"
DEFAULT_CLIPS = "/Volumes/Evo/MYGARDENBIRD/metadata16khz/clips.csv"
DEFAULT_WAV_DIR = "/Volumes/Evo/MYGARDENBIRD/mygardenbird16khz"
DEFAULT_OUT = "/home/muneim/Dropbox/Paper2_MyGardenBird_SciData/fig"

FOLDER_ALIASES = {"Ornate Sunbird": ["Olive-backed Sunbird"]}

N_MELS = 128
HOP = 256
N_FFT = 1024
F_MAX = 8000  # Hz -- clips are 16 kHz, so Nyquist = 8 kHz


def resolve_wav(wav_dir: Path, species: str, file_id: str) -> Path | None:
    names = [species] + FOLDER_ALIASES.get(species, [])
    folders = [wav_dir / n for n in names]
    folders += [d for d in wav_dir.iterdir() if d.is_dir() and d.name.lower() in {n.lower() for n in names}]
    for folder in folders:
        for stem in (file_id, file_id.lower(), "xc" + file_id[2:] if file_id[:2].lower() == "xc" else file_id):
            p = folder / f"{stem}.wav"
            if p.exists():
                return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", default=DEFAULT_RECORDINGS)
    ap.add_argument("--clips", default=DEFAULT_CLIPS)
    ap.add_argument("--wav-dir", default=DEFAULT_WAV_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--stem", default="fig4_spectrograms")
    args = ap.parse_args()

    rec = pd.read_csv(args.recordings, dtype={"source_id": str})
    clips = pd.read_csv(args.clips, dtype={"source_id": str})
    df = clips.merge(rec[["source_id", "species_common"]], on="source_id", how="inner")
    df["snr_db"] = pd.to_numeric(df["snr_db"], errors="coerce")
    df = df.dropna(subset=["snr_db"])

    wav_dir = Path(args.wav_dir)
    species_list = sorted(df["species_common"].unique())
    representative = {}
    for sp in species_list:
        sub = df[df["species_common"] == sp].copy()
        median_snr = sub["snr_db"].median()
        sub["dist"] = (sub["snr_db"] - median_snr).abs()
        for _, row in sub.sort_values("dist").iterrows():
            wav = resolve_wav(wav_dir, sp, row["file_id"])
            if wav is not None:
                representative[sp] = (wav, row["snr_db"])
                break
        else:
            print(f"  Warning: no readable clip found for {sp}")
    for sp, (wav, snr) in representative.items():
        print(f"  {sp:28s} {wav.name}  SNR {snr:.1f} dB")

    n_rows, n_cols = 3, 4
    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(n_rows, n_cols, hspace=0.40, wspace=0.25)

    for idx, sp in enumerate(species_list[:12]):
        if sp not in representative:
            continue
        wav_path, snr_val = representative[sp]
        audio, sr = librosa.load(wav_path, sr=None, mono=True)
        mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=N_MELS,
                                             hop_length=HOP, n_fft=N_FFT, fmin=0, fmax=F_MAX)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        row, col = divmod(idx, n_cols)
        ax = fig.add_subplot(gs[row, col])
        librosa.display.specshow(mel_db, sr=sr, hop_length=HOP, x_axis=None, y_axis=None,
                                 fmax=F_MAX, ax=ax, cmap="magma")
        ax.set_title(f"{sp}\nSNR {snr_val:.1f} dB", fontsize=9, fontfamily="serif", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out = out_dir / f"{args.stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"Saved: {out}")
    plt.close()


if __name__ == "__main__":
    main()
