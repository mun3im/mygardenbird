# Sample spectrograms — MyGardenBird v2.0

One clip per species, mel spectrogram (n_fft 1024, hop 256, 128 mels, magma),
same layout as the paper's Fig. 4.

| 16 kHz | 44.1 kHz |
|---|---|
| ![16 kHz](sample_spectrograms_16khz.png) | ![44.1 kHz](sample_spectrograms_44khz.png) |

PDFs: [`sample_spectrograms_16khz.pdf`](sample_spectrograms_16khz.pdf),
[`sample_spectrograms_44khz.pdf`](sample_spectrograms_44khz.pdf).

## Clip selection

The paper's Fig. 4 shows the median-SNR clip per species (typical). These
figures show a clean example per species instead:

1. [`score_clips.py`](score_clips.py) scores every 16 kHz clip
   ([`clip_scores_16khz.csv`](clip_scores_16khz.csv)): contrast = 95th minus
   20th percentile of per-frame mel power (dB); `active` = share of frames
   10 dB above the 20th percentile; `dropout` = any frame 40 dB below the
   median frame.
2. Candidates: no dropout, not clipped, 0.2 ≤ active ≤ 0.85. Top 5 per species
   by contrast were inspected and one chosen by eye ([`picks.csv`](picks.csv)).
3. Clips whose 16 kHz spectrogram shows a black band on one side (possible
   heavy filtering) or in the middle (possible splicing) were replaced by
   another candidate (Coppersmith Barbet, Yellow-vented Bulbul). This check
   was applied to the 16 kHz figure only; some 44.1 kHz panels show bands
   outside 0–8 kHz.
4. The same clip is used for 44.1 kHz, except Collared Kingfisher
   (xc181242 is not in the 44.1 kHz edition; xc295158_10465, its #3 candidate,
   is used).

Regenerate:

```bash
python sample_spectrograms/score_clips.py            # optional, rescoring
python sample_spectrograms/plot_sample_spectrograms.py --edition 16khz
python sample_spectrograms/plot_sample_spectrograms.py --edition 44khz
```
