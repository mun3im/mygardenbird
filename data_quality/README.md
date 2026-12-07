# Data quality — MyGardenBird v2.0

Descriptive statistics for the v2.0 release
([Zenodo 24217498](https://doi.org/10.5281/zenodo.24217498)), 16 kHz and
44.1 kHz editions. Full per-species tables: [`data_quality_v2.md`](data_quality_v2.md).

Regenerate (about 20 s):

```bash
python data_quality/data_quality_report.py --root /Volumes/Evo/MYGARDENBIRD_v2
```

Split = 80:10:10 source-disjoint MIP split (`splits_mip_80_10_10.csv`).
Site = (recordist, latitude and longitude rounded to 2 decimal places).

## Coverage

| Edition | Clips | Recordings | Recordists | Sites | Countries |
|---|---:|---:|---:|---:|---:|
| 16 kHz | 8,655 | 1,739 | 305 | 930 | 23 |
| 44.1 kHz | 8,290 | 1,650 | 295 | 897 | 23 |

- Clips per source recording: max 10 for every species; median 3–7.
- Largest single recording's share of a species' clips: 1.7–2.4%.
- Fewest source recordings in a val/test split:
  - 16 kHz: Zebra Dove val (51 clips, 6 recordings, 6 sites); Ornate Sunbird val and White-breasted Waterhen val (12 recordings each).
  - 44.1 kHz: Ornate Sunbird val (13 recordings, 11 sites); White-breasted Waterhen val (13 recordings, 12 sites).

## SNR by split (median, dB)

| Edition | Train | Val | Test |
|---|---:|---:|---:|
| 16 kHz | 13.96 | 14.09 | 11.15 |
| 44.1 kHz | 13.92 | 12.87 | 10.44 |

- Lowest per-species test median: Zebra Dove, 5.47 dB (16 kHz) and 3.54 dB (44.1 kHz).

## Power at ≥ 8 kHz (44.1 kHz edition)

Per clip, share of total FFT power at ≥ 8 kHz (8 kHz = Nyquist of the 16 kHz edition).

- Per-species median: 0.01% (Spotted Dove) to 2.13% (Scarlet-backed Flowerpecker); the other 14 species range 0.01–0.38%.
- Median spectral centroid: 708 Hz (Spotted Dove) to 6,560 Hz (Scarlet-backed Flowerpecker).
