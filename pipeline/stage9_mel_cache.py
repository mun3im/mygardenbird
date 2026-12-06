"""On-disk cache of un-augmented log-mel spectrograms for Stage 9.

Stage 9 used to decode each WAV and compute its mel spectrogram on every
epoch, on the CPU, which starves the GPU (especially at 44.1 kHz). The
log-mel up to and including power_to_db is deterministic, so it is computed
once per clip and stored as .npy; SpecAugment masking, crop/pad,
percentile normalisation and model preprocessing still run per sample on
every epoch, exactly as before, so training sees bit-identical inputs.

Cache layout (kept outside Dropbox by default):
    <cache_root>/<fingerprint>/meta.json        feature parameters
    <cache_root>/<fingerprint>/manifest.json    abspath -> [size, mtime_ns, npy name]
    <cache_root>/<fingerprint>/<sha1>.npy

<fingerprint> hashes every parameter that changes the output (sample rate,
n_fft, hop, n_mels, clip length, librosa/numpy versions), so a different
config gets its own directory instead of reusing stale arrays.

Validity is checked at the start of every run (ensure_cached): each clip's
current size + mtime is compared with the manifest, the .npy must exist
and load with the expected shape; anything missing or stale is recomputed.

This module deliberately imports only numpy/librosa so spawned worker
processes start fast and never initialise TensorFlow.
"""
import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

DEFAULT_CACHE_ROOT = os.path.expanduser("~/mygardenbird_cache/stage9_mel")
CACHE_VERSION = 1


def _params_fingerprint(params):
    import librosa
    full = dict(params, librosa=librosa.__version__, numpy=np.__version__,
                version=CACHE_VERSION)
    blob = json.dumps(full, sort_keys=True).encode()
    return hashlib.sha1(blob).hexdigest()[:16], full


def compute_log_mel(path, sr, n_fft, hop_length, n_mels, target_len):
    """Exactly the deterministic part of Stage 9's load + audio_to_melspec."""
    import librosa
    audio, _ = librosa.load(path, sr=sr, duration=3.0)
    if len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    else:
        audio = audio[:target_len]
    audio = audio.astype(np.float32)
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, fmin=0.0, fmax=sr // 2,
        center=True, pad_mode='constant')
    return librosa.power_to_db(mel, top_db=None).astype(np.float32)


def _atomic_save_npy(arr, dest):
    d = os.path.dirname(dest)
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".npy.tmp")
    with os.fdopen(fd, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, dest)


def _worker(job):
    path, dest, p = job
    arr = compute_log_mel(path, p["sr"], p["n_fft"], p["hop_length"],
                          p["n_mels"], p["target_len"])
    _atomic_save_npy(arr, dest)
    st = os.stat(path)
    return path, [st.st_size, st.st_mtime_ns, os.path.basename(dest)], arr.shape


class MelCache:
    def __init__(self, sr, n_fft, hop_length, n_mels, target_len,
                 cache_root=DEFAULT_CACHE_ROOT):
        self.params = dict(sr=int(sr), n_fft=int(n_fft), hop_length=int(hop_length),
                           n_mels=int(n_mels), target_len=int(target_len))
        fp, full = _params_fingerprint(self.params)
        self.dir = os.path.join(cache_root, fp)
        os.makedirs(self.dir, exist_ok=True)
        meta = os.path.join(self.dir, "meta.json")
        if not os.path.isfile(meta):
            with open(meta, "w") as f:
                json.dump(full, f, indent=2)
        self.manifest_path = os.path.join(self.dir, "manifest.json")
        self.manifest = {}
        if os.path.isfile(self.manifest_path):
            try:
                with open(self.manifest_path) as f:
                    self.manifest = json.load(f)
            except (OSError, ValueError):
                self.manifest = {}  # corrupt manifest -> rebuild entries
        self.expected_shape = None

    def npy_path(self, path):
        return os.path.join(self.dir, hashlib.sha1(os.path.abspath(path).encode()).hexdigest() + ".npy")

    def _valid(self, path):
        ent = self.manifest.get(os.path.abspath(path))
        if not ent:
            return False
        try:
            st = os.stat(path)
        except OSError:
            return False
        if [st.st_size, st.st_mtime_ns] != ent[:2]:
            return False
        npy = os.path.join(self.dir, ent[2])
        if not os.path.isfile(npy):
            return False
        try:
            arr = np.load(npy, mmap_mode="r")
        except (OSError, ValueError):
            return False
        if self.expected_shape is None:
            self.expected_shape = tuple(arr.shape)
        return tuple(arr.shape) == self.expected_shape and arr.dtype == np.float32

    def ensure_cached(self, paths, workers=None):
        """Validate every clip; (re)compute missing/stale ones. Returns counts."""
        paths = [os.path.abspath(p) for p in paths]
        stale = [p for p in paths if not self._valid(p)]
        if stale:
            workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
            jobs = [(p, self.npy_path(p), self.params) for p in stale]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                for i, (p, ent, shape) in enumerate(ex.map(_worker, jobs, chunksize=16), 1):
                    self.manifest[p] = ent
                    if self.expected_shape is None:
                        self.expected_shape = tuple(shape)
                    if i % 500 == 0 or i == len(jobs):
                        print(f"  mel cache: computed {i}/{len(jobs)}", flush=True)
            fd, tmp = tempfile.mkstemp(dir=self.dir, suffix=".json.tmp")
            with os.fdopen(fd, "w") as f:
                json.dump(self.manifest, f)
            os.replace(tmp, self.manifest_path)
        return len(paths) - len(stale), len(stale)

    def load(self, path):
        ent = self.manifest[os.path.abspath(path)]
        return np.load(os.path.join(self.dir, ent[2]))
