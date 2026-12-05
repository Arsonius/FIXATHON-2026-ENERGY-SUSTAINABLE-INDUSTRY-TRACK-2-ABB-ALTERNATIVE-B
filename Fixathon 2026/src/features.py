"""Turn raw one-minute vibration snapshots into a compact feature table.

Usage:  .venv/bin/python src/features.py
Reads   data/XJTU-SY/<condition>/<bearing>/<n>.csv
Writes  data/features.csv  (one row per bearing x minute)
        data/spectra.json  (envelope spectra at a few points of life, for the dashboard)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

sys.path.insert(0, str(Path(__file__).parent))
from config import (CONDITIONS, EXTRACT_DIR, FEATURES_CSV, FS, SPECTRA_JSON,  # noqa: E402
                    fault_frequencies)

_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x and 2.x
BAND = signal.butter(4, [1000, 12000], btype="bandpass", fs=FS, output="sos")


def envelope_spectrum(x: np.ndarray):
    """Hilbert envelope of the band-passed signal and its amplitude spectrum."""
    y = signal.sosfiltfilt(BAND, x)
    env = np.abs(signal.hilbert(y))
    env -= env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env)))) * 2 / len(env)
    freqs = np.fft.rfftfreq(len(env), 1 / FS)
    return freqs, spec


def fault_energy(freqs, spec, f0, harmonics=3, tol=0.02):
    """Peak envelope amplitude near the first harmonics of f0, relative to
    the spectrum's local median (so it is a signal-to-noise ratio)."""
    total = 0.0
    for h in range(1, harmonics + 1):
        f = f0 * h
        m = (freqs > f * (1 - tol)) & (freqs < f * (1 + tol))
        ref = (freqs > f * 0.8) & (freqs < f * 1.2)
        if m.any():
            total += spec[m].max() / (np.median(spec[ref]) + 1e-12)
    return total / harmonics


def snapshot_features(x: np.ndarray, ff: dict) -> dict:
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    out = {
        "rms": rms,
        "peak": peak,
        "kurtosis": float(stats.kurtosis(x, fisher=False)),
        "crest": peak / (rms + 1e-12),
        "skew": float(stats.skew(x)),
    }
    f, s = envelope_spectrum(x)
    for name, f0 in ff.items():
        out[f"env_{name}"] = fault_energy(f, s, f0)
    # broad spectral bands (how vibration energy moves up in frequency)
    pxx_f, pxx = signal.welch(x, fs=FS, nperseg=4096)
    for lo, hi in [(0, 1000), (1000, 4000), (4000, 8000), (8000, 12800)]:
        m = (pxx_f >= lo) & (pxx_f < hi)
        out[f"band_{lo // 1000}_{hi // 1000}k"] = float(_trapz(pxx[m], pxx_f[m]))
    return out


def process_bearing(args):
    cond, bearing_dir = args
    ff = fault_frequencies(CONDITIONS[cond]["shaft_hz"])
    files = sorted(bearing_dir.glob("*.csv"), key=lambda p: int(p.stem))
    rows, spectra = [], {}
    n = len(files)
    keep_spec = {0, n // 2, int(n * 0.9), n - 1}
    for i, fp in enumerate(files):
        data = pd.read_csv(fp).to_numpy(dtype=float)
        row = {"condition": cond, "bearing": bearing_dir.name, "minute": int(fp.stem)}
        for ch, col in (("h", 0), ("v", 1)):
            for k, v in snapshot_features(data[:, col], ff).items():
                row[f"{ch}_{k}"] = v
        rows.append(row)
        if i in keep_spec:
            f, s = envelope_spectrum(data[:, 0])
            m = f <= 600
            spectra[int(fp.stem)] = {"f": np.round(f[m], 2).tolist(),
                                     "a": np.round(s[m], 5).tolist()}
    return bearing_dir.name, rows, spectra


def main():
    jobs = []
    for cond in CONDITIONS:
        cdir = EXTRACT_DIR / cond
        if not cdir.exists():
            continue
        for bdir in sorted(cdir.iterdir()):
            if bdir.is_dir() and any(bdir.glob("*.csv")):
                jobs.append((cond, bdir))
    if not jobs:
        sys.exit(f"No bearing folders found under {EXTRACT_DIR}")
    print(f"Processing {len(jobs)} bearings ...")
    all_rows, all_spectra = [], {}
    with ProcessPoolExecutor() as ex:
        for name, rows, spectra in ex.map(process_bearing, jobs):
            print(f"  {name}: {len(rows)} snapshots")
            all_rows += rows
            all_spectra[name] = spectra
    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows).sort_values(["bearing", "minute"])
    df.to_csv(FEATURES_CSV, index=False)
    SPECTRA_JSON.write_text(json.dumps(all_spectra))
    print(f"Wrote {FEATURES_CSV} ({len(df)} rows) and {SPECTRA_JSON}")


if __name__ == "__main__":
    main()
