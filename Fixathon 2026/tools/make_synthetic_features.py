"""Write a SYNTHETIC features.csv with the same columns as the real one, so the model and
dashboard can be tested before the Colab run finishes. These numbers are invented: never
present results computed from them as findings.

    .venv/bin/python tools/make_synthetic_features.py <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import TRUE_FAULT, fault_frequencies  # noqa: E402

LIVES = {"Bearing1_1": 123, "Bearing1_2": 161, "Bearing1_3": 158, "Bearing1_4": 122,
         "Bearing1_5": 52, "Bearing2_1": 491, "Bearing2_2": 161, "Bearing2_3": 533,
         "Bearing2_4": 42, "Bearing2_5": 339, "Bearing3_1": 2538, "Bearing3_2": 2496,
         "Bearing3_3": 371, "Bearing3_4": 1515, "Bearing3_5": 114}
COND = {"1": ("35Hz12kN", 35.0), "2": ("37.5Hz11kN", 37.5), "3": ("40Hz10kN", 40.0)}
FAULTS = ["outer_race", "inner_race", "ball", "cage"]

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)
rows, spectra = [], {}
for b, L in LIVES.items():
    cname, shaft = COND[b[7]]
    truth = TRUE_FAULT[b].lower()
    fault = next((f for f in FAULTS if f.replace("_", " ") in truth), "outer_race")
    onset = int(L * rng.uniform(0.55, 0.85))
    k = np.log(15) / max(L - onset, 1)          # reach ~15x damage at end of life
    for m in range(1, L + 1):
        grow = np.exp(k * max(m - onset, 0))
        row = {"condition": cname, "bearing": b, "minute": m}
        for ch in "hv":
            noise = rng.normal(1, 0.05)
            rms = 0.5 * noise * (1 + 0.6 * (grow - 1) ** 0.8)
            row[f"{ch}_rms"] = rms
            row[f"{ch}_peak"] = 2.0 * noise * grow * rng.uniform(0.9, 1.1)
            row[f"{ch}_kurtosis"] = 3 + 0.3 * (grow - 1) + rng.normal(0, 0.1)
            row[f"{ch}_crest"] = row[f"{ch}_peak"] / rms
            row[f"{ch}_skew"] = rng.normal(0, 0.05)
            for f in FAULTS:
                row[f"{ch}_env_{f}"] = rng.uniform(1.5, 2.5) * (grow if f == fault else 1)
            for band in ("0_1k", "1_4k", "4_8k", "8_12k"):
                row[f"{ch}_band_{band}"] = rms ** 2 * rng.uniform(0.2, 0.3)
        rows.append(row)
    ff = fault_frequencies(shaft)
    f = np.round(np.arange(0, 600, 0.78), 2)
    spectra[b] = {}
    for m in sorted({1, L // 2, int(L * 0.9), L}):
        sev = np.exp(k * max(m - onset, 0))
        a = 0.002 * rng.random(len(f))
        for h in (1, 2, 3):
            a += 0.02 * (sev - 1) / h * np.exp(-((f - h * ff[fault]) ** 2) / 2)
        spectra[b][str(m)] = {"f": f.tolist(), "a": np.round(a, 5).tolist()}

pd.DataFrame(rows).to_csv(out / "features.csv", index=False)
(out / "spectra.json").write_text(json.dumps(spectra))
print(f"Wrote SYNTHETIC test data to {out}")
