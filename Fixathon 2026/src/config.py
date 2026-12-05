"""Shared constants for the XJTU-SY bearing pipeline."""
import os
from pathlib import Path

# Paths can be overridden with environment variables (used by the Colab notebook,
# where the raw data lives on Google's machine instead of this computer).
ROOT = Path(__file__).resolve().parents[1]
EXTRACT_DIR = Path(os.environ.get("XJTU_DATA_DIR", ROOT / "data" / "XJTU-SY"))
OUT_DIR = Path(os.environ.get("XJTU_OUT_DIR", ROOT / "data"))
FEATURES_CSV = OUT_DIR / "features.csv"
SPECTRA_JSON = OUT_DIR / "spectra.json"
RESULTS_DIR = ROOT / "results"
DASHBOARD_DATA = ROOT / "dashboard" / "data.js"

FS = 25_600          # Hz, sampling rate
N_SAMPLES = 32_768   # samples per snapshot (1.28 s)
SNAPSHOT_MIN = 1     # one snapshot per minute

# Operating conditions (folder name -> shaft speed in Hz, radial load kN)
CONDITIONS = {
    "35Hz12kN": {"id": 1, "shaft_hz": 35.0, "load_kn": 12},
    "37.5Hz11kN": {"id": 2, "shaft_hz": 37.5, "load_kn": 11},
    "40Hz10kN": {"id": 3, "shaft_hz": 40.0, "load_kn": 10},
}

# LDK UER204 geometry (from the dataset authors' paper)
N_BALLS = 8
BALL_D = 7.92     # mm
PITCH_D = 34.55   # mm


def fault_frequencies(shaft_hz: float) -> dict:
    """Characteristic bearing defect frequencies (contact angle 0)."""
    r = BALL_D / PITCH_D
    return {
        "outer_race": N_BALLS / 2 * shaft_hz * (1 - r),
        "inner_race": N_BALLS / 2 * shaft_hz * (1 + r),
        "ball": PITCH_D / (2 * BALL_D) * shaft_hz * (1 - r ** 2),
        "cage": shaft_hz / 2 * (1 - r),
    }


# Fault element observed by the dataset authors after each test (ground truth
# for checking the fault-type explanation; it is NOT used to train anything).
TRUE_FAULT = {
    "Bearing1_1": "Outer race", "Bearing1_2": "Outer race", "Bearing1_3": "Outer race",
    "Bearing1_4": "Cage", "Bearing1_5": "Inner race, outer race",
    "Bearing2_1": "Inner race", "Bearing2_2": "Outer race", "Bearing2_3": "Cage",
    "Bearing2_4": "Outer race", "Bearing2_5": "Outer race",
    "Bearing3_1": "Outer race", "Bearing3_2": "Inner race, ball, cage, outer race",
    "Bearing3_3": "Inner race", "Bearing3_4": "Inner race", "Bearing3_5": "Outer race",
}
