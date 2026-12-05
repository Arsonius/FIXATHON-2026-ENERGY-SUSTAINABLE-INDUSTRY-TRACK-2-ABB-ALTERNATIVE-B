"""Build colab/xjtu_features.ipynb from the code in src/.

Run after editing src/config.py or src/features.py:
    .venv/bin/python tools/build_colab.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "colab" / "xjtu_features.ipynb"

PARTS = {  # Google Drive file ids from the dataset authors' shared folder
    "01": "1ATvZuD6j3bPxhyR07Zm-PURmOC4b4uRn",
    "02": "162KvWNIpBGtd7EDWo4yP1j5XsaoNHOYU",
    "03": "1NvzrGW-KOSy48OZmiFxlE3TPV4CKAcw0",
    "04": "1VuQ5-mK11p1S2pTxUZaH_IxOwUlsmN0S",
    "05": "1WH4OU4MLaMGQkbh6DghxPA5Dwvsq8tEf",
    "06": "1wzQzQUx6-J8DuGczT81OkrkTgOUwL-I_",
}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.strip("\n")}


cells = [
    md("""
# XJTU-SY bearings → feature table (runs in Colab, not on your laptop)

This notebook downloads the XJTU-SY run-to-failure bearing dataset (~4.2 GB compressed)
**onto Google's Colab machine**, turns every one-minute vibration snapshot into a few
numbers (vibration level, spikiness, energy at each bearing-fault frequency), and gives you
back two small files:

* `features.csv` — one row per bearing per minute (a few MB)
* `spectra.json` — envelope spectra at four points in each bearing's life, for the dashboard

Put both files in the project's `data/` folder. Everything after this step runs locally.

**How to run:** `Runtime → Run all`. Expect roughly 30–60 minutes in total; the
feature step prints progress per bearing. Colab's free disk (~70+ GB) is plenty.

Dataset: Wang, Lei, Li, Li, *A Hybrid Prognostics Approach for Estimating Remaining Useful
Life of Rolling Element Bearings*, IEEE Trans. Reliability 69(1), 2020 — please cite it.
"""),
    md("## 1. Tools"),
    code("""
!apt-get -qq install -y unrar > /dev/null
!pip -q install gdown
import os, pathlib
os.makedirs('/content/raw', exist_ok=True)
os.makedirs('/content/extract', exist_ok=True)
os.makedirs('/content/out', exist_ok=True)
"""),
    md("""
## 2. Download the six archive parts (onto Colab)

If a part fails with *"Too many users have viewed or downloaded this file"*, Google Drive is
rate-limiting the public link. Fallback: open the
[dataset folder](https://drive.google.com/drive/folders/1_ycmG46PARiykt82ShfnFfyQsaXv3_VK),
right-click **XJTU-SY_Bearing_Datasets → Organize → Add shortcut** and put it anywhere in
My Drive, set `USE_DRIVE_MOUNT = True` below and re-run this cell. The cell searches your
Drive for the six `.rar` parts itself, so the exact folder doesn't matter. ("Shared with me"
alone is not enough: Colab only sees My Drive, which is why the shortcut is needed.)
"""),
    code(f"""
USE_DRIVE_MOUNT = False
PARTS = {json.dumps(PARTS, indent=4)}

def find_parts(root='/content/drive/MyDrive', max_depth=6):
    \"\"\"Walk My Drive (following shortcuts) and return {{part: path}} for the .rar parts.\"\"\"
    found, base = {{}}, root.rstrip('/').count('/')
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        if dirpath.count('/') - base >= max_depth:
            dirnames[:] = []
        for f in filenames:
            if f.startswith('XJTU-SY_Bearing_Datasets.part') and f.endswith('.rar'):
                found.setdefault(f[-6:-4], os.path.join(dirpath, f))
        if len(found) == len(PARTS):
            break
    return found

if USE_DRIVE_MOUNT:
    import shutil
    from google.colab import drive
    # force_remount: shortcuts added after the first mount don't show up otherwise
    drive.mount('/content/drive', force_remount=True)
    found = find_parts()
    if len(found) < len(PARTS):   # shortcut targets also live here in Colab's Drive mount
        found = {{**find_parts('/content/drive/.shortcut-targets-by-id'), **found}}
    print('Found in your Drive:', *sorted(found.values()), sep='\\n  ')
    if len(found) < len(PARTS):
        print('Not all parts found. What Colab can see:')
        !ls -la /content/drive/MyDrive/
        !for d in /content/drive/MyDrive/Data*; do echo "== $d"; ls "$d" | head; done
    for part, src in sorted(found.items()):
        dest = f'/content/raw/XJTU-SY_Bearing_Datasets.part{{part}}.rar'
        if not os.path.exists(dest):
            print('copying', src); shutil.copy(src, dest)
else:
    import gdown
    for part, fid in PARTS.items():
        dest = f'/content/raw/XJTU-SY_Bearing_Datasets.part{{part}}.rar'
        if os.path.exists(dest) and os.path.getsize(dest) > 600e6:
            print('already have', dest); continue
        gdown.download(id=fid, output=dest, quiet=False)

!ls -la /content/raw
missing = [p for p in PARTS if not os.path.exists(f'/content/raw/XJTU-SY_Bearing_Datasets.part{{p}}.rar')]
assert not missing, f'Missing parts: {{missing}} - see the fallback note above'
"""),
    md("## 3. Unpack (then delete the archives to free Colab disk)"),
    code("""
!unrar x -o+ -idq /content/raw/XJTU-SY_Bearing_Datasets.part01.rar /content/extract/
!rm -f /content/raw/*.rar
DATA_DIR = '/content/extract/XJTU-SY_Bearing_Datasets'

EXPECTED = {'Bearing1_1': 123, 'Bearing1_2': 161, 'Bearing1_3': 158, 'Bearing1_4': 122,
            'Bearing1_5': 52, 'Bearing2_1': 491, 'Bearing2_2': 161, 'Bearing2_3': 533,
            'Bearing2_4': 42, 'Bearing2_5': 339, 'Bearing3_1': 2538, 'Bearing3_2': 2496,
            'Bearing3_3': 371, 'Bearing3_4': 1515, 'Bearing3_5': 114}
for cond in sorted(os.listdir(DATA_DIR)):
    if not os.path.isdir(f'{DATA_DIR}/{cond}'):
        continue   # e.g. the dataset's Introduction PDF
    for b in sorted(os.listdir(f'{DATA_DIR}/{cond}')):
        n = len([f for f in os.listdir(f'{DATA_DIR}/{cond}/{b}') if f.endswith('.csv')])
        flag = '' if n == EXPECTED.get(b) else f'   <-- expected {EXPECTED.get(b)}'
        print(f'{cond:12s} {b:11s} {n:5d} snapshots{flag}')
"""),
    md("## 4. Feature code (same as `src/config.py` and `src/features.py` in the project)"),
    code("%%writefile /content/config.py\n" + (SRC / "config.py").read_text()),
    code("%%writefile /content/features.py\n" + (SRC / "features.py").read_text()),
    md("## 5. Extract features (the long step)"),
    code("""
%cd /content
!XJTU_DATA_DIR=/content/extract/XJTU-SY_Bearing_Datasets XJTU_OUT_DIR=/content/out python features.py
"""),
    md("## 6. Quick look: vibration level over each bearing's life"),
    code("""
import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv('/content/out/features.csv')
fig, axes = plt.subplots(3, 5, figsize=(18, 8))
for ax, (b, g) in zip(axes.flat, df.groupby('bearing')):
    ax.plot(g.minute, g.h_rms, lw=0.8, label='horizontal')
    ax.plot(g.minute, g.v_rms, lw=0.8, label='vertical')
    ax.set_title(f'{b} ({len(g)} min)'); ax.set_xlabel('minute')
axes.flat[0].legend(); plt.tight_layout(); plt.show()
print(df.shape)
"""),
    md("## 7. Download the results to your computer (a few MB)"),
    code("""
!cd /content/out && zip -q xjtu_features.zip features.csv spectra.json && ls -la
from google.colab import files
files.download('/content/out/xjtu_features.zip')
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": [], "name": "xjtu_features.ipynb"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1))
print(f"Wrote {OUT}")
