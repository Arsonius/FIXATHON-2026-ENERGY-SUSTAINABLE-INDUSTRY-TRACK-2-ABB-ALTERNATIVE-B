# Bearing Health Monitor — Fixathon 2026, Track 2 (ABB), Alternative B

**Team A Bearing Bear:** Ziyi (Avery) Guo · Wilbert Fischer · Jinhui (Hazel) Li
(MSc Data Science, Statistics and Decision Analysis, Stockholm University)

Predictive maintenance on the XJTU-SY run-to-failure bearings: early warning, a four-light
operator status, the likely failing part, remaining life with an uncertainty range, and a
comparison of condition-based vs. fixed-schedule replacement on life used, breakdowns and cost.

## What's in this folder

| Folder / file | What it is |
|---|---|
| `colab/xjtu_features.ipynb` | Feature extraction, run in Google Colab so the raw data (~4.2 GB) never touches this computer |
| `src/` | `features.py` (vibration features), `model.py` (damage level, warnings, status, remaining life, policy comparison), `config.py` |
| `data/` | Feature table from Colab (`features.csv`, `spectra.json`) |
| `results/` | Model output: `metrics.json`, `predictions.csv` |
| `dashboard/` | The three web pages, `data.js` (model output they all read) and `chart.umd.min.js` (Chart.js 4.4.1, so the pages work offline) |
| `publish/` | Web copy built by `tools/build_publish.sh` (the full report becomes `index.html`) |
| `slides/` | Pitch deck in the organizers' 6-slide format: `A Bearing Bear_Energy_Track2.key` / `.pptx`. `Bearing_Health_Monitor_Fixathon2026.pptx` is the earlier 17-slide version |
| `Demo Video/` | `ABearingBear_Energy_Track2_demo.mp4` with subtitles (`.srt`) |
| `tools/` | `build_colab.py`, `build_publish.sh`, `make_synthetic_features.py` |

## Steps

1. **Features in Colab.**
   Upload `colab/xjtu_features.ipynb` to <https://colab.research.google.com>, then
   *Runtime → Run all* (~30–60 min). Unzip the downloaded `xjtu_features.zip` into `data/`.
2. **Model** (about a minute):
   ```bash
   .venv/bin/python src/model.py
   ```
   Writes `results/metrics.json`, `results/predictions.csv` and `dashboard/data.js`.
3. **Web pages** (no internet needed):
   ```bash
   python3 -m http.server 8765 --directory dashboard
   ```
   then open one of the three pages:
   * <http://localhost:8765/full-report.html> — **Full report**, with the sustainability interpretation
   * <http://localhost:8765/results-at-a-glance.html> — **Results at a glance**, for stakeholders
   * <http://localhost:8765/operator-analyst-view.html> — **Operator/Analyst view**: replay any bearing, plus the technical checks
4. **Web copy** (optional, for hosting):
   ```bash
   sh tools/build_publish.sh
   ```
   Rebuilds `publish/`: `full-report.html` becomes `index.html` and links are rewritten to match.
   The web copy loads Chart.js from the CDN; the local pages use `dashboard/chart.umd.min.js`.

Every number on the pages is computed live from `data.js`. Shares of life are rounded down on all
three pages, so the same metric shows the same number everywhere.

## How it works

| Step | What it does | Where |
|---|---|---|
| Features | Per one-minute snapshot: RMS, peak, kurtosis, crest, and envelope-spectrum strength at the outer-race, inner-race, ball and cage fault frequencies | `src/features.py` |
| Damage | Peak vibration in g, causal 5-minute median. Placed on a 0–1 scale from the bearing's own healthy level to the failure level (median damage at failure of the other bearings, ≈ 30 g) | `src/model.py` |
| Early warning | Vibration > its own normal + 3σ (and ≥ 20 % up) for 3 minutes in a row | `src/model.py` |
| Operator status | All good → Watch (early warning) → Plan replacement (half the replacement threshold) → Replace now (threshold θ learned from the other 14 bearings: fewest failures, then most life used; a call must come ≥ 3 min before failure to count) | `src/model.py` |
| Failing part | Named from the energy at each part's fault frequency | `src/model.py` |
| Remaining life | Shown as information only. Three methods scored leave-one-bearing-out: age-only baseline, damage-trend extrapolation, gradient-boosted quantile regression; ranges widened by errors on other bearings | `src/model.py` |
| Life extension | Fixed schedule (replace at the shortest life seen in that condition) vs. replace when the monitor says so: share of life used and failures | `src/model.py` |
| Cost | Cost per bearing-life for the monitor, the fixed schedule, a schedule re-tuned for each breakdown-cost ratio, and replacing at rated life (L10) | `dashboard/full-report.html` (Finding 7) |

**Live data vs. replay.** The monitor is designed to run on live sensor data from working machines,
updating the status each minute. We have no access to live plant data, so all results come from
recorded lab tests replayed minute by minute. Each status uses only the readings up to that minute,
so the replay is a fair test of the method, but behaviour on real plant data is not yet shown.

## Results on the real data (all 15 bearings, leave-one-bearing-out)

| | Fixed schedule | Monitor |
|---|---|---|
| Average share of life used | 36 % | 81 % (2.2× more work per bearing) |
| Failed in service (or call too late) | 3 of 15 | 2 of 15 |
| Life used, the 11 bearings neither lost | 19 % | 82 % |

* **Early warning:** 14 of 15 bearings warned; median lead 98 minutes (55 % of life).
* **Failing part:** right part on 10 of the 12 bearings it named; no clear call on 3.
* **Remaining life** is rough: the learned model's error averages 33 % of life (age-only: 75 %),
  and its 80 % range contains the actual value 54 % of the time. That's why the replacement
  call does not depend on it.
* **Rated life (ISO 281 L10, Lei et al. 2019):** 10 of 15 bearings failed before the low end of
  their rating, 3 outlived the high end.
* **Cost:** the monitor is the cheapest policy once a breakdown costs at least 2× a planned swap:
  13 % cheaper than the best re-tuned schedule at 2×, 46–59 % at 5–20×.
* **The monitor's two misses:** Bearing 1_4 (cage fracture, no build-up in smoothed vibration) and
  Bearing 1_5 (called 2 minutes before failure, under the 3-minute reaction time).

All thresholds sit at the top of `src/model.py`. If you edit `src/features.py` or
`src/config.py`, rebuild the notebook with `.venv/bin/python tools/build_colab.py`.

## Testing without the real data

`tools/make_synthetic_features.py <dir>` writes an invented feature table with the right
columns. Run the model on it with a banner so it can't be mistaken for results:

```bash
XJTU_OUT_DIR=/tmp/synth .venv/bin/python src/model.py --label "SYNTHETIC TEST DATA"
```

Then delete `results/` and `dashboard/data.js` before the real run.

## Limits

* Accelerated lab tests: lives are minutes to hours. Read results as shares of life.
* Constant speed and load; next step is Paderborn University's changing-load dataset.
* Replayed recordings, not live plant data (see above).
* 15 bearings of one type. Field validation is needed before operational use.
* "Failure" in the dataset is a test-stop rule (10× the normal peak vibration), not seizure.
* Sudden faults with no build-up (like the cage fracture in 1_4) can still surprise.
* The ball and outer-race fault lines partly overlap (3× ball ≈ 2× outer race).

## Data

* Wang, B., Lei, Y., Li, N., & Li, N. (2020). A hybrid prognostics approach for estimating remaining
  useful life of rolling element bearings. *IEEE Transactions on Reliability, 69*(1), 401–412.
* Lei, Y., Han, T., Wang, B., Li, N., Yan, T., & Yang, J. (2019). XJTU-SY rolling element bearing
  accelerated life test datasets: a tutorial. *Journal of Mechanical Engineering, 55*(16), 1–6.

The full reference list is in section 10 of the full report.
