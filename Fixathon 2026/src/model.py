"""Health indicator, early warning, replacement decision, remaining-life estimates and a
maintenance-policy comparison for the XJTU-SY bearings.

Usage:  .venv/bin/python src/model.py [--label "TEXT SHOWN AS A BANNER"]
Reads   data/features.csv, data/spectra.json   (from the Colab notebook)
Writes  results/metrics.json, results/predictions.csv, dashboard/data.js

Everything is *causal*: what is shown at minute t only uses snapshots up to t.
Everything learned (failure level, replacement threshold, remaining-life models and
their uncertainty) is learned WITHOUT the bearing it is applied to
(leave-one-bearing-out), so the dashboard shows honest out-of-sample behaviour.

Design, in one paragraph: damage = peak vibration in g (smoothed). Bearings in this
dataset fail at a fairly consistent absolute level (~20-40 g) even though their healthy
levels differ (2-8 g), so each bearing's damage is placed on a 0..1 scale between its
own healthy level and the failure level learned from the other bearings. The operator
status is driven by that scale (with a replacement threshold learned from the other
bearings), not by remaining-life estimates: remaining life is shown as extra
information with a calibrated range, because on this data it is the least reliable part.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).parent))
from config import (CONDITIONS, DASHBOARD_DATA, FEATURES_CSV, RESULTS_DIR,  # noqa: E402
                    SPECTRA_JSON, TRUE_FAULT, fault_frequencies)

# ---- tunable settings (all in minutes of the accelerated test) -------------
BASELINE_N = 10        # first minutes of each bearing = its own "normal" reference
SMOOTH = 5             # causal rolling median over the last N snapshots
ALARM_K = 3.0          # early warning when vibration level > baseline + K std ...
ALARM_MIN_RATIO = 1.2  # ... and at least 20 % above normal
ALARM_CONSEC = 3       # ... for this many minutes in a row
THETA_GRID = np.round(np.arange(0.30, 0.96, 0.05), 2)  # candidate replacement thresholds
PLAN_SHARE = 0.5       # "Plan maintenance" at half the replacement threshold
MARGIN_MIN = 3         # a replacement call only counts if it comes >= this many minutes
                       # before failure (time to actually act on it)
TREND_WIN = 30         # trend fit uses at most the last N minutes since the warning
TREND_MIN = 5          # and needs at least N minutes of post-warning data
SLOPE_WIN = 10         # window for the "how fast is it changing" feature
FAULT_RATIO_MIN = 3.0  # a fault frequency must be 3x its normal level to be named
Z80 = 1.2816           # 80 % interval
GBR = dict(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
           random_state=0)
FAULTS = ["outer_race", "inner_race", "ball", "cage"]
METHODS = ["age", "trend", "learned"]
METHOD_LABEL = {"age": "Age only (baseline)", "trend": "Damage trend extrapolation",
                "learned": "Learned model (gradient boosting)"}
STATUS = ["OK", "Watch", "Plan maintenance", "Replace now"]


# ---------------------------------------------------------------------------
# 1. Per-bearing health signals (no learning, purely causal)
# ---------------------------------------------------------------------------
def causal_smooth(s: pd.Series) -> pd.Series:
    return s.rolling(SMOOTH, min_periods=1).median()


def health_signals(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("minute").reset_index(drop=True)
    base = g.iloc[:BASELINE_N]
    out = pd.DataFrame({"bearing": g.bearing, "condition": g.condition, "minute": g.minute})

    rms_ratio = np.maximum(g.h_rms / base.h_rms.mean(), g.v_rms / base.v_rms.mean())
    out["rms_ratio"] = causal_smooth(rms_ratio)
    out["peak_g"] = causal_smooth(np.maximum(g.h_peak, g.v_peak))
    out["log_d"] = np.log(out.peak_g.clip(1e-3))                 # damage indicator
    base_log = float(np.log(np.median(np.maximum(base.h_peak, base.v_peak))))
    out["peak_ratio"] = out.peak_g / np.exp(base_log)
    out["kurt"] = causal_smooth(np.maximum(g.h_kurtosis, g.v_kurtosis))
    for f in FAULTS:
        env = np.maximum(g[f"h_env_{f}"], g[f"v_env_{f}"])
        out[f"fr_{f}"] = causal_smooth(env) / env.iloc[:BASELINE_N].mean()

    # early warning: vibration level clearly above this bearing's own normal
    base_std = rms_ratio.iloc[:BASELINE_N].std()
    thr = 1 + max(ALARM_K * base_std, ALARM_MIN_RATIO - 1)
    above = (out.rms_ratio > thr).astype(int)
    run = above.groupby((above == 0).cumsum()).cumsum()
    hits = np.flatnonzero(run.to_numpy() >= ALARM_CONSEC)
    hits = hits[hits >= BASELINE_N]
    onset_idx = int(hits[0]) if len(hits) else None
    out["alarm"] = False
    if onset_idx is not None:
        out.loc[onset_idx:, "alarm"] = True

    # local slope of the damage indicator (per minute), causal
    y = out.log_d.to_numpy()
    slope = np.zeros(len(y))
    for i in range(len(y)):
        lo = max(0, i - SLOPE_WIN + 1)
        if i - lo >= 2:
            slope[i] = np.polyfit(np.arange(lo, i + 1), y[lo:i + 1], 1)[0]
    out["slope"] = slope
    out["life"] = int(g.minute.max())
    out["true_rul"] = out.life - out.minute
    onset_min = int(out.minute[onset_idx]) if onset_idx is not None else None
    out["since_onset"] = (out.minute - (onset_min or 0)).where(out.alarm, 0)
    out["cond_id"] = CONDITIONS[g.condition.iloc[0]]["id"]
    out["max_fr"] = np.log(out[[f"fr_{f}" for f in FAULTS]].max(axis=1).clip(1e-3))
    out.attrs.update(onset_minute=onset_min, base_log=base_log)
    return out


def damage_frac(h: pd.DataFrame, fail_log: float) -> np.ndarray:
    """0 = this bearing's healthy level, 1 = the failure level (log scale)."""
    return ((h.log_d - h.attrs["base_log"]) / (fail_log - h.attrs["base_log"])).to_numpy()


def status_codes(h, frac, theta):
    s = np.zeros(len(h), dtype=int)
    s[h.alarm.to_numpy()] = 1
    s[frac >= PLAN_SHARE * theta] = np.maximum(s[frac >= PLAN_SHARE * theta], 2)
    s[frac >= theta] = 3
    return s


def choose_theta(train_hs, fail_log):
    """Replacement threshold that, on the training bearings, avoids the most in-service
    failures first and then uses the most bearing life."""
    best = None
    for th in THETA_GRID:
        fails, used = 0, []
        for h in train_hs:
            hit = np.flatnonzero(damage_frac(h, fail_log) >= th)
            if len(hit) and h.minute.iloc[hit[0]] <= h.life.iloc[0] - MARGIN_MIN:
                used.append(h.minute.iloc[hit[0]] / h.life.iloc[0])
            else:
                fails += 1
                used.append(1.0)
        score = (fails, -float(np.mean(used)))
        if best is None or score < best[0]:
            best = (score, float(th))
    return best[1]


# ---------------------------------------------------------------------------
# 2. Remaining-life methods
# ---------------------------------------------------------------------------
def trend_rul(h: pd.DataFrame, fail_log: float, cap: float):
    """Fit log(damage) ~ a + b*t since the warning and extrapolate to the failure level."""
    n = len(h)
    mid, lo, hi, dbl = (np.full(n, np.nan) for _ in range(4))
    if h.attrs["onset_minute"] is None:
        return mid, lo, hi, dbl
    t = h.minute.to_numpy(float)
    y = h.log_d.to_numpy()
    start = int(np.argmax(h.alarm.to_numpy()))
    for i in range(start, n):
        a = max(start, i - TREND_WIN + 1)
        if i - a + 1 < TREND_MIN:
            continue
        x, yy = t[a:i + 1], y[a:i + 1]
        b, c = np.polyfit(x, yy, 1)
        resid = yy - (b * x + c)
        sxx = ((x - x.mean()) ** 2).sum()
        se = np.sqrt((resid ** 2).sum() / max(len(x) - 2, 1) / sxx) if sxx > 0 else np.inf
        gap = fail_log - (b * t[i] + c)
        if gap <= 0:
            mid[i] = lo[i] = hi[i] = 0.0
            continue
        if b <= 1e-6:
            continue                     # no rising trend -> no estimate
        mid[i] = min(gap / b, cap)
        lo[i] = min(gap / (b + Z80 * se), cap)
        b_low = b - Z80 * se
        hi[i] = cap if b_low <= 1e-6 else min(gap / b_low, cap)
        dbl[i] = np.log(2) / b
    return mid, lo, hi, dbl


LEARN_COLS = ["log_d", "frac", "rms_ratio", "kurt", "slope", "since_onset", "minute",
              "cond_id", "max_fr"]


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, alphas=(0.5,)):
    tr = train[train.alarm]
    mask = test.alarm.to_numpy()
    out = [np.full(len(test), np.nan) for _ in alphas]
    if len(tr) < 20 or not mask.any():
        return out
    for k, a in enumerate(alphas):
        m = GradientBoostingRegressor(loss="quantile", alpha=a, **GBR)
        m.fit(tr[LEARN_COLS], np.log1p(tr.true_rul))
        out[k][mask] = np.expm1(m.predict(test.loc[mask, LEARN_COLS])).clip(0)
    return out


def widen(mid, lo, hi, resid):
    """Widen an 80 % range using errors measured on other bearings (log scale)."""
    if len(resid) < 20:
        return lo, hi
    q10, q90 = np.percentile(resid, [10, 90])
    return (np.fmin(lo, np.expm1(np.log1p(mid) + q10).clip(0)),
            np.fmax(hi, np.expm1(np.log1p(mid) + q90)))


def likely_fault(h):
    fr = h[[f"fr_{f}" for f in FAULTS]].to_numpy()
    idx = fr.argmax(axis=1)
    idx[fr.max(axis=1) < FAULT_RATIO_MIN] = -1
    return idx


# ---------------------------------------------------------------------------
# 3. Main pipeline
# ---------------------------------------------------------------------------
def run(label: str | None):
    feats = pd.read_csv(FEATURES_CSV)
    spectra = json.loads(SPECTRA_JSON.read_text()) if SPECTRA_JSON.exists() else {}
    hs = {b: health_signals(g) for b, g in feats.groupby("bearing")}
    bearings = sorted(hs)
    life = {b: int(hs[b].life.iloc[0]) for b in bearings}
    cond = {b: hs[b].condition.iloc[0] for b in bearings}
    end_log = {b: float(hs[b].log_d.iloc[-1]) for b in bearings}   # damage at failure

    def fail_level(excl):
        return float(np.median([end_log[o] for o in bearings if o not in excl]))

    print(f"Fitting leave-one-bearing-out models for {len(bearings)} bearings ...")
    rows = []
    for b in bearings:
        others = [o for o in bearings if o != b]
        same = [o for o in others if cond[o] == cond[b]] or others
        lives = np.array([life[o] for o in same])
        typical = float(lives.mean())
        fail_log = fail_level({b})
        theta = choose_theta([hs[o] for o in others], fail_log)
        h = hs[b]
        for o in bearings:                       # frac for learned-model features
            hs[o]["frac"] = damage_frac(hs[o], fail_log)
        t = h.minute.to_numpy(float)

        # (a) age only: typical life of the other bearings in the same condition
        est = {"age": (np.clip(typical - t, 0, None), np.clip(lives.min() - t, 0, None),
                       np.clip(lives.max() - t, 0, None))}

        # (b) trend extrapolation, range widened by its errors on the other bearings
        tm, tl, th, dbl = trend_rul(h, fail_log, cap=3 * typical)
        resid = []
        for o in others:
            om = trend_rul(hs[o], fail_log, cap=3 * life[o])[0]
            ok = ~np.isnan(om)
            resid.append(np.log1p(hs[o].true_rul.to_numpy()[ok]) - np.log1p(om[ok]))
        tl, th = widen(tm, tl, th, np.concatenate(resid))
        est["trend"] = (tm, tl, th)

        # (c) learned quantile model, range widened by nested held-out errors
        train = pd.concat([hs[o] for o in others], ignore_index=True)
        lm, ll, lh = fit_predict(train, h, alphas=(0.5, 0.1, 0.9))
        lo_, mid_, hi_ = np.sort(np.vstack([ll, lm, lh]), axis=0)
        resid = []
        for o in others:
            inner = pd.concat([hs[x] for x in others if x != o], ignore_index=True)
            om = fit_predict(inner, hs[o])[0]
            ok = ~np.isnan(om)
            resid.append(np.log1p(hs[o].true_rul.to_numpy()[ok]) - np.log1p(om[ok]))
        lo_, hi_ = widen(mid_, lo_, hi_, np.concatenate(resid))
        est["learned"] = (mid_, lo_, hi_)

        h = h.copy()
        h.attrs.update(hs[b].attrs)
        h["frac"] = damage_frac(h, fail_log)
        for m in METHODS:
            h[f"{m}_mid"], h[f"{m}_lo"], h[f"{m}_hi"] = est[m]
        h["doubling_min"] = dbl
        h["likely_fault"] = likely_fault(h)
        h["status"] = status_codes(h, h.frac.to_numpy(), theta)
        h.attrs.update(typical=typical, fail_log=fail_log, theta=theta)
        rows.append(h)
        print(f"  {b}: failure level {np.exp(fail_log):.1f} g, replace at {theta:.2f} "
              f"of the way there")

    allp = pd.concat(rows, ignore_index=True)

    # ---- remaining-life method comparison on post-warning minutes -------------
    post = allp[allp.alarm]
    metrics = {}
    for m in METHODS:
        avail = post[f"{m}_mid"].notna()
        p = post[avail]
        err = (p[f"{m}_mid"] - p.true_rul).abs()
        has = len(p) > 0
        metrics[m] = {
            "label": METHOD_LABEL[m],
            "availability": float(avail.mean()) if len(post) else 0.0,
            "mae_min": float(err.mean()) if has else None,
            "nmae": float((err / p.life).mean()) if has else None,
            "coverage80": float(((p.true_rul >= p[f"{m}_lo"]) &
                                 (p.true_rul <= p[f"{m}_hi"])).mean()) if has else None,
            "overestimate_rate": float((p.true_rul < p[f"{m}_lo"]).mean()) if has else None,
            "age_nmae_same_rows": float(((p.age_mid - p.true_rul).abs() / p.life).mean())
            if has else None,
        }
    candidates = [m for m in ("learned", "trend")
                  if metrics[m]["nmae"] is not None and metrics[m]["availability"] >= 0.8
                  and metrics[m]["nmae"] < metrics[m]["age_nmae_same_rows"]]
    primary = min(candidates, key=lambda m: metrics[m]["nmae"]) if candidates else "age"

    # ---- policy simulation, warnings, fault check ------------------------------
    policy, onset_rows, fault_checks = [], [], []
    for h in rows:
        b = h.bearing.iloc[0]
        L = life[b]
        same = [o for o in bearings if o != b and cond[o] == cond[b]]
        fixed_T = min(life[o] for o in same)
        red = h.minute[h.status == 3]
        cbm_t = int(red.iloc[0]) if len(red) else None
        late = cbm_t is not None and cbm_t > L - MARGIN_MIN
        theta, fl, bl = h.attrs["theta"], h.attrs["fail_log"], h.attrs["base_log"]
        policy.append({
            "bearing": b, "condition": cond[b], "life": L,
            "fixed_replace_at": fixed_T, "fixed_failed": bool(L < fixed_T),
            "fixed_life_used": 1.0 if L < fixed_T else fixed_T / L,
            "cbm_replace_at": cbm_t, "cbm_late": bool(late),
            "cbm_failed": cbm_t is None or late,
            "cbm_life_used": 1.0 if (cbm_t is None or late) else cbm_t / L,
            "theta": theta, "replace_level_g": float(np.exp(bl + theta * (fl - bl))),
        })
        onset = h.attrs["onset_minute"]
        onset_rows.append({"bearing": b, "life": L, "onset": onset,
                           "warning_lead_min": None if onset is None else L - onset,
                           "warning_lead_frac": None if onset is None else (L - onset) / L})
        tail = h[h.minute >= 0.9 * L]
        lf = tail.likely_fault[tail.likely_fault >= 0]
        named = FAULTS[int(lf.mode().iloc[0])] if len(lf) else None
        truth = TRUE_FAULT.get(b, "")
        fault_checks.append({"bearing": b, "named": named, "truth": truth,
                             "match": bool(named and named.replace("_", " ") in truth.lower())})

    pol = pd.DataFrame(policy)
    summary_policy = {
        "fixed_avg_life_used": float(pol.fixed_life_used.mean()),
        "cbm_avg_life_used": float(pol.cbm_life_used.mean()),
        "fixed_failures": int(pol.fixed_failed.sum()),
        "cbm_failures": int(pol.cbm_failed.sum()),
        # same comparison counting only bearings neither policy lost in service
        "both_ok_fixed_used": float(pol[~pol.fixed_failed & ~pol.cbm_failed].fixed_life_used.mean()),
        "both_ok_cbm_used": float(pol[~pol.fixed_failed & ~pol.cbm_failed].cbm_life_used.mean()),
        "n": len(pol),
    }
    fc = pd.DataFrame(fault_checks)
    named = fc[fc.named.notna()]
    out_metrics = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": label,
        "primary_method": primary,
        "methods": metrics,
        "policy": summary_policy,
        "policy_rows": policy,
        "onset": onset_rows,
        "fault_check": fault_checks,
        "fault_accuracy": float(named.match.mean()) if len(named) else None,
        "fault_named_share": float(len(named) / len(fc)) if len(fc) else None,
        "settings": {k: v for k, v in globals().items() if k.isupper() and
                     isinstance(v, (int, float))},
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(out_metrics, indent=2))
    allp.to_csv(RESULTS_DIR / "predictions.csv", index=False)

    # ---- dashboard payload -------------------------------------------------
    def arr(s, nd=3):
        return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else
                round(float(v), nd) for v in s]

    dash = []
    for h, p in zip(rows, policy):
        b = h.bearing.iloc[0]
        c = cond[b]
        fl, bl, theta = h.attrs["fail_log"], h.attrs["base_log"], h.attrs["theta"]
        dash.append({
            "id": b, "condition": c, "shaft_hz": CONDITIONS[c]["shaft_hz"],
            "load_kn": CONDITIONS[c]["load_kn"], "life": life[b],
            "true_fault": TRUE_FAULT.get(b), "onset": h.attrs["onset_minute"],
            "healthy_g": round(float(np.exp(bl)), 2),
            "fail_g": round(float(np.exp(fl)), 2),
            "replace_g": round(p["replace_level_g"], 2),
            "plan_g": round(float(np.exp(bl + PLAN_SHARE * theta * (fl - bl))), 2),
            "theta": theta, "typical_life": round(h.attrs["typical"], 1),
            "fault_freqs": {k: round(v, 2) for k, v in
                            fault_frequencies(CONDITIONS[c]["shaft_hz"]).items()},
            "spectra": spectra.get(b, {}),
            "s": {
                "minute": h.minute.astype(int).tolist(),
                "health": arr(100 * (1 - np.clip(h.frac, 0, 1)), 1),
                "peak": arr(h.peak_g, 2), "d": arr(h.peak_ratio, 2),
                "rms": arr(h.rms_ratio, 2), "kurt": arr(h["kurt"], 2),
                "status": h.status.astype(int).tolist(),
                "likely": h.likely_fault.astype(int).tolist(),
                "doubling": arr(h.doubling_min, 1),
                **{f"fr_{f}": arr(h[f"fr_{f}"], 2) for f in FAULTS},
                **{f"{m}_{k}": arr(h[f"{m}_{k}"], 1) for m in METHODS
                   for k in ("mid", "lo", "hi")},
            },
        })
    DASHBOARD_DATA.parent.mkdir(exist_ok=True)
    DASHBOARD_DATA.write_text("window.BEARING_DATA = " + json.dumps(
        {"metrics": out_metrics, "bearings": dash, "faults": FAULTS, "status": STATUS,
         "method_label": METHOD_LABEL}, separators=(",", ":")) + ";\n")

    # ---- console summary ----------------------------------------------------
    def pct(v, fmt):
        return "n/a" if v is None else format(v, fmt)

    if label:
        print(f"*** {label} ***")
    print(f"Remaining life shown with: {METHOD_LABEL[primary]}")
    for m in METHODS:
        r = metrics[m]
        print(f"  {r['label']:38s} available {pct(r['availability'], '.0%')}  "
              f"error {pct(r['nmae'], '.1%')} of life (age-only on same minutes "
              f"{pct(r['age_nmae_same_rows'], '.1%')})  80% range covers "
              f"{pct(r['coverage80'], '.0%')}")
    sp = summary_policy
    print(f"  Fixed schedule: {sp['fixed_avg_life_used']:.0%} of life used, "
          f"{sp['fixed_failures']} failures | Monitor: "
          f"{sp['cbm_avg_life_used']:.0%} used, {sp['cbm_failures']} failures")
    print(f"Wrote {RESULTS_DIR/'metrics.json'}, {RESULTS_DIR/'predictions.csv'}, {DASHBOARD_DATA}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", help="banner text, e.g. SYNTHETIC TEST DATA")
    run(ap.parse_args().label)
