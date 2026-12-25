from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import kendalltau
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from clean import detect_flags
from detectors import CITY_BOUNDS, get_col, haversine_m
from profile_errors import compute_burst_stats, compute_hourly_probs

EXTRACTED_DIR = Path("data/extracted")
INJECTED_DIR = Path("data/injected")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("results/figures")

VARIANTS = [
    "profile_1x",
    "uniform_1x",
    "profile_2x",
    "profile_burst",
    "profile_multi_error",
]

STRUCTURAL_KEYS = [
    "impossible_speed_45kmh",
    "fd_station_name",
    "missing_coords",
    "out_of_bounds_coords",
    "neg_or_zero_duration",
    "duplicate_tuple",
    "classic_missing_station",
]


def extract_kinematics(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """مدت، مسافت و سرعت را به‌صورت برداری و امن محاسبه می‌کند."""
    s_lat = pd.to_numeric(get_col(df, ["start_lat", "start_station_latitude"]), errors="coerce")
    s_lng = pd.to_numeric(get_col(df, ["start_lng", "start_lon", "start_station_longitude"]), errors="coerce")
    e_lat = pd.to_numeric(get_col(df, ["end_lat", "end_station_latitude"]), errors="coerce")
    e_lng = pd.to_numeric(get_col(df, ["end_lng", "end_lon", "end_station_longitude"]), errors="coerce")

    valid = s_lat.notna() & s_lng.notna() & e_lat.notna() & e_lng.notna()
    dist_m = pd.Series(np.nan, index=df.index, dtype="float64")
    if valid.any():
        dist_m.loc[valid] = haversine_m(
            s_lat[valid].to_numpy(),
            s_lng[valid].to_numpy(),
            e_lat[valid].to_numpy(),
            e_lng[valid].to_numpy(),
        )
    dur = pd.to_numeric(df["duration_sec"], errors="coerce")
    speed_kmh = pd.Series(np.nan, index=df.index, dtype="float64")
    pos = (dur > 0) & dist_m.notna()
    speed_kmh.loc[pos] = (dist_m[pos] / 1000.0) / (dur[pos] / 3600.0)
    return dur, dist_m, speed_kmh


def run_detectors(df: pd.DataFrame, system: str, seed: int = 42) -> tuple[dict[str, np.ndarray], dict[str, pd.Series]]:
    """۵ دتکتور متفاوت را روی استریم اجرا می‌کند."""
    flags = detect_flags(df, system)
    dur, dist_m, speed_kmh = extract_kinematics(df)

    # D1: Full Domain Rules (همه قواعد ساختاری + بین‌ستونی + FD)
    d1 = np.zeros(len(df), dtype=bool)
    for k in STRUCTURAL_KEYS:
        d1 |= flags[k].to_numpy(dtype=bool)

    # D2: Schema / Column-level Expectations (بدون فیزیک سرعت و بدون FD ایستگاه)
    d2 = (
        flags["missing_coords"].to_numpy(dtype=bool)
        | flags["out_of_bounds_coords"].to_numpy(dtype=bool)
        | flags["neg_or_zero_duration"].to_numpy(dtype=bool)
        | flags["duplicate_tuple"].to_numpy(dtype=bool)
    )

    # D3: Streaming Rolling Z-Score (پنجره لغزان ۵۰۰ سفر متوالی روی مدت و سرعت)
    win = 500
    dur_med = dur.rolling(win, min_periods=50).mean()
    dur_std = dur.rolling(win, min_periods=50).std().replace(0, np.nan)
    z_dur = ((dur - dur_med).abs() / dur_std).fillna(0.0)

    spd_clean = speed_kmh.clip(upper=2000.0)
    spd_med = spd_clean.rolling(win, min_periods=50).mean()
    spd_std = spd_clean.rolling(win, min_periods=50).std().replace(0, np.nan)
    z_spd = ((spd_clean - spd_med).abs() / spd_std).fillna(0.0)
    d3 = ((z_dur > 3.5) | (z_spd > 3.5) | (dur <= 0)).to_numpy(dtype=bool)

    # D4: Global IQR Statistical Detector
    q1_d, q3_d = dur.quantile(0.25), dur.quantile(0.75)
    iqr_d = max(float(q3_d - q1_d), 1.0)
    q1_s, q3_s = speed_kmh.quantile(0.25), speed_kmh.quantile(0.75)
    iqr_s = max(float(q3_s - q1_s), 1.0)
    d4 = (
        (dur <= 0)
        | (dur > q3_d + 3.0 * iqr_d)
        | (speed_kmh > q3_s + 3.0 * iqr_s)
    ).fillna(False).to_numpy(dtype=bool)

    # D5: Isolation Forest (Multivariate ML Anomaly Detector)
    hours = df["started_at"].dt.hour.fillna(0).astype(float)
    miss_flag = flags["missing_coords"].astype(float)
    X_df = pd.DataFrame({
        "dur": dur.replace([np.inf, -np.inf], np.nan),
        "dist": dist_m.replace([np.inf, -np.inf], np.nan),
        "spd": speed_kmh.replace([np.inf, -np.inf], np.nan).clip(upper=5000.0),
        "hour": hours,
        "miss": miss_flag,
    })
    for col in ("dur", "dist", "spd"):
        med = X_df[col].median()
        X_df[col] = X_df[col].fillna(0.0 if pd.isna(med) else med)

    X = RobustScaler().fit_transform(X_df.to_numpy(dtype=np.float32))
    rng = np.random.default_rng(seed)
    train_n = min(50_000, len(X))
    train_idx = rng.choice(len(X), size=train_n, replace=False) if len(X) > train_n else np.arange(len(X))

    iso = IsolationForest(
        n_estimators=50,
        contamination=0.02,
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(X[train_idx])
    d5 = (iso.predict(X) == -1)

    preds = {
        "D1_domain_rules": d1,
        "D2_schema_expectation": d2,
        "D3_rolling_zscore": d3,
        "D4_global_iqr": d4,
        "D5_isolation_forest": d5,
    }
    return preds, flags


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum((~y_true) & y_pred))
    fn = int(np.sum(y_true & (~y_pred)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "flagged": int(np.sum(y_pred)),
        "flag_rate_pct": round(float(np.mean(y_pred)) * 100.0, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def js_divergence_base2(p: list[float], q: list[float]) -> float:
    """Jensen-Shannon Divergence (JSD = JS_distance^2) با مبنای ۲ در بازه [0, 1]."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    if p_arr.sum() <= 0 or q_arr.sum() <= 0:
        return float("nan")
    p_arr = p_arr / p_arr.sum()
    q_arr = q_arr / q_arr.sum()
    dist = float(jensenshannon(p_arr, q_arr, base=2.0))
    return round(dist ** 2, 6)


def try_plot_results(
    system: str,
    tag: str,
    focus_err: str,
    real_hourly: dict[str, list[float]],
    inj_hourly: dict[str, dict[str, list[float]]],
    det_df: pd.DataFrame,
):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Note] matplotlib not installed; skipping PNG charts (run: pip install matplotlib).")
        return

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    hours = np.arange(24)

    # نمودار ۱: مقایسه توزیع ۲۴ ساعته خطا (Real vs profile_1x vs uniform_1x)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, key, title in [
        (axes[0], "overall", f"{system}: Overall Error Hourly Distribution"),
        (axes[1], focus_err, f"{system}: '{focus_err}' Hourly Distribution"),
    ]:
        ax.plot(hours, real_hourly[key], "o-", lw=2.2, label="Real Stream", color="#1f77b4")
        if "profile_1x" in inj_hourly:
            ax.plot(hours, inj_hourly["profile_1x"][key], "s--", lw=1.8, label="Profile-based (1x)", color="#2ca02c")
        if "uniform_1x" in inj_hourly:
            ax.plot(hours, inj_hourly["uniform_1x"][key], "^:", lw=1.8, label="Uniform Baseline (1x)", color="#d62728")
        ax.set_title(title)
        ax.set_xlabel("Hour of Day (0-23)")
        ax.set_ylabel("P(hour | error)")
        ax.set_xticks(range(0, 24, 2))
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    fig1_path = FIGURES_DIR / f"rq3_hourly_distribution_{system}_{tag}.png"
    plt.savefig(fig1_path, dpi=180)
    plt.close()

    # نمودار ۲: مقایسه F1 دتکتورها بین Real و بنچمارک‌ها
    pivot = det_df.pivot(index="detector", columns="dataset", values="f1")
    cols_order = [c for c in ["real_raw", "profile_1x", "uniform_1x", "profile_burst", "profile_multi_error"] if c in pivot.columns]
    pivot = pivot[cols_order]
    ax = pivot.plot(kind="bar", figsize=(11, 5), width=0.78)
    ax.set_title(f"{system} ({tag}): Detector F1-Score across Real & Benchmark Variants")
    ax.set_ylabel("F1-Score")
    ax.set_xlabel("")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig2_path = FIGURES_DIR / f"rq3_detector_f1_{system}_{tag}.png"
    plt.savefig(fig2_path, dpi=180)
    plt.close()

    print(f"\nCharts saved to:\n  - {fig1_path}\n  - {fig2_path}")


def evaluate_system(system: str, tag: str, months: list[str] | None = None):
    profile_path = RESULTS_DIR / f"error_profile_{system}_{tag}.json"
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    with open(profile_path, "r", encoding="utf-8") as f:
        profile = json.load(f)

    # انتخاب مهم‌ترین خطای نقطه‌ای برای تحلیل دقیق‌تر JS و Burstiness
    focus_err = "impossible_speed_45kmh" if system == "bergen" else "missing_coords"
    if profile["errors"].get(focus_err, {}).get("count", 0) == 0:
        non_zero = [k for k, v in profile["errors"].items() if v["count"] > 0]
        focus_err = non_zero[0] if non_zero else "impossible_speed_45kmh"

    # ۱. لود و ارزیابی داده واقعی (Real Raw)
    raw_files = sorted((EXTRACTED_DIR / system).glob("*.parquet"))
    if months:
        raw_files = [f for f in raw_files if any(m in f.name for m in months)]
    print(f"Loading REAL raw stream for '{system}' ({len(raw_files)} files)...")
    df_real = pd.concat([pd.read_parquet(f) for f in raw_files], ignore_index=True)
    df_real = df_real.sort_values("started_at", kind="mergesort", na_position="last").reset_index(drop=True)

    real_preds, real_flags = run_detectors(df_real, system)
    real_any_err = np.zeros(len(df_real), dtype=bool)
    for k in STRUCTURAL_KEYS:
        real_any_err |= real_flags[k].to_numpy(dtype=bool)

    real_hours = df_real["started_at"].dt.hour
    real_hourly = {
        "overall": compute_hourly_probs(real_hours, pd.Series(real_any_err)),
        focus_err: compute_hourly_probs(real_hours, real_flags[focus_err]),
    }
    real_burst_overall = compute_burst_stats(pd.Series(real_any_err), window_rows=20)["burst_fraction"]
    real_burst_focus = compute_burst_stats(real_flags[focus_err], window_rows=20)["burst_fraction"]

    detector_rows: list[dict] = []
    for det_name, y_pred in real_preds.items():
        m = calc_metrics(real_any_err, y_pred)
        detector_rows.append({"system": system, "dataset": "real_raw", "detector": det_name, **m})

    del df_real  # آزادسازی رم

    # ۲. ارزیابی هر ۵ نسخه بنچمارک تزریق‌شده
    fidelity_rows: list[dict] = []
    inj_hourly_store: dict[str, dict[str, list[float]]] = {}
    per_error_recall_rows: list[dict] = []

    for var in VARIANTS:
        inj_path = INJECTED_DIR / system / f"{system}_{tag}_{var}.parquet"
        if not inj_path.exists():
            print(f"[SKIP] Missing {inj_path}")
            continue

        print(f"Evaluating variant: {var} ...")
        df_inj = pd.read_parquet(inj_path)
        gt_any = df_inj["gt_is_error"].to_numpy(dtype=bool)
        gt_types = df_inj["gt_error_types"].fillna("").astype(str)
        gt_focus = gt_types.str.contains(focus_err, regex=False).to_numpy(dtype=bool)

        hours = df_inj["started_at"].dt.hour
        h_overall = compute_hourly_probs(hours, pd.Series(gt_any))
        h_focus = compute_hourly_probs(hours, pd.Series(gt_focus))
        inj_hourly_store[var] = {"overall": h_overall, focus_err: h_focus}

        js_overall = js_divergence_base2(real_hourly["overall"], h_overall)
        js_focus = js_divergence_base2(real_hourly[focus_err], h_focus)
        b_overall = compute_burst_stats(pd.Series(gt_any), window_rows=20)["burst_fraction"]
        b_focus = compute_burst_stats(pd.Series(gt_focus), window_rows=20)["burst_fraction"]

        fidelity_rows.append({
            "system": system,
            "variant": var,
            "focus_error": focus_err,
            "js_div_overall": js_overall,
            "js_dist_overall": round(float(np.sqrt(js_overall)), 4) if np.isfinite(js_overall) else np.nan,
            "js_div_focus": js_focus,
            "js_dist_focus": round(float(np.sqrt(js_focus)), 4) if np.isfinite(js_focus) else np.nan,
            "real_burst_overall": real_burst_overall,
            "inj_burst_overall": b_overall,
            "real_burst_focus": real_burst_focus,
            "inj_burst_focus": b_focus,
            "abs_burst_diff_focus": round(abs(real_burst_focus - b_focus), 4),
        })

        preds, _ = run_detectors(df_inj, system)
        for det_name, y_pred in preds.items():
            m = calc_metrics(gt_any, y_pred)
            detector_rows.append({"system": system, "dataset": var, "detector": det_name, **m})

            # محاسبه Recall به تفکیک نوع خطا روی نسخه چندخطایی
            if var == "profile_multi_error":
                for etype in STRUCTURAL_KEYS:
                    em = gt_types.str.contains(etype, regex=False).to_numpy(dtype=bool)
                    cnt = int(em.sum())
                    if cnt > 0:
                        rec_e = float(np.sum(em & y_pred)) / cnt
                        per_error_recall_rows.append({
                            "system": system,
                            "detector": det_name,
                            "error_type": etype,
                            "gt_count": cnt,
                            "detected": int(np.sum(em & y_pred)),
                            "recall": round(rec_e, 4),
                        })

        del df_inj

    det_df = pd.DataFrame(detector_rows)
    fid_df = pd.DataFrame(fidelity_rows)

    # ۳. محاسبه Kendall's Tau بین رتبه‌بندی ۵ دتکتور در Real و هر بنچمارک
    real_sub = det_df[det_df["dataset"] == "real_raw"].set_index("detector")
    det_order = list(real_sub.index)
    kendall_rows: list[dict] = []

    for var in VARIANTS:
        sub = det_df[det_df["dataset"] == var].set_index("detector").reindex(det_order)
        if sub["f1"].isna().any():
            continue
        tau_f1, p_f1 = kendalltau(real_sub["f1"], sub["f1"])
        tau_rate, p_rate = kendalltau(real_sub["flag_rate_pct"], sub["flag_rate_pct"])
        kendall_rows.append({
            "system": system,
            "variant": var,
            "kendall_tau_f1": round(float(tau_f1), 4) if np.isfinite(tau_f1) else np.nan,
            "p_value_f1": round(float(p_f1), 4) if np.isfinite(p_f1) else np.nan,
            "kendall_tau_flag_rate": round(float(tau_rate), 4) if np.isfinite(tau_rate) else np.nan,
            "p_value_flag_rate": round(float(p_rate), 4) if np.isfinite(p_rate) else np.nan,
        })

    ken_df = pd.DataFrame(kendall_rows)

    # ذخیره همه جداول نهایی RQ3
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fid_path = RESULTS_DIR / f"rq3_fidelity_{system}_{tag}.csv"
    det_path = RESULTS_DIR / f"rq3_detectors_{system}_{tag}.csv"
    ken_path = RESULTS_DIR / f"rq3_kendall_{system}_{tag}.csv"

    fid_df.to_csv(fid_path, index=False)
    det_df.to_csv(det_path, index=False)
    ken_df.to_csv(ken_path, index=False)

    if per_error_recall_rows:
        per_df = pd.DataFrame(per_error_recall_rows)
        per_path = RESULTS_DIR / f"rq3_per_error_recall_{system}_{tag}.csv"
        per_df.to_csv(per_path, index=False)
    else:
        per_df = pd.DataFrame()

    print("\n" + "=" * 80)
    print(f"RQ3 FIDELITY RESULTS ({system} | focus_error={focus_err})")
    print(fid_df[["variant", "js_div_overall", "js_div_focus", "real_burst_focus", "inj_burst_focus"]].to_string(index=False))

    print("\n" + "=" * 80)
    print(f"RQ3 DETECTOR PERFORMANCE (F1-Score pivot) - {system}")
    print(det_df.pivot(index="detector", columns="dataset", values="f1").to_string())

    print("\n" + "=" * 80)
    print(f"RQ3 KENDALL'S TAU (Real vs Benchmark Detector Ranking) - {system}")
    print(ken_df.to_string(index=False))

    if not per_df.empty:
        print("\n" + "=" * 80)
        print(f"RQ3 PER-ERROR-TYPE RECALL on profile_multi_error - {system}")
        print(per_df.pivot(index="detector", columns="error_type", values="recall").to_string())

    try_plot_results(system, tag, focus_err, real_hourly, inj_hourly_store, det_df)
    print(f"\nSaved CSVs:\n  - {fid_path}\n  - {det_path}\n  - {ken_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate RQ3 benchmark fidelity (JSD) & detector ranking (Kendall's tau).")
    parser.add_argument("system", help="System name, e.g. bergen or bluebikes")
    parser.add_argument("--tag", default="all", help="Tag matching injected files, e.g. all or 202507_202508_202509")
    parser.add_argument("--months", nargs="*", help="Month substrings if evaluating a subset (e.g. 202507 202508 202509)")
    args = parser.parse_args()
    evaluate_system(args.system, tag=args.tag, months=args.months)


if __name__ == "__main__":
    main()