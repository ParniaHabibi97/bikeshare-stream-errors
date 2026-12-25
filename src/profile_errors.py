from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from clean import detect_flags

EXTRACTED_DIR = Path("data/extracted")
RESULTS_DIR = Path("results")


def compute_hourly_probs(hours: pd.Series, mask: pd.Series) -> list[float]:
    """توزیع احتمال ۲۴ ساعته خطا P(hour | error) را حساب می‌کند."""
    counts = np.zeros(24, dtype=float)
    if mask.any():
        vc = hours[mask].value_counts()
        for h, c in vc.items():
            if pd.notna(h) and 0 <= int(h) < 24:
                counts[int(h)] = float(c)
    total = counts.sum()
    if total == 0:
        return [round(1.0 / 24.0, 6)] * 24
    probs = counts / total
    return [round(float(p), 6) for p in probs]


def compute_burst_stats(mask: pd.Series, window_rows: int = 20) -> dict:
    """الگوی رگباری (Burstiness) خطاها را در استریم مرتب‌شده اندازه می‌گیرد."""
    idx = np.flatnonzero(mask.to_numpy())
    if len(idx) < 2:
        return {"burst_fraction": 0.0, "median_gap_rows": None, "mean_burst_len": 1.0}

    gaps = np.diff(idx)
    in_burst = gaps <= window_rows
    # تعداد خطاهایی که در فاصله کمتر از window_rows از خطای قبلی/بعدی رخ داده‌اند
    burst_flags = np.zeros(len(idx), dtype=bool)
    burst_flags[:-1] |= in_burst
    burst_flags[1:] |= in_burst

    # محاسبه طول متوسط رگبارها
    burst_lens = []
    cur = 1
    for is_near in in_burst:
        if is_near:
            cur += 1
        else:
            if cur > 1:
                burst_lens.append(cur)
            cur = 1
    if cur > 1:
        burst_lens.append(cur)

    return {
        "burst_fraction": round(float(burst_flags.mean()), 4),
        "median_gap_rows": int(np.median(gaps)),
        "mean_burst_len": round(float(np.mean(burst_lens)), 2) if burst_lens else 1.0,
    }


def extract_profile(system: str, months: list[str] | None = None) -> dict:
    sys_dir = EXTRACTED_DIR / system
    files = sorted(sys_dir.glob("*.parquet"))
    if months:
        files = [f for f in files if any(m in f.name for m in months)]
    if not files:
        raise FileNotFoundError(f"No extracted parquet files for {system}")

    print(f"Profiling real stream errors for '{system}' ({len(files)} files)...")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sort_values("started_at", kind="mergesort", na_position="last").reset_index(drop=True)

    n_rows = len(df)
    hours = df["started_at"].dt.hour
    masks = detect_flags(df, system)

    # تمرکز روی خطاهای ساختاری/تأییدشده (و ثبت Outlierها برای تحلیل co-occurrence)
    tracked_errors = [
        "impossible_speed_45kmh",
        "fd_station_name",
        "missing_coords",
        "out_of_bounds_coords",
        "neg_or_zero_duration",
        "duplicate_tuple",
        "classic_missing_station",
    ]

    error_profiles: dict[str, dict] = {}
    any_error_mask = pd.Series(False, index=df.index)

    for err in tracked_errors:
        m = masks[err]
        cnt = int(m.sum())
        any_error_mask |= m

        entry = {
            "count": cnt,
            "rate": round(cnt / n_rows, 6) if n_rows else 0.0,
            "hourly_probs": compute_hourly_probs(hours, m),
            "burst_stats": compute_burst_stats(m, window_rows=20),
        }

        # جزئیات عددی واقعی هر نوع خطا (برای تزریق واقع‌گرایانه، شبیه Icewafl)
        if err == "impossible_speed_45kmh" and cnt > 0:
            durs = df.loc[m, "duration_sec"].dropna()
            entry["observed_duration_sec_quantiles"] = {
                "p10": round(float(durs.quantile(0.10)), 2),
                "p25": round(float(durs.quantile(0.25)), 2),
                "p50": round(float(durs.quantile(0.50)), 2),
                "p75": round(float(durs.quantile(0.75)), 2),
                "p90": round(float(durs.quantile(0.90)), 2),
            }
            # ذخیره یک نمونه از مدت‌های واقعی برای نمونه‌برداری تجربی هنگام تزریق
            sample_vals = durs.sample(n=min(200, len(durs)), random_state=42).round(2).tolist()
            entry["empirical_duration_samples"] = sample_vals
            entry["co_occurs_with_very_short_rate"] = round(
                float((m & masks["very_short_under_60s"]).sum() / cnt), 4
            )

        if err == "missing_coords" and cnt > 0:
            durs = df.loc[m, "duration_sec"].dropna()
            entry["co_occurs_with_classic_missing_station_rate"] = round(
                float((m & masks["classic_missing_station"]).sum() / cnt), 4
            )
            entry["co_occurs_with_25h_timeout_rate"] = round(
                float((m & (df["duration_sec"] >= 89000)).sum() / cnt), 4
            )
            entry["median_duration_sec"] = round(float(durs.median()), 1) if len(durs) else None
            if "start_station" in df.columns and "end_station" in df.columns:
                s_st = pd.to_numeric(df["start_station"], errors="coerce")
                e_st = pd.to_numeric(df["end_station"], errors="coerce")
                entry["co_occurs_with_virtual_3000_rate"] = round(
                    float((m & ((s_st == 3000) | (e_st == 3000))).sum() / cnt), 4
                )

        if err == "neg_or_zero_duration" and cnt > 0:
            entry["zero_duration_share"] = round(float((m & (df["duration_sec"] == 0)).sum() / cnt), 4)
            entry["negative_duration_share"] = round(float((m & (df["duration_sec"] < 0)).sum() / cnt), 4)

        if err == "fd_station_name" and cnt > 0:
            s_id_col = next((c for c in ["start_station_id", "start_station"] if c in df.columns), None)
            e_id_col = next((c for c in ["end_station_id", "end_station"] if c in df.columns), None)
            if s_id_col and e_id_col and "start_station_name" in df.columns and "end_station_name" in df.columns:
                all_p = pd.concat([
                    df[[s_id_col, "start_station_name"]].rename(columns={s_id_col: "id", "start_station_name": "name"}),
                    df[[e_id_col, "end_station_name"]].rename(columns={e_id_col: "id", "end_station_name": "name"}),
                ]).dropna()
                n_drift = int((all_p.groupby("id")["name"].nunique() > 1).sum())
                entry["drifting_station_count"] = n_drift

        error_profiles[err] = entry

    # ماتریس هم‌رخدادی (Co-occurrence) بین همه خطاها + Outlierها
    co_occurrence = {}
    all_keys = tracked_errors + ["very_short_under_60s", "long_over_2h"]
    for i, k1 in enumerate(all_keys):
        c1 = int(masks[k1].sum())
        if c1 == 0:
            continue
        for k2 in all_keys[i + 1:]:
            both = int((masks[k1] & masks[k2]).sum())
            if both > 0:
                co_occurrence[f"{k1}__AND__{k2}"] = {
                    "count": both,
                    "p_k2_given_k1": round(both / c1, 4),
                }

    profile = {
        "system": system,
        "months_filter": months or "all",
        "total_rows": n_rows,
        "overall_error_rows": int(any_error_mask.sum()),
        "overall_error_rate": round(int(any_error_mask.sum()) / n_rows, 6) if n_rows else 0.0,
        "overall_hourly_probs": compute_hourly_probs(hours, any_error_mask),
        "errors": error_profiles,
        "co_occurrence": co_occurrence,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_".join(months) if months else "all"
    out_path = RESULTS_DIR / f"error_profile_{system}_{tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)

    print(f"Saved error profile to: {out_path}")
    print(f"Total rows: {n_rows:,} | Any structural error rows: {profile['overall_error_rows']:,} ({profile['overall_error_rate']*100:.3f}%)")
    for err, info in error_profiles.items():
        if info["count"] > 0:
            extra = ""
            if err == "missing_coords" and "co_occurs_with_virtual_3000_rate" in info:
                extra = f" | virtual_3000={info['co_occurs_with_virtual_3000_rate']:.3f}"
            elif err == "neg_or_zero_duration" and "zero_duration_share" in info:
                extra = f" | zero_share={info['zero_duration_share']:.3f}"
            print(
                f"  - {err:25s}: {info['count']:7,d} ({info['rate']*100:.4f}%) | "
                f"burst_frac={info['burst_stats']['burst_fraction']:.2f}{extra}"
            )
    if co_occurrence:
        print("Observed Co-occurrences:")
        for pair, cinfo in co_occurrence.items():
            print(f"  * {pair}: {cinfo['count']:,} rows (P={cinfo['p_k2_given_k1']:.3f})")
    return profile


def main():
    parser = argparse.ArgumentParser(description="Extract realistic streaming error profile (RQ3).")
    parser.add_argument("system", help="System name, e.g. bergen, bluebikes, or indego")
    parser.add_argument("--months", nargs="*", help="Optional month substrings, e.g. 202507 202508 202509")
    args = parser.parse_args()
    extract_profile(args.system, months=args.months)


if __name__ == "__main__":
    main()