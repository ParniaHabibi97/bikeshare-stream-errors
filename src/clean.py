from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from detectors import CITY_BOUNDS, get_col, haversine_m

EXTRACTED_DIR = Path("data/extracted")
CLEANED_DIR = Path("data/cleaned")
LOGS_DIR = Path("logs")
RESULTS_DIR = Path("results")


def detect_flags(df: pd.DataFrame, system: str) -> dict[str, pd.Series]:
    """قوانین کشف خطای اصلاح‌شده (برای مقایسه قبل و بعد از پاک‌سازی)."""
    s_id = get_col(df, ["start_station_id", "start_station"]).astype("string")
    e_id = get_col(df, ["end_station_id", "end_station"]).astype("string")
    s_name = get_col(df, ["start_station_name"]).astype("string")
    e_name = get_col(df, ["end_station_name"]).astype("string")

    s_lat = pd.to_numeric(get_col(df, ["start_lat", "start_station_latitude"]), errors="coerce")
    s_lng = pd.to_numeric(get_col(df, ["start_lng", "start_lon", "start_station_longitude"]), errors="coerce")
    e_lat = pd.to_numeric(get_col(df, ["end_lat", "end_station_latitude"]), errors="coerce")
    e_lng = pd.to_numeric(get_col(df, ["end_lng", "end_lon", "end_station_longitude"]), errors="coerce")

    dur = df["duration_sec"]
    lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]

    # ۱. مختصات گمشده یا صفر
    m_missing_coords = s_lat.isna() | s_lng.isna() | e_lat.isna() | e_lng.isna()
    m_zero_coords = ((s_lat.abs() < 1e-4) & (s_lng.abs() < 1e-4)) | ((e_lat.abs() < 1e-4) & (e_lng.abs() < 1e-4))
    m_missing_coords = m_missing_coords | m_zero_coords

    # ۲. مختصات خارج از محدوده شهر
    valid_coords = ~m_missing_coords
    m_oob_coords = valid_coords & (
        ~s_lat.between(lat_min, lat_max) | ~s_lng.between(lon_min, lon_max)
        | ~e_lat.between(lat_min, lat_max) | ~e_lng.between(lon_min, lon_max)
    )

    # ۳. مدت سفر منفی یا صفر
    m_neg_zero_dur = dur <= 0

    # ۴. سرعت غیرممکن بالای ۴۵ کیلومتر بر ساعت
    dist_m = pd.Series(np.nan, index=df.index, dtype="float64")
    if valid_coords.any():
        dist_m.loc[valid_coords] = haversine_m(
            s_lat[valid_coords].to_numpy(),
            s_lng[valid_coords].to_numpy(),
            e_lat[valid_coords].to_numpy(),
            e_lng[valid_coords].to_numpy(),
        )
    speed_kmh = (dist_m / 1000.0) / (dur / 3600.0)
    m_impossible_speed = (dur > 0) & (dist_m > 500.0) & (speed_kmh > 45.0)

    # ۵. نقض FD: station_id با بیش از یک نام مختلف
    m_fd_name = pd.Series(False, index=df.index)
    if s_name.notna().any():
        pairs_s = pd.DataFrame({"id": s_id, "name": s_name}).dropna()
        pairs_e = pd.DataFrame({"id": e_id, "name": e_name}).dropna()
        all_pairs = pd.concat([pairs_s, pairs_e], ignore_index=True)
        bad_ids = all_pairs.groupby("id")["name"].nunique()
        bad_ids = set(bad_ids[bad_ids > 1].index)
        if bad_ids:
            m_fd_name = s_id.isin(bad_ids) | e_id.isin(bad_ids)

    # ۶. رکوردهای تکراری واقعی (در Indego با در نظر گرفتن bike_id)
    dup_cols = {"s": df["started_at"], "e": df["ended_at"], "sid": s_id, "eid": e_id}
    if "bike_id" in df.columns:
        dup_cols["bike_id"] = df["bike_id"]
    m_duplicate = pd.DataFrame(dup_cols).duplicated(keep="first")

    # ۷. شاخص‌های Outlier (فقط برای flag کردن)
    m_very_short = (dur > 0) & (dur < 60.0)
    m_long_2h = dur > 7200.0

    # ۸. نبود ایستگاه برای دوچرخه کلاسیک (قانون اصلاح‌شده پس از ممیزی)
    if "rideable_type" in df.columns:
        m_classic_no_station = (df["rideable_type"] == "classic_bike") & (s_id.isna() | e_id.isna())
    else:
        m_classic_no_station = s_id.isna() | e_id.isna()

    return {
        "missing_coords": m_missing_coords,
        "out_of_bounds_coords": m_oob_coords,
        "neg_or_zero_duration": m_neg_zero_dur,
        "impossible_speed_45kmh": m_impossible_speed,
        "fd_station_name": m_fd_name,
        "duplicate_tuple": m_duplicate,
        "classic_missing_station": m_classic_no_station,
        "very_short_under_60s": m_very_short,
        "long_over_2h": m_long_2h,
    }


def clean_system(system: str, months: list[str] | None = None):
    sys_dir = EXTRACTED_DIR / system
    files = sorted(sys_dir.glob("*.parquet"))
    if months:
        files = [f for f in files if any(m in f.name for m in months)]
    if not files:
        raise FileNotFoundError(f"No parquet files found for {system} (months={months})")

    print(f"Loading {len(files)} parquet file(s) for '{system}'...")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    # مرتب‌سازی زمانی برای حفظ ترتیب استریم
    df = df.sort_values("started_at", kind="mergesort", na_position="last").reset_index(drop=True)
    df["orig_row_id"] = np.arange(len(df))
    total_before = len(df)

    # کشف خطاها قبل از پاک‌سازی
    before_masks = detect_flags(df, system)
    before_counts = {k: int(v.sum()) for k, v in before_masks.items()}

    changelog: list[dict] = []

    def log_changes(mask: pd.Series, error_type: str, action: str, column: str, rule: str, old_vals=None, new_vals=None):
        idxs = df.index[mask]
        for i in idxs:
            changelog.append({
                "orig_row_id": int(df.at[i, "orig_row_id"]),
                "source_file": df.at[i, "source_file"],
                "error_type": error_type,
                "action": action,
                "column": column,
                "old_value": "" if old_vals is None else str(old_vals.at[i]),
                "new_value": "" if new_vals is None else str(new_vals.at[i]),
                "rule": rule,
            })

    # شناسایی نام واقعی ستون‌ها در این سیستم
    s_id_col = next((c for c in ["start_station_id", "start_station"] if c in df.columns), None)
    e_id_col = next((c for c in ["end_station_id", "end_station"] if c in df.columns), None)
    s_lat_col = next((c for c in ["start_lat", "start_station_latitude"] if c in df.columns), None)
    s_lng_col = next((c for c in ["start_lng", "start_lon", "start_station_longitude"] if c in df.columns), None)
    e_lat_col = next((c for c in ["end_lat", "end_station_latitude"] if c in df.columns), None)
    e_lng_col = next((c for c in ["end_lng", "end_lon", "end_station_longitude"] if c in df.columns), None)

    # --- گام ۱ (REPAIR): یکسان‌سازی نام ایستگاه‌ها (FD Violation) ---
    if "start_station_name" in df.columns and s_id_col and e_id_col:
        all_names = pd.concat([
            df[[s_id_col, "start_station_name"]].rename(columns={s_id_col: "id", "start_station_name": "name"}),
            df[[e_id_col, "end_station_name"]].rename(columns={e_id_col: "id", "end_station_name": "name"}),
        ]).dropna()
        canonical_name = all_names.groupby("id")["name"].agg(lambda s: s.mode().iloc[0]).to_dict()

        for id_c, name_c in [(s_id_col, "start_station_name"), (e_id_col, "end_station_name")]:
            mapped = df[id_c].map(canonical_name)
            diff_mask = mapped.notna() & df[name_c].notna() & (df[name_c] != mapped)
            if diff_mask.any():
                log_changes(diff_mask, "fd_station_name", "repair", name_c, "standardize_to_mode_name", df[name_c], mapped)
                df.loc[diff_mask, name_c] = mapped.loc[diff_mask]

    # --- گام ۲ (REPAIR): اصلاح مختصات گمشده/خارج از محدوده از روی میانه ایستگاه ---
    lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]
    if s_id_col and s_lat_col and s_lng_col and e_lat_col and e_lng_col:
        for c in (s_lat_col, s_lng_col, e_lat_col, e_lng_col):
            df[c] = pd.to_numeric(df[c], errors="coerce")

        valid_s = df[s_lat_col].between(lat_min, lat_max) & df[s_lng_col].between(lon_min, lon_max)
        valid_e = df[e_lat_col].between(lat_min, lat_max) & df[e_lng_col].between(lon_min, lon_max)

        ref_coords = pd.concat([
            df.loc[valid_s, [s_id_col, s_lat_col, s_lng_col]].rename(columns={s_id_col: "id", s_lat_col: "lat", s_lng_col: "lng"}),
            df.loc[valid_e, [e_id_col, e_lat_col, e_lng_col]].rename(columns={e_id_col: "id", e_lat_col: "lat", e_lng_col: "lng"}),
        ]).dropna()
        med_lat = ref_coords.groupby("id")["lat"].median().to_dict()
        med_lng = ref_coords.groupby("id")["lng"].median().to_dict()

        for id_c, lat_c, lng_c in [(s_id_col, s_lat_col, s_lng_col), (e_id_col, e_lat_col, e_lng_col)]:
            bad_coord = (
                df[lat_c].isna() | df[lng_c].isna()
                | ~df[lat_c].between(lat_min, lat_max) | ~df[lng_c].between(lon_min, lon_max)
            )
            rep_lat = df[id_c].map(med_lat)
            rep_lng = df[id_c].map(med_lng)
            can_fix = bad_coord & rep_lat.notna() & rep_lng.notna()
            if can_fix.any():
                log_changes(can_fix, "missing_or_oob_coords", "repair", f"{lat_c},{lng_c}", "impute_station_median_coords")
                df.loc[can_fix, lat_c] = rep_lat.loc[can_fix]
                df.loc[can_fix, lng_c] = rep_lng.loc[can_fix]

    # --- گام ۳ (REMOVE): حذف خطاهای غیرقابل‌اصلاح ---
    # دوباره ماسک‌ها را بعد از گام repair محاسبه می‌کنیم
    mid_masks = detect_flags(df, system)
    remove_rules = [
        ("neg_or_zero_duration", "remove_non_positive_duration"),
        ("duplicate_tuple", "remove_exact_duplicate"),
        ("impossible_speed_45kmh", "remove_impossible_speed_gt_45kmh"),
        ("out_of_bounds_coords", "remove_unrepairable_oob_coords"),
        ("missing_coords", "remove_unrepairable_missing_coords"),
    ]
    to_drop = pd.Series(False, index=df.index)
    for err_type, rule_name in remove_rules:
        m = mid_masks[err_type] & (~to_drop)
        if m.any():
            log_changes(m, err_type, "remove", "*", rule_name)
            to_drop |= m

    df_clean = df.loc[~to_drop].copy().reset_index(drop=True)

    # --- گام ۴ (FLAG): علامت‌گذاری Outlierها و Classic بدون ایستگاه (بدون حذف) ---
    after_masks = detect_flags(df_clean, system)
    df_clean["flag_very_short"] = after_masks["very_short_under_60s"]
    df_clean["flag_long_over_2h"] = after_masks["long_over_2h"]
    df_clean["flag_classic_missing_station"] = after_masks["classic_missing_station"]

    # ثبت گزارش RQ2 (قبل و بعد از پاک‌سازی)
    after_counts = {k: int(v.sum()) for k, v in after_masks.items()}
    action_map = {
        "fd_station_name": "repair",
        "missing_coords": "repair_or_remove",
        "out_of_bounds_coords": "repair_or_remove",
        "neg_or_zero_duration": "remove",
        "duplicate_tuple": "remove",
        "impossible_speed_45kmh": "remove",
        "classic_missing_station": "flag_only",
        "very_short_under_60s": "flag_only",
        "long_over_2h": "flag_only",
    }

    report_rows = []
    for err_type, b_cnt in before_counts.items():
        a_cnt = after_counts[err_type]
        rem_rate = (a_cnt / b_cnt) if b_cnt > 0 else 0.0
        report_rows.append({
            "system": system,
            "error_type": err_type,
            "action": action_map[err_type],
            "before_count": b_cnt,
            "after_count": a_cnt,
            "remaining_rate_r": round(rem_rate, 4),
            "cleanable_r_lt_5pct": (rem_rate < 0.05) if b_cnt > 0 else True,
        })

    # ذخیره ۳ خروجی اصلی: داده پاک‌شده، Change Log، و گزارش RQ2
    out_dir = CLEANED_DIR / system
    out_dir.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tag = "_".join(months) if months else "all"
    clean_path = out_dir / f"{system}_{tag}_cleaned.parquet"
    log_path = LOGS_DIR / f"cleaning_changelog_{system}_{tag}.csv"
    rep_path = RESULTS_DIR / f"cleaning_report_{system}_{tag}.csv"

    df_clean.to_parquet(clean_path, index=False)
    pd.DataFrame(changelog).to_csv(log_path, index=False)
    rep_df = pd.DataFrame(report_rows)
    rep_df.to_csv(rep_path, index=False)

    removed_pct = (total_before - len(df_clean)) / total_before * 100
    print(f"\nCleaned data saved : {clean_path}")
    print(f"Change log saved   : {log_path} ({len(changelog):,} logged actions)")
    print(f"Report saved       : {rep_path}")
    print(f"Rows before: {total_before:,} | Rows after: {len(df_clean):,} | Removed: {total_before - len(df_clean):,} ({removed_pct:.3f}%)\n")
    print(rep_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Clean bike-share stream data with full Change Log (RQ2).")
    parser.add_argument("system", help="System name, e.g. bergen, oslo, bluebikes, indego")
    parser.add_argument("--months", nargs="*", help="Optional month substrings, e.g. 202507 202508")
    args = parser.parse_args()
    clean_system(args.system, months=args.months)


if __name__ == "__main__":
    main()