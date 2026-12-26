from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

from detectors import CITY_BOUNDS, expected_period_from_filename, get_col, haversine_m

EXTRACTED_DIR = Path("data/extracted")
REFERENCE_DIR = Path("data/reference")
RESULTS_DIR = Path("results")

PLATFORM_MAP = {
    "baywheels": "lyft",
    "bluebikes": "lyft",
    "capitalbikeshare": "lyft",
    "citibike_jc": "lyft",
    "divvy": "lyft",
    "bergen": "norway",
    "oslo": "norway",
    "indego": "bcycle",
}

DISGUISED_ID_VALUES = {
    "", "0", "0.0", "-1", "-999", "null", "none", "nan",
    "n/a", "na", "unknown", "-", "missing", "tbd", "test",
}
DISGUISED_NAME_TOKENS = (
    "test", "depot", "warehouse", "virtual", "unknown", "placeholder", "tbd", "dummy",
)
VALID_CATEGORIES = {
    "member_casual": {"member", "casual"},
    "rideable_type": {"classic_bike", "electric_bike", "docked_bike"},
    "trip_route_category": {"One Way", "Round Trip"},
    "passholder_type": {
        "Indego30", "Indego365", "Day Pass", "Walk-up",
        "One Day Pass", "Flex Pass", "Monthly Pass", "Two Day Pass", "IndegoFlex",
    },
}


def as_bool(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool)


def load_external_station_ids(system: str) -> set[str] | None:
    """Loads optional official GBFS station_information.json from data/reference/."""
    ref_path = REFERENCE_DIR / f"{system}_station_information.json"
    if not ref_path.exists():
        return None
    with open(ref_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    stations = obj.get("data", {}).get("stations", [])
    if not stations:
        return None
    return {
        str(s.get("station_id", "")).strip()
        for s in stations
        if s.get("station_id") is not None
    }


def detect_timestamp_format_stats(raw_ts: pd.Series) -> dict:
    """Profiles raw timestamp format diversity and precision on a sample."""
    s = raw_ts.dropna().astype("string").str.strip()
    s = s[s != ""]
    if len(s) == 0:
        return {
            "n_sampled_ts": 0,
            "pct_iso_t": 0.0,
            "pct_us_slash": 0.0,
            "pct_tz_suffix": 0.0,
            "pct_has_frac_sec": 0.0,
            "pct_no_seconds_field": 0.0,
            "pct_seconds_eq_00": 0.0,
            "pct_epoch_zero_raw": 0.0,
        }
    if len(s) > 20_000:
        s = s.sample(n=20_000, random_state=42)
    m_no_sec = (
        s.str.contains(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?:$|[+-]|Z)", regex=True)
        | s.str.contains(r"^\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}(?:\s|$)", regex=True)
    )
    m_sec_00 = s.str.contains(r":\d{2}:00(?:\.0+)?(?:Z|[+-]\d{2}:?\d{2})?$", regex=True)
    return {
        "n_sampled_ts": int(len(s)),
        "pct_iso_t": round(float(s.str.contains(r"^\d{4}-\d{2}-\d{2}T", regex=True).mean() * 100), 2),
        "pct_us_slash": round(float(s.str.contains(r"^\d{1,2}/\d{1,2}/\d{4}", regex=True).mean() * 100), 2),
        "pct_tz_suffix": round(float(s.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).mean() * 100), 2),
        "pct_has_frac_sec": round(float(s.str.contains(r"\.\d+", regex=True).mean() * 100), 2),
        "pct_no_seconds_field": round(float(m_no_sec.mean() * 100), 2),
        "pct_seconds_eq_00": round(float(m_sec_00.mean() * 100), 2),
        "pct_epoch_zero_raw": round(
            float(s.isin({"0", "0.0", "1970-01-01", "1970-01-01 00:00:00"}).mean() * 100), 4
        ),
    }


def detect_id_format_counts(s_id: pd.Series, e_id: pd.Series) -> tuple[int, int]:
    """Counts float-formatted IDs ('1234.0') and alphanumeric IDs."""
    comb = pd.concat([s_id, e_id], ignore_index=True).dropna().astype("string").str.strip()
    comb = comb[comb != ""]
    if len(comb) == 0:
        return 0, 0
    float_like = int(comb.str.match(r"^\d+\.0+$").sum())
    alpha_like = int(comb.str.contains(r"[A-Za-z]", regex=True).sum())
    return float_like, alpha_like


def analyze_extended_file(
    path: Path,
    system: str,
    station_names: dict[str, set[str]],
    station_counts: dict[str, int],
    station_coord_bounds: dict[str, list[float]],
    station_months: dict[str, set[str]],
    seen_trip_ids_global: set[str] | None,
) -> tuple[dict, dict, pd.Series]:
    """Memory-safe single-file audit covering all Catalog & stream-error extensions."""
    df = pd.read_parquet(path)
    n = len(df)
    if n == 0:
        return {"system": system, "file": path.name, "rows": 0}, {}, pd.Series(dtype="int64")

    added_cols = {
        "system", "source_file", "started_at_raw", "ended_at_raw",
        "started_at", "ended_at", "duration_sec", "duration_reported_sec",
    }
    schema_cols = tuple(c for c in df.columns if c not in added_cols)

    trip_id = get_col(df, ["ride_id", "trip_id"]).astype("string").str.strip()
    s_id = get_col(df, ["start_station_id", "start_station"]).astype("string").str.strip()
    e_id = get_col(df, ["end_station_id", "end_station"]).astype("string").str.strip()
    s_name = get_col(df, ["start_station_name"]).astype("string").str.strip()
    e_name = get_col(df, ["end_station_name"]).astype("string").str.strip()

    s_lat = pd.to_numeric(get_col(df, ["start_lat", "start_station_latitude"]), errors="coerce")
    s_lng = pd.to_numeric(get_col(df, ["start_lng", "start_lon", "start_station_longitude"]), errors="coerce")
    e_lat = pd.to_numeric(get_col(df, ["end_lat", "end_station_latitude"]), errors="coerce")
    e_lng = pd.to_numeric(get_col(df, ["end_lng", "end_lon", "end_station_longitude"]), errors="coerce")

    started = pd.to_datetime(df["started_at"], errors="coerce")
    ended = pd.to_datetime(df["ended_at"], errors="coerce")
    dur = pd.to_numeric(df["duration_sec"], errors="coerce")
    lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]

    # 1. Missing Value & Missing Tuple
    m_miss_started = started.isna()
    m_miss_ended = ended.isna()
    m_miss_station = as_bool(s_id.isna() | (s_id == "") | e_id.isna() | (e_id == ""))
    m_miss_coords = as_bool(s_lat.isna() | s_lng.isna() | e_lat.isna() | e_lng.isna())

    # 2. Disguised Missing Value
    m_zero_coords = as_bool(
        ((s_lat.abs() < 1e-4) & (s_lng.abs() < 1e-4))
        | ((e_lat.abs() < 1e-4) & (e_lng.abs() < 1e-4))
    )
    m_disg_id = as_bool(
        s_id.str.lower().isin(DISGUISED_ID_VALUES)
        | e_id.str.lower().isin(DISGUISED_ID_VALUES)
    )
    name_pat = "|".join(re.escape(t) for t in DISGUISED_NAME_TOKENS)
    m_disg_name = as_bool(
        s_name.str.lower().str.contains(rf"\b(?:{name_pat})\b", regex=True, na=False)
        | e_name.str.lower().str.contains(rf"\b(?:{name_pat})\b", regex=True, na=False)
    )
    m_virtual_3000 = as_bool(s_id.isin({"3000", "3000.0"}) | e_id.isin({"3000", "3000.0"}))
    s_year = started.dt.year
    e_year = ended.dt.year
    m_epoch_ts = as_bool((s_year <= 1971) | (e_year <= 1971))

    # 3. Outdated Data (proxies; last_reported is N/A on trip logs)
    m_auto_timeout_25h = as_bool(dur.between(89900.0, 90100.0))

    # 4. Duplicate Tuples
    dup_id_within = 0
    dup_id_conflict = 0
    dup_id_cross = 0
    if trip_id.notna().any():
        valid_id_mask = as_bool(trip_id.notna() & (trip_id != ""))
        dup_id_within = int((valid_id_mask & trip_id.duplicated(keep="first")).sum())
        if dup_id_within > 0:
            dup_mask_all = as_bool(valid_id_mask & trip_id.duplicated(keep=False))
            sub = pd.DataFrame({
                "id": trip_id[dup_mask_all],
                "s": started[dup_mask_all],
                "e": ended[dup_mask_all],
                "sid": s_id[dup_mask_all],
                "eid": e_id[dup_mask_all],
            })
            grp_nu = sub.groupby("id").nunique(dropna=False)
            dup_id_conflict = int(
                ((grp_nu["s"] > 1) | (grp_nu["e"] > 1) | (grp_nu["sid"] > 1) | (grp_nu["eid"] > 1)).sum()
            )
        if seen_trip_ids_global is not None:
            for uid in trip_id[valid_id_mask].unique():
                uid_str = str(uid)
                if uid_str in seen_trip_ids_global:
                    dup_id_cross += 1
                else:
                    seen_trip_ids_global.add(uid_str)

    dup_dict = {"s": started, "e": ended, "sid": s_id, "eid": e_id}
    if "bike_id" in df.columns:
        dup_dict["bike_id"] = df["bike_id"]
    m_dup_tuple = pd.DataFrame(dup_dict).duplicated(keep="first")

    # 5. Domain Constraint Violation
    m_neg_dur = as_bool(dur < 0)
    m_zero_dur = as_bool(dur == 0)
    valid_s = as_bool(s_lat.notna() & s_lng.notna() & ~((s_lat.abs() < 1e-4) & (s_lng.abs() < 1e-4)))
    valid_e = as_bool(e_lat.notna() & e_lng.notna() & ~((e_lat.abs() < 1e-4) & (e_lng.abs() < 1e-4)))
    m_oob_coords = as_bool(
        (valid_s & (~s_lat.between(lat_min, lat_max) | ~s_lng.between(lon_min, lon_max)))
        | (valid_e & (~e_lat.between(lat_min, lat_max) | ~e_lng.between(lon_min, lon_max)))
    )
    m_bad_cat = pd.Series(False, index=df.index, dtype=bool)
    bad_cat_examples: list[str] = []
    for col, allowed in VALID_CATEGORIES.items():
        if col in df.columns:
            vals = df[col].dropna().astype("string").str.strip()
            inv_vals = vals[(vals != "") & (~vals.isin(allowed))]
            if len(inv_vals) > 0:
                m_bad_cat.loc[inv_vals.index] = True
                bad_cat_examples.append(f"{col}:{sorted(inv_vals.unique().tolist())[:5]}")
    max_allowed_year = pd.Timestamp.now().year + 1
    m_out_of_range_year = as_bool(
        ((s_year < 2010) & (s_year > 1971)) | (s_year > max_allowed_year) | (e_year > max_allowed_year)
    )

    # 6. Attribute Dependency Violation
    m_ended_before_started = as_bool(ended.notna() & started.notna() & (ended < started))
    both_coords = valid_s & valid_e
    dist_m = pd.Series(np.nan, index=df.index, dtype="float64")
    if both_coords.any():
        dist_m.loc[both_coords] = haversine_m(
            s_lat[both_coords].to_numpy(),
            s_lng[both_coords].to_numpy(),
            e_lat[both_coords].to_numpy(),
            e_lng[both_coords].to_numpy(),
        )
    speed_kmh = (dist_m / 1000.0) / (dur / 3600.0)
    m_imp_speed = as_bool((dur > 0) & (dist_m > 500.0) & (speed_kmh > 45.0))

    if "duration_reported_sec" in df.columns:
        rep = pd.to_numeric(df["duration_reported_sec"], errors="coerce")
        if system == "indego":
            m_dur_mismatch = as_bool(rep.notna() & dur.notna() & ((rep * 60.0 - dur).abs() > 60.0))
        else:
            m_dur_mismatch = as_bool(rep.notna() & dur.notna() & ((rep - dur).abs() > 2.0))
    else:
        m_dur_mismatch = pd.Series(False, index=df.index, dtype=bool)

    m_round_trip_mismatch = pd.Series(False, index=df.index, dtype=bool)
    if "trip_route_category" in df.columns:
        rc = df["trip_route_category"].astype("string").str.strip()
        same_st = as_bool(s_id.notna() & e_id.notna() & (s_id == e_id))
        diff_st = as_bool(s_id.notna() & e_id.notna() & (s_id != e_id))
        m_round_trip_mismatch = as_bool(((rc == "Round Trip") & diff_st) | ((rc == "One Way") & same_st))

    if "rideable_type" in df.columns:
        rt = df["rideable_type"].astype("string")
        m_classic_no_st = as_bool((rt == "classic_bike") & m_miss_station)
        m_dockless_ebike_no_st = as_bool((rt == "electric_bike") & m_miss_station)
    else:
        m_classic_no_st = m_miss_station
        m_dockless_ebike_no_st = pd.Series(False, index=df.index, dtype=bool)

    # 7. Outliers & Station Accumulators (FD, Incorrect Reference, Dormancy)
    m_very_short = as_bool((dur > 0) & (dur < 60.0))
    m_long_2h = as_bool(dur > 7200.0)

    for id_s, name_s, lat_s, lng_s, val_s in [
        (s_id, s_name, s_lat, s_lng, valid_s),
        (e_id, e_name, e_lat, e_lng, valid_e),
    ]:
        ok_id = as_bool(id_s.notna() & (id_s != ""))
        for sid, cnt in id_s[ok_id].value_counts().items():
            sid_str = str(sid)
            station_counts[sid_str] = station_counts.get(sid_str, 0) + int(cnt)
        if started.notna().any():
            m_ym = as_bool(ok_id & started.notna() & (s_year > 1971))
            ym_df = pd.DataFrame({
                "id": id_s[m_ym],
                "ym": started[m_ym].dt.strftime("%Y-%m"),
            }).drop_duplicates()
            for sid, ym in zip(ym_df["id"], ym_df["ym"]):
                station_months.setdefault(str(sid), set()).add(str(ym))
        if name_s.notna().any():
            m_nm = as_bool(ok_id & name_s.notna() & (name_s != ""))
            np_df = pd.DataFrame({"id": id_s[m_nm], "name": name_s[m_nm]}).drop_duplicates()
            for sid, nm in zip(np_df["id"], np_df["name"]):
                station_names.setdefault(str(sid), set()).add(str(nm))
        if val_s.any():
            inb = as_bool(ok_id & val_s & lat_s.between(lat_min, lat_max) & lng_s.between(lon_min, lon_max))
            if inb.any():
                cdf = pd.DataFrame({"id": id_s[inb], "lat": lat_s[inb], "lng": lng_s[inb]})
                agg = cdf.groupby("id").agg(
                    lat_min=("lat", "min"), lat_max=("lat", "max"),
                    lng_min=("lng", "min"), lng_max=("lng", "max"),
                )
                for sid, r in agg.iterrows():
                    sid_str = str(sid)
                    if sid_str not in station_coord_bounds:
                        station_coord_bounds[sid_str] = [
                            float(r["lat_min"]), float(r["lat_max"]),
                            float(r["lng_min"]), float(r["lng_max"]),
                        ]
                    else:
                        b = station_coord_bounds[sid_str]
                        b[0] = min(b[0], float(r["lat_min"]))
                        b[1] = max(b[1], float(r["lat_max"]))
                        b[2] = min(b[2], float(r["lng_min"]))
                        b[3] = max(b[3], float(r["lng_max"]))

    # 8. Heterogeneous Formatting & Units
    raw_ts_col = df["started_at_raw"] if "started_at_raw" in df.columns else pd.Series(dtype="string")
    ts_fmt = detect_timestamp_format_stats(raw_ts_col)
    float_id_cnt, alpha_id_cnt = detect_id_format_counts(s_id, e_id)
    dst_like_cnt = int(as_bool(dur.between(-3900.0, -3300.0)).sum())

    # 9. Outside Catalog (raw arrival order & cross-file latency)
    valid_ts_raw = started.dropna()
    diffs_s = valid_ts_raw.diff().dt.total_seconds() if len(valid_ts_raw) > 1 else pd.Series(dtype="float64")
    raw_ooo = int((diffs_s < 0).sum())
    raw_back_gt_5m = int((diffs_s < -300.0).sum())

    period = expected_period_from_filename(path.name)
    late_cross_file = 0
    future_cross_file = 0
    if period and len(valid_ts_raw) > 0:
        exp_year, exp_months = period
        min_ym = exp_year * 100 + min(exp_months)
        max_ym = exp_year * 100 + max(exp_months)
        ym_int = valid_ts_raw.dt.year * 100 + valid_ts_raw.dt.month
        # Exclude epoch sentinels (<=1971) so they are not double-counted as late arrivals
        late_cross_file = int(((ym_int < min_ym) & (valid_ts_raw.dt.year > 1971)).sum())
        future_cross_file = int((ym_int > max_ym).sum())

    pct_min_like = ts_fmt["pct_no_seconds_field"] + ts_fmt["pct_seconds_eq_00"]
    m_min_trunc_zero = m_zero_dur & (pct_min_like >= 90.0)

    # Filter out epoch sentinels before building hourly series for outage/jump checks
    valid_ts_modern = valid_ts_raw[valid_ts_raw.dt.year > 1971]
    hourly_counts = (
        valid_ts_modern.dt.floor("h").value_counts().sort_index()
        if len(valid_ts_modern) > 0
        else pd.Series(dtype="int64")
    )

    row_stats = {
        "system": system,
        "platform": PLATFORM_MAP.get(system, "other"),
        "file": path.name,
        "rows": n,
        "missing_started_at": int(m_miss_started.sum()),
        "missing_ended_at": int(m_miss_ended.sum()),
        "missing_station_id": int(m_miss_station.sum()),
        "missing_coords": int(m_miss_coords.sum()),
        "disguised_zero_coords": int(m_zero_coords.sum()),
        "disguised_missing_id": int(m_disg_id.sum()),
        "disguised_missing_name_candidate": int(m_disg_name.sum()),
        "disguised_virtual_3000": int(m_virtual_3000.sum()),
        "disguised_epoch_ts": int(m_epoch_ts.sum()),
        "outdated_auto_timeout_25h": int(m_auto_timeout_25h.sum()),
        "duplicate_ride_id_within_file": dup_id_within,
        "duplicate_ride_id_conflicting_ids": dup_id_conflict,
        "duplicate_ride_id_cross_file": dup_id_cross,
        "duplicate_tuple_strict": int(m_dup_tuple.sum()),
        "neg_duration": int(m_neg_dur.sum()),
        "zero_duration": int(m_zero_dur.sum()),
        "out_of_bounds_coords": int(m_oob_coords.sum()),
        "invalid_categorical_value": int(m_bad_cat.sum()),
        "out_of_range_year": int(m_out_of_range_year.sum()),
        "ended_before_started": int(m_ended_before_started.sum()),
        "impossible_speed_45kmh": int(m_imp_speed.sum()),
        "duration_mismatch": int(m_dur_mismatch.sum()),
        "round_trip_mismatch": int(m_round_trip_mismatch.sum()),
        "classic_missing_station": int(m_classic_no_st.sum()),
        "very_short_under_60s": int(m_very_short.sum()),
        "long_over_2h": int(m_long_2h.sum()),
        "dst_like_neg_1h_rows": dst_like_cnt,
        "raw_out_of_order_rows": raw_ooo,
        "raw_backwards_gt_5min_rows": raw_back_gt_5m,
        "late_arrival_cross_file": late_cross_file,
        "future_period_cross_file": future_cross_file,
        "artifact_dockless_ebike_null_st": int(m_dockless_ebike_no_st.sum()),
        "artifact_min_trunc_zero_sec": int(m_min_trunc_zero.sum()),
    }

    fmt_stats = {
        "system": system,
        "platform": PLATFORM_MAP.get(system, "other"),
        "file": path.name,
        "n_cols_raw": len(schema_cols),
        "schema_sig": "|".join(schema_cols),
        "duration_unit_reported": (
            "minutes" if system == "indego"
            else ("seconds" if "duration_reported_sec" in df.columns else "none")
        ),
        "float_like_station_ids": float_id_cnt,
        "alpha_station_ids": alpha_id_cnt,
        "invalid_category_examples": "; ".join(bad_cat_examples),
        **ts_fmt,
    }
    return row_stats, fmt_stats, hourly_counts


def compute_temporal_gap_and_jump_stats(hourly_parts: list[pd.Series]) -> dict:
    """Computes archive-wide outage gaps (missing snapshots proxy) & hourly count jumps."""
    non_empty = [s for s in hourly_parts if len(s) > 0]
    if not non_empty:
        return {
            "outage_daytime_zero_hours": 0,
            "missing_days_count": 0,
            "max_consecutive_zero_hours": 0,
            "hourly_count_jump_hours": 0,
        }
    hourly = pd.concat(non_empty).groupby(level=0).sum().sort_index()
    full_idx = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
    hourly = hourly.reindex(full_idx, fill_value=0)

    is_zero = hourly == 0
    daytime_zero = int(((hourly.index.hour >= 8) & (hourly.index.hour <= 20) & is_zero).sum())
    missing_days = int((hourly.resample("D").sum() == 0).sum())

    z_arr = is_zero.to_numpy(dtype=np.int8)
    max_run = cur = 0
    for v in z_arr:
        if v == 1:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0

    vals = hourly.astype(float)
    roll_med = vals.shift(1).rolling(168, min_periods=24).median()
    roll_mad = (vals.shift(1) - roll_med).abs().rolling(168, min_periods=24).median()
    thresh = roll_med + 6.0 * np.maximum(roll_mad * 1.4826, 5.0)
    jump_hours = int(((vals > thresh) & (vals >= 20.0)).sum())

    return {
        "outage_daytime_zero_hours": daytime_zero,
        "missing_days_count": missing_days,
        "max_consecutive_zero_hours": max_run,
        "hourly_count_jump_hours": jump_hours,
    }


def classify_scope(sys_df: pd.DataFrame, col: str) -> str:
    if col not in sys_df.columns:
        return "N/A"
    aff = sys_df.loc[sys_df[col] > 0, ["system", "platform"]]
    n_sys = len(aff)
    if n_sys == 0:
        return "Absent (0 systems)"
    if n_sys == 1:
        return f"City-specific ({aff['system'].iloc[0]})"
    platforms = sorted(aff["platform"].unique().tolist())
    if len(platforms) == 1:
        p = platforms[0]
        total_in_p = int((sys_df["platform"] == p).sum())
        if n_sys == total_in_p:
            return f"Platform-wide ({p}: {n_sys}/{total_in_p})"
        return f"Partial platform ({p}: {n_sys}/{total_in_p})"
    return f"Cross-platform ({', '.join(platforms)}: {n_sys}/{len(sys_df)})"


def audit_system(system: str, check_cross_file_id_dup: bool = False) -> tuple[dict, list[dict]]:
    sys_dir = EXTRACTED_DIR / system
    files = sorted(sys_dir.glob("*.parquet"))
    if not files:
        print(f"[SKIP] No parquet files for {system}")
        return {}, []

    station_names: dict[str, set[str]] = {}
    station_counts: dict[str, int] = {}
    station_coord_bounds: dict[str, list[float]] = {}
    station_months: dict[str, set[str]] = {}
    seen_ids: set[str] | None = set() if check_cross_file_id_dup else None

    file_rows: list[dict] = []
    fmt_rows: list[dict] = []
    hourly_parts: list[pd.Series] = []

    for f in tqdm(files, desc=f"Extended audit {system}"):
        rs, fs, hc = analyze_extended_file(
            f, system, station_names, station_counts, station_coord_bounds, station_months, seen_ids
        )
        file_rows.append(rs)
        if fs:
            fmt_rows.append(fs)
        hourly_parts.append(hc)

    fdf = pd.DataFrame(file_rows)
    num_cols = [c for c in fdf.columns if c not in {"system", "platform", "file"}]
    sys_row = {
        "system": system,
        "platform": PLATFORM_MAP.get(system, "other"),
        "files": len(files),
        **{c: int(fdf[c].sum()) for c in num_cols},
    }
    sys_row.update(compute_temporal_gap_and_jump_stats(hourly_parts))

    fd_name_st = sum(1 for nms in station_names.values() if len(nms) > 1)
    fd_coord_st = sum(
        1
        for la_min, la_max, lo_min, lo_max in station_coord_bounds.values()
        if float(haversine_m(la_min, lo_min, la_max, lo_max)) > 100.0
    )
    sys_row["fd_station_name_stations"] = fd_name_st
    sys_row["fd_station_coords_gt100m_stations"] = fd_coord_st

    ext_ref = load_external_station_ids(system)
    if ext_ref is not None:
        orphan_ids = [sid for sid in station_counts if sid not in ext_ref]
        ref_mode = "official_station_information"
    else:
        orphan_ids = [
            sid for sid, cnt in station_counts.items()
            if cnt < 5 or sid.lower() in DISGUISED_ID_VALUES or sid in {"3000", "3000.0"}
        ]
        ref_mode = "internal_recurring_proxy_min5"
    sys_row["incorrect_ref_mode"] = ref_mode
    sys_row["incorrect_ref_orphan_stations"] = len(orphan_ids)
    sys_row["incorrect_ref_orphan_trips"] = sum(station_counts[sid] for sid in orphan_ids)
    sys_row["unique_stations_observed"] = len(station_counts)

    dormant_st = 0
    for sid, yms in station_months.items():
        if len(yms) < 2 or station_counts.get(sid, 0) < 20:
            continue
        periods = sorted(pd.Period(m, freq="M") for m in yms)
        span_months = (periods[-1].year - periods[0].year) * 12 + (periods[-1].month - periods[0].month) + 1
        if span_months - len(periods) >= 1:
            dormant_st += 1
    sys_row["outdated_dormant_stations_gap_ge_1mo"] = dormant_st

    sys_row["distinct_schemas_in_system"] = len({r["schema_sig"] for r in fmt_rows}) if fmt_rows else 0
    sys_row["float_like_station_ids"] = sum(r["float_like_station_ids"] for r in fmt_rows)
    sys_row["alpha_station_ids"] = sum(r["alpha_station_ids"] for r in fmt_rows)
    sys_row["duration_unit_reported"] = fmt_rows[0]["duration_unit_reported"] if fmt_rows else "none"
    return sys_row, fmt_rows


def main():
    parser = argparse.ArgumentParser(description="Extended Catalog & stream-error audit across bike-share archives (RQ1).")
    parser.add_argument("systems", nargs="*", help="System names (default: all folders in data/extracted).")
    parser.add_argument("--check-cross-file-id-dup", action="store_true", help="Global ride_id duplicate check across files (extra RAM).")
    args = parser.parse_args()

    systems = args.systems or sorted(p.name for p in EXTRACTED_DIR.iterdir() if p.is_dir())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    sys_rows: list[dict] = []
    all_fmt_rows: list[dict] = []
    for sys_name in systems:
        sr, fr = audit_system(sys_name, check_cross_file_id_dup=args.check_cross_file_id_dup)
        if sr:
            sys_rows.append(sr)
        all_fmt_rows.extend(fr)

    if not sys_rows:
        raise RuntimeError("No systems audited.")

    sys_df = pd.DataFrame(sys_rows)
    fmt_df = pd.DataFrame(all_fmt_rows)

    summary_path = RESULTS_DIR / "extended_error_summary_by_system.csv"
    fmt_path = RESULTS_DIR / "extended_schema_format_audit.csv"
    sys_df.to_csv(summary_path, index=False)
    fmt_df.to_csv(fmt_path, index=False)

    catalog_spec = [
        ("Missing Value / Missing Tuple", "missing_coords", "Real (trip logs)"),
        ("Missing Value / Missing Tuple", "missing_station_id", "Real (trip logs)"),
        ("Missing Value / Missing Tuple", "outage_daytime_zero_hours", "Real proxy (feed outage)"),
        ("Missing Value / Missing Tuple", "missing_days_count", "Real proxy (feed outage)"),
        ("Disguised Missing Value", "disguised_zero_coords", "Real (trip logs)"),
        ("Disguised Missing Value", "disguised_missing_id", "Real (trip logs)"),
        ("Disguised Missing Value", "disguised_missing_name_candidate", "Real candidate (verify manually)"),
        ("Disguised Missing Value", "disguised_virtual_3000", "Real (trip logs)"),
        ("Disguised Missing Value", "disguised_epoch_ts", "Real (trip logs)"),
        ("Outdated Data", "outdated_auto_timeout_25h", "Real proxy (no last_reported)"),
        ("Outdated Data", "outdated_dormant_stations_gap_ge_1mo", "Real proxy (no last_reported)"),
        ("Duplicate Tuples", "duplicate_ride_id_within_file", "Real (trip logs)"),
        ("Duplicate Tuples", "duplicate_ride_id_conflicting_ids", "Real (trip logs)"),
        ("Duplicate Tuples", "duplicate_tuple_strict", "Real (trip logs)"),
        ("Domain Constraint Violation", "neg_duration", "Real (trip logs)"),
        ("Domain Constraint Violation", "zero_duration", "Real (trip logs)"),
        ("Domain Constraint Violation", "out_of_bounds_coords", "Real (trip logs)"),
        ("Domain Constraint Violation", "invalid_categorical_value", "Real (trip logs)"),
        ("Domain Constraint Violation", "out_of_range_year", "Real (trip logs)"),
        ("Attribute Dependency Violation", "ended_before_started", "Real (trip logs)"),
        ("Attribute Dependency Violation", "impossible_speed_45kmh", "Real (trip logs)"),
        ("Attribute Dependency Violation", "duration_mismatch", "Real (trip logs)"),
        ("Attribute Dependency Violation", "round_trip_mismatch", "Real (trip logs)"),
        ("Attribute Dependency Violation", "classic_missing_station", "Real (trip logs)"),
        ("Incorrect Reference", "incorrect_ref_orphan_stations", "Real (reference proxy / JSON)"),
        ("Heterogeneous Formatting & Unit", "float_like_station_ids", "Real (schema/format)"),
        ("Heterogeneous Formatting & Unit", "alpha_station_ids", "Real (schema/format)"),
        ("Heterogeneous Formatting & Unit", "dst_like_neg_1h_rows", "Real proxy (DST shift)"),
        ("Outlier & FD Violation", "fd_station_name_stations", "Real (trip logs)"),
        ("Outlier & FD Violation", "fd_station_coords_gt100m_stations", "Real (trip logs)"),
        ("Outlier & FD Violation", "hourly_count_jump_hours", "Real proxy (count jump)"),
        ("Outlier & FD Violation", "very_short_under_60s", "Real indicator"),
        ("Outlier & FD Violation", "long_over_2h", "Real indicator"),
        ("Outside Catalog (Stream)", "raw_out_of_order_rows", "Real (raw arrival order)"),
        ("Outside Catalog (Stream)", "raw_backwards_gt_5min_rows", "Real (raw arrival order)"),
        ("Outside Catalog (Stream)", "late_arrival_cross_file", "Real (cross-file latency)"),
        ("Outside Catalog (Stream)", "future_period_cross_file", "Real (cross-file period)"),
        ("Outside Catalog (Platform Artifact)", "artifact_dockless_ebike_null_st", "Real (benign artifact)"),
        ("Outside Catalog (Platform Artifact)", "artifact_min_trunc_zero_sec", "Real (benign/ambiguous artifact)"),
    ]
    scope_rows = []
    for cat, metric, status in catalog_spec:
        total = int(sys_df[metric].sum()) if metric in sys_df.columns else 0
        scope_rows.append({
            "catalog_category": cat,
            "indicator": metric,
            "availability": status,
            "total_across_systems": total,
            "scope": classify_scope(sys_df, metric),
        })
    for cat, metric in [
        ("Outdated Data", "last_reported_stale_while_active"),
        ("Attribute Dependency Violation", "bikes_plus_docks_gt_capacity"),
        ("Attribute Dependency Violation", "ebikes_gt_num_bikes_available"),
        ("Heterogeneous Formatting & Unit", "gbfs_version_or_s_vs_ms_epoch"),
    ]:
        scope_rows.append({
            "catalog_category": cat,
            "indicator": metric,
            "availability": "N/A on trip logs (snapshot-only; simulated in stream_extended where applicable)",
            "total_across_systems": pd.NA,
            "scope": "N/A (no station_status feed)",
        })

    scope_df = pd.DataFrame(scope_rows)
    scope_path = RESULTS_DIR / "extended_error_scope_matrix.csv"
    scope_df.to_csv(scope_path, index=False)

    print(f"\nSaved:\n  - {summary_path}\n  - {fmt_path}\n  - {scope_path}\n")
    print("=== SCOPE MATRIX SUMMARY ===")
    print(scope_df.to_string(index=False))


if __name__ == "__main__":
    main()