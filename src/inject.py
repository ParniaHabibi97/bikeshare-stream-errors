from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from detectors import CITY_BOUNDS, haversine_m

CLEANED_DIR = Path("data/cleaned")
INJECTED_DIR = Path("data/injected")
RESULTS_DIR = Path("results")


def pick_indices(
    candidate_idx: np.ndarray,
    hours: np.ndarray,
    n_errors: int,
    hourly_probs: list[float],
    mode: str,
    burst_fraction: float,
    mean_burst_len: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """انتخاب اندیس ردیف‌ها برای تزریق خطا در سه حالت: uniform، profile، یا burst."""
    if n_errors <= 0 or len(candidate_idx) == 0:
        return np.array([], dtype=int)
    n_errors = min(n_errors, len(candidate_idx))

    if mode == "uniform":
        return np.sort(rng.choice(candidate_idx, size=n_errors, replace=False))

    # وزن‌دهی هر ردیف بر اساس توزیع ۲۴ ساعته واقعی P_real(hour)
    cand_hours = hours[candidate_idx]
    h_probs = np.array(hourly_probs, dtype=float)
    # نرمال‌سازی به ازای تعداد رکوردهای موجود در هر ساعت تا توزیع نهایی دقیقاً منطبق بر P_real شود
    hour_counts = np.bincount(cand_hours, minlength=24).astype(float)
    weights = np.zeros(len(candidate_idx), dtype=float)
    for h in range(24):
        if hour_counts[h] > 0 and h_probs[h] > 0:
            weights[cand_hours == h] = h_probs[h] / hour_counts[h]

    if weights.sum() <= 0:
        weights = np.ones(len(candidate_idx), dtype=float)
    weights /= weights.sum()

    if burst_fraction <= 0.05 or n_errors < 5:
        return np.sort(rng.choice(candidate_idx, size=n_errors, replace=False, p=weights))

    # ترکیب خطاهای تکی + خطاهای رگباری (Bursts) روی استریم مرتب‌شده
    n_burst_target = int(round(n_errors * min(burst_fraction, 0.85)))
    chosen_pos: set[int] = set()
    b_len_mean = max(2.0, float(mean_burst_len))

    # تولید سریع رگبارها با پیش‌محاسبه CDF (جلوگیری از بازسازی آرایه در هر تکرار)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    batch_size = max(64, n_burst_target)
    pool = np.searchsorted(cdf, rng.random(batch_size))
    pool_i = 0

    attempts = 0
    while len(chosen_pos) < n_burst_target and attempts < n_errors * 5:
        attempts += 1
        if pool_i >= len(pool):
            pool = np.searchsorted(cdf, rng.random(batch_size))
            pool_i = 0
        start_pos = min(int(pool[pool_i]), len(candidate_idx) - 1)
        pool_i += 1
        b_len = max(2, int(rng.poisson(b_len_mean)))
        for offset in range(b_len):
            p = start_pos + offset
            if p < len(candidate_idx) and len(chosen_pos) < n_burst_target:
                chosen_pos.add(p)

    # تکمیل باقی‌مانده به‌صورت غیررگباری طبق همان P_real(hour)
    remaining = n_errors - len(chosen_pos)
    if remaining > 0:
        avail_mask = np.ones(len(candidate_idx), dtype=bool)
        if chosen_pos:
            avail_mask[list(chosen_pos)] = False
        avail_pos = np.flatnonzero(avail_mask)
        avail_w = weights[avail_pos]
        if avail_w.sum() <= 0:
            avail_w = np.ones(len(avail_pos), dtype=float)
        avail_w /= avail_w.sum()
        extra = rng.choice(avail_pos, size=min(remaining, len(avail_pos)), replace=False, p=avail_w)
        chosen_pos.update(int(x) for x in extra)

    selected_pos = sorted(chosen_pos)
    return np.sort(candidate_idx[selected_pos])


def shift_ts(ts: pd.Series, seconds: np.ndarray) -> pd.Series:
    """ثانیه‌ها را با دقت میلی‌ثانیه (بدون خطای نانوثانیه) به تاریخ اضافه می‌کند."""
    delta = pd.to_timedelta(np.round(seconds * 1000).astype("int64"), unit="ms")
    res = ts + delta
    if hasattr(ts.dt, "unit"):
        res = res.dt.as_unit(ts.dt.unit)
    return res


def inject_dataset(
    df_clean: pd.DataFrame,
    profile: dict,
    system: str,
    variant: str,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """یک دیتاست بنچمارک با برچسب دقیق Ground Truth تولید می‌کند."""
    rng = np.random.default_rng(seed)
    df = df_clean.copy().reset_index(drop=True)
    n_rows = len(df)
    hours = df["started_at"].dt.hour.fillna(0).astype(int).to_numpy()

    # نام ستون‌های متناظر هر سیستم
    s_id_col = next((c for c in ["start_station_id", "start_station"] if c in df.columns), None)
    e_id_col = next((c for c in ["end_station_id", "end_station"] if c in df.columns), None)
    s_lat_col = next((c for c in ["start_lat", "start_station_latitude"] if c in df.columns), None)
    s_lng_col = next((c for c in ["start_lng", "start_lon", "start_station_longitude"] if c in df.columns), None)
    e_lat_col = next((c for c in ["end_lat", "end_station_latitude"] if c in df.columns), None)
    e_lng_col = next((c for c in ["end_lng", "end_lon", "end_station_longitude"] if c in df.columns), None)

    for c in (s_lat_col, s_lng_col, e_lat_col, e_lng_col):
        if c:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["duration_sec"] = pd.to_numeric(df["duration_sec"], errors="coerce").astype("float64")
    if "duration_reported_sec" in df.columns:
        df["duration_reported_sec"] = pd.to_numeric(df["duration_reported_sec"], errors="coerce").astype("float64")

    # محاسبه فاصله ردیف‌ها (برای انتخاب کاندیداهای معتبر جهت تزریق سرعت غیرممکن)
    dist_m = haversine_m(
        df[s_lat_col].to_numpy(),
        df[s_lng_col].to_numpy(),
        df[e_lat_col].to_numpy(),
        df[e_lng_col].to_numpy(),
    )

    labels: list[set[str]] = [set() for _ in range(n_rows)]

    def add_label(indices: np.ndarray, err_name: str):
        for i in indices:
            labels[int(i)].add(err_name)

    mode = "uniform" if variant == "uniform_1x" else "profile"
    scale = 2.0 if variant == "profile_2x" else 1.0
    force_burst = 0.45 if variant == "profile_burst" else None
    multi_error = variant == "profile_multi_error"

    errors_cfg = profile["errors"]
    overall_h_probs = profile["overall_hourly_probs"]
    injected_counts: dict[str, int] = {}

    # ۱. تزریق impossible_speed_45kmh
    cfg = errors_cfg.get("impossible_speed_45kmh", {})
    n_imp = int(round(cfg.get("rate", 0.0) * n_rows * scale))
    if n_imp > 0:
        cand = np.flatnonzero(np.isfinite(dist_m) & (dist_m > 600.0) & (df["duration_sec"] > 60.0))
        b_frac = force_burst if force_burst is not None else cfg.get("burst_stats", {}).get("burst_fraction", 0.0)
        b_len = cfg.get("burst_stats", {}).get("mean_burst_len", 2.0)
        idx = pick_indices(cand, hours, n_imp, cfg.get("hourly_probs", overall_h_probs), mode, b_frac, b_len, rng)

        if mode == "profile" and cfg.get("empirical_duration_samples"):
            emp = np.array(cfg["empirical_duration_samples"], dtype=float)
            new_durs = rng.choice(emp, size=len(idx), replace=True)
        else:
            new_durs = rng.uniform(5.0, 40.0, size=len(idx))

        # تضمین اینکه سرعت جدید حتماً بالای ۵۰ کیلومتر بر ساعت باشد
        max_dur_for_50kmh = (dist_m[idx] / 1000.0) / 50.0 * 3600.0
        new_durs = np.minimum(new_durs, np.maximum(2.0, max_dur_for_50kmh * 0.85))

        df.loc[idx, "duration_sec"] = new_durs
        df.loc[idx, "ended_at"] = shift_ts(df.loc[idx, "started_at"], new_durs)
        if "duration_reported_sec" in df.columns:
            df.loc[idx, "duration_reported_sec"] = np.round(new_durs)
        add_label(idx, "impossible_speed_45kmh")
        injected_counts["impossible_speed_45kmh"] = len(idx)

    # ۲. تزریق fd_station_name (تغییر نام ایستگاه در طول زمان)
    cfg = errors_cfg.get("fd_station_name", {})
    n_fd = int(round(cfg.get("rate", 0.0) * n_rows * scale))
    if n_fd > 0 and s_id_col and "start_station_name" in df.columns:
        df["start_station_name"] = df["start_station_name"].astype("string")
        if "end_station_name" in df.columns:
            df["end_station_name"] = df["end_station_name"].astype("string")
        if mode == "uniform":
            cand = np.flatnonzero(df["start_station_name"].notna().to_numpy())
            idx = pick_indices(cand, hours, n_fd, overall_h_probs, "uniform", 0.0, 1.0, rng)
            df.loc[idx, "start_station_name"] = df.loc[idx, "start_station_name"] + " (renamed)"
            add_label(idx, "fd_station_name")
            injected_counts["fd_station_name"] = len(idx)
        else:
            # انتخاب یک یا چند ایستگاه پرتکرار و تغییر نام آن‌ها از یک مقطع زمانی به بعد (واقع‌گرایانه)
            vc = df[s_id_col].value_counts()
            chosen_stations = []
            acc = 0
            for sid, cnt in vc.items():
                chosen_stations.append(sid)
                acc += cnt
                if acc >= n_fd:
                    break
            mask_st = df[s_id_col].isin(chosen_stations)
            cand = np.flatnonzero(mask_st.to_numpy())
            idx = cand[: min(n_fd, len(cand))]
            df.loc[idx, "start_station_name"] = df.loc[idx, "start_station_name"] + " (legacy)"
            add_label(idx, "fd_station_name")
            injected_counts["fd_station_name"] = len(idx)

    # ۳. تزریق missing_coords (و هم‌رخدادی واقعی متناسب با هر پلتفرم)
    cfg = errors_cfg.get("missing_coords", {})
    rate_mc = cfg.get("rate", 0.0)
    if multi_error and rate_mc == 0.0:
        rate_mc = 0.0006  # نرخ واقعی مشاهده‌شده در Bluebikes (~0.06%)
    n_mc = int(round(rate_mc * n_rows * scale))
    if n_mc > 0 and e_lat_col and e_lng_col:
        cand = np.arange(n_rows)
        b_frac = force_burst if force_burst is not None else cfg.get("burst_stats", {}).get("burst_fraction", 0.0)
        b_len = cfg.get("burst_stats", {}).get("mean_burst_len", 2.0)
        idx = pick_indices(cand, hours, n_mc, cfg.get("hourly_probs", overall_h_probs), mode, b_frac, b_len, rng)
        df.loc[idx, e_lat_col] = np.nan
        df.loc[idx, e_lng_col] = np.nan
        add_label(idx, "missing_coords")

        # اعمال هم‌رخدادی واقعی متناسب با هر پلتفرم
        co_timeout = cfg.get("co_occurs_with_25h_timeout_rate", 0.0)
        if mode == "profile":
            if system == "indego":
                # ایستگاه مجازی 3000 در Indego (بدون Timeout مصنوعی ۲۵ ساعته)
                if e_id_col:
                    df[e_id_col] = df[e_id_col].astype("string")
                    df.loc[idx, e_id_col] = "3000"
            elif co_timeout > 0.5 or (multi_error and cfg.get("rate", 0.0) == 0.0):
                # Timeout حدود ۲۵ ساعته و نبود ایستگاه پایان (الگوی Lyft/Bluebikes)
                if e_id_col:
                    df[e_id_col] = df[e_id_col].astype("string")
                    df.loc[idx, e_id_col] = pd.NA
                timeout_durs = rng.uniform(89970.0, 89999.0, size=len(idx))
                df.loc[idx, "duration_sec"] = timeout_durs
                df.loc[idx, "ended_at"] = shift_ts(df.loc[idx, "started_at"], timeout_durs)
                if "duration_reported_sec" in df.columns:
                    df.loc[idx, "duration_reported_sec"] = np.round(timeout_durs)
                add_label(idx, "classic_missing_station")
        injected_counts["missing_coords"] = len(idx)

    # ۴. تزریق neg_or_zero_duration (در صورت وجود در پروفایل یا در حالت multi_error)
    cfg = errors_cfg.get("neg_or_zero_duration", {})
    rate_neg = cfg.get("rate", 0.0)
    if multi_error and rate_neg == 0.0:
        rate_neg = 0.0002  # نرخ واقعی مشاهده‌شده در پلتفرم‌های آمریکایی
    n_neg = int(round(rate_neg * n_rows * scale))
    if n_neg > 0:
        cand = np.arange(n_rows)
        idx = pick_indices(cand, hours, n_neg, cfg.get("hourly_probs", overall_h_probs), mode, force_burst or 0.1, 2.0, rng)
        neg_durs = -rng.uniform(5.0, 3600.0, size=len(idx))
        df.loc[idx, "duration_sec"] = neg_durs
        df.loc[idx, "ended_at"] = shift_ts(df.loc[idx, "started_at"], neg_durs)
        if "duration_reported_sec" in df.columns:
            df.loc[idx, "duration_reported_sec"] = np.round(neg_durs)
        add_label(idx, "neg_or_zero_duration")
        injected_counts["neg_or_zero_duration"] = len(idx)

    # ۵. تزریق out_of_bounds_coords (در صورت وجود در پروفایل یا در حالت multi_error)
    cfg = errors_cfg.get("out_of_bounds_coords", {})
    rate_oob = cfg.get("rate", 0.0)
    if multi_error and rate_oob == 0.0:
        rate_oob = 0.0001
    n_oob = int(round(rate_oob * n_rows * scale))
    if n_oob > 0 and e_lat_col and e_lng_col:
        lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[system]
        cand = np.flatnonzero(df[e_lat_col].notna().to_numpy())
        idx = pick_indices(cand, hours, n_oob, cfg.get("hourly_probs", overall_h_probs), mode, force_burst or 0.1, 2.0, rng)
        # نیمی مختصات (0,0) (Disguised Missing) و نیمی خارج از شهر
        half = len(idx) // 2
        df.loc[idx[:half], e_lat_col] = 0.0
        df.loc[idx[:half], e_lng_col] = 0.0
        df.loc[idx[half:], e_lat_col] = lat_max + rng.uniform(1.0, 5.0, size=len(idx) - half)
        df.loc[idx[half:], e_lng_col] = lon_max + rng.uniform(1.0, 5.0, size=len(idx) - half)
        add_label(idx, "out_of_bounds_coords")
        injected_counts["out_of_bounds_coords"] = len(idx)

    # ثبت ستون‌های Ground Truth قبل از اضافه کردن ردیف‌های Duplicate
    df["gt_error_types"] = [";".join(sorted(s)) for s in labels]
    df["gt_is_error"] = [len(s) > 0 for s in labels]
    df["gt_variant"] = variant

    # ۶. تزریق duplicate_tuple (فقط اگر در پروفایل باشد یا حالت multi_error)
    cfg = errors_cfg.get("duplicate_tuple", {})
    rate_dup = cfg.get("rate", 0.0)
    if multi_error and rate_dup == 0.0:
        rate_dup = 0.0005
    n_dup = int(round(rate_dup * n_rows * scale))
    if n_dup > 0:
        cand = np.flatnonzero((~df["gt_is_error"]).to_numpy())
        idx = pick_indices(cand, hours, n_dup, cfg.get("hourly_probs", overall_h_probs), mode, force_burst or 0.25, 2.5, rng)
        dup_rows = df.iloc[idx].copy()
        dup_rows["gt_error_types"] = "duplicate_tuple"
        dup_rows["gt_is_error"] = True
        dup_rows["gt_variant"] = variant
        df = pd.concat([df, dup_rows], ignore_index=True)
        df = df.sort_values("started_at", kind="mergesort", na_position="last").reset_index(drop=True)
        injected_counts["duplicate_tuple"] = len(dup_rows)

    meta = {
        "variant": variant,
        "rows": len(df),
        "total_error_rows": int(df["gt_is_error"].sum()),
        "error_rate_pct": round(float(df["gt_is_error"].mean()) * 100.0, 4),
        "injected_counts": injected_counts,
    }
    return df, meta


def main():
    parser = argparse.ArgumentParser(description="Inject realistic and baseline errors into cleaned stream (RQ3).")
    parser.add_argument("system", help="System name, e.g. bergen, bluebikes, or indego")
    parser.add_argument("--tag", default="all", help="Tag matching cleaned/profile files, e.g. all or 202507_202508_202509")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clean_path = CLEANED_DIR / args.system / f"{args.system}_{args.tag}_cleaned.parquet"
    profile_path = RESULTS_DIR / f"error_profile_{args.system}_{args.tag}.json"

    if not clean_path.exists():
        raise FileNotFoundError(f"Cleaned file not found: {clean_path}")
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile JSON not found: {profile_path}. Run profile_errors.py first.")

    df_clean = pd.read_parquet(clean_path)
    with open(profile_path, "r", encoding="utf-8") as f:
        profile = json.load(f)

    out_dir = INJECTED_DIR / args.system
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [
        "profile_1x",
        "uniform_1x",
        "profile_2x",
        "profile_burst",
        "profile_multi_error",
    ]

    summary = []
    for i, var in enumerate(variants):
        df_inj, meta = inject_dataset(df_clean, profile, args.system, var, seed=args.seed + i)
        out_file = out_dir / f"{args.system}_{args.tag}_{var}.parquet"
        df_inj.to_parquet(out_file, index=False)
        meta["file"] = str(out_file)
        summary.append(meta)
        print(
            f"[OK] {var:20s} -> {out_file.name} | "
            f"error_rows={meta['total_error_rows']:,} ({meta['error_rate_pct']:.3f}%) | "
            f"breakdown={meta['injected_counts']}"
        )

    manifest_path = RESULTS_DIR / f"injected_manifest_{args.system}_{args.tag}.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved benchmark manifest to: {manifest_path}")


if __name__ == "__main__":
    main()