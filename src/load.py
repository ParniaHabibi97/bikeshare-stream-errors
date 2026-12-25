from __future__ import annotations

import argparse
from pathlib import Path
import zipfile
import pandas as pd
from tqdm import tqdm

RAW_DIR = Path("data/raw")
EXTRACTED_DIR = Path("data/extracted")
LOGS_DIR = Path("logs")

# نام‌های رایج ستون‌های زمان و مدت سفر در سیستم‌های مختلف دوچرخه اشتراکی
START_CANDIDATES = [
    "started_at", "start_time", "starttime", "start_date", "trip_start_time"
]
END_CANDIDATES = [
    "ended_at", "end_time", "stoptime", "stop_time", "end_date", "trip_end_time"
]
DURATION_CANDIDATES = [
    "duration", "tripduration", "trip_duration", "duration_sec", "duration_seconds"
]


def clean_stem(filename: str) -> str:
    """پسوندهای .zip / .csv / .json (حتی .csv.zip) را از نام فایل برمی‌دارد."""
    stem = filename
    for ext in (".zip", ".csv", ".json"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
    for ext in (".csv", ".json"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
    return stem


def find_col(columns: list[str], candidates: list[str]) -> str | None:
    norm_map = {c.strip().lower().replace(" ", "_"): c for c in columns}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    return None


def read_csv_with_fallback(open_fn) -> tuple[pd.DataFrame, str]:
    """CSV را با UTF-8-SIG می‌خواند؛ در صورت خطای encoding با latin-1 امتحان می‌کند."""
    for enc in ("utf-8-sig", "latin-1"):
        try:
            with open_fn() as f:
                df = pd.read_csv(f, dtype=str, low_memory=False, encoding=enc)
            return df, enc
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("csv", b"", 0, 1, "Failed with utf-8-sig and latin-1")


def read_single_file(path: Path) -> tuple[pd.DataFrame, str, str]:
    """فایل خام (csv / zip / json) را بدون دستکاری فایل اصلی می‌خواند."""
    ext = path.suffix.lower()
    if ext == ".csv":
        df, enc = read_csv_with_fallback(lambda: open(path, "rb"))
        return df, enc, path.name

    if ext == ".json":
        df = pd.read_json(path)
        for col in df.columns:
            df[col] = df[col].astype("string")
        return df, "json", path.name

    if ext == ".zip":
        dfs: list[pd.DataFrame] = []
        encs: list[str] = []
        with zipfile.ZipFile(path) as zf:
            inner_files = sorted(
                n for n in zf.namelist()
                if not n.endswith("/")
                and "__MACOSX" not in n
                and not Path(n).name.startswith("._")
                and n.lower().endswith((".csv", ".json"))
            )
            if not inner_files:
                raise ValueError(f"No CSV/JSON found inside {path.name}")

            for name in inner_files:
                if name.lower().endswith(".csv"):
                    part, enc = read_csv_with_fallback(lambda n=name: zf.open(n))
                else:
                    with zf.open(name) as f:
                        part = pd.read_json(f)
                    for col in part.columns:
                        part[col] = part[col].astype("string")
                    enc = "json"
                dfs.append(part)
                encs.append(enc)

        df = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
        return df, ",".join(sorted(set(encs))), "; ".join(inner_files)

    raise ValueError(f"Unsupported extension: {ext}")


def parse_timestamps(raw: pd.Series) -> tuple[pd.Series, bool]:
    """رشته‌های تاریخ را تبدیل می‌کند؛ اگر اختلاف timezone وجود داشت روی UTC یکسان می‌کند."""
    try:
        return pd.to_datetime(raw, errors="coerce", format="mixed"), False
    except (ValueError, TypeError):
        return pd.to_datetime(raw, errors="coerce", format="mixed", utc=True), True


def prepare_dataframe(df: pd.DataFrame, system: str, source_file: str) -> tuple[pd.DataFrame, dict]:
    """ستون‌های خام را نگه می‌دارد و ستون‌های استاندارد زمان/مدت را اضافه می‌کند."""
    raw_cols = list(df.columns)
    df = df.copy()
    df["system"] = system
    df["source_file"] = source_file

    started_col = find_col(raw_cols, START_CANDIDATES)
    ended_col = find_col(raw_cols, END_CANDIDATES)
    duration_col = find_col(raw_cols, DURATION_CANDIDATES)

    stats = {
        "rows": len(df),
        "cols_raw": len(raw_cols),
        "date_min": "",
        "date_max": "",
        "missing_started_at": pd.NA,
        "unparsable_started_at": pd.NA,
        "unparsable_ended_at": pd.NA,
        "neg_or_zero_duration": pd.NA,
        "tz_forced_utc": False,
        "raw_columns": " | ".join(raw_cols),
        "status": "ok",
    }

    if started_col and ended_col:
        started_raw = df[started_col].copy()
        ended_raw = df[ended_col].copy()

        started_ts, tz_s = parse_timestamps(started_raw)
        ended_ts, tz_e = parse_timestamps(ended_raw)

        # جلوگیری از ارور تفریق در صورتی که یکی timezone-aware و دیگری naive باشد
        if (getattr(started_ts.dt, "tz", None) is None) != (getattr(ended_ts.dt, "tz", None) is None):
            started_ts = pd.to_datetime(started_raw, errors="coerce", format="mixed", utc=True)
            ended_ts = pd.to_datetime(ended_raw, errors="coerce", format="mixed", utc=True)
            tz_s = tz_e = True

        df["started_at_raw"] = started_raw
        df["ended_at_raw"] = ended_raw
        df["started_at"] = started_ts
        df["ended_at"] = ended_ts
        df["duration_sec"] = (ended_ts - started_ts).dt.total_seconds()

        raw_s_nonempty = started_raw.notna() & (started_raw.astype("string").str.strip() != "")
        raw_e_nonempty = ended_raw.notna() & (ended_raw.astype("string").str.strip() != "")

        stats["date_min"] = str(started_ts.min()) if started_ts.notna().any() else ""
        stats["date_max"] = str(started_ts.max()) if started_ts.notna().any() else ""
        stats["missing_started_at"] = int((~raw_s_nonempty).sum())
        stats["unparsable_started_at"] = int((raw_s_nonempty & started_ts.isna()).sum())
        stats["unparsable_ended_at"] = int((raw_e_nonempty & ended_ts.isna()).sum())
        stats["neg_or_zero_duration"] = int((df["duration_sec"] <= 0).sum())
        stats["tz_forced_utc"] = bool(tz_s or tz_e)
    else:
        stats["status"] = "no_timestamp_col"

    if duration_col:
        df["duration_reported_sec"] = pd.to_numeric(df[duration_col], errors="coerce")

    return df, stats


def extract_system(system: str, overwrite: bool = False) -> list[dict]:
    raw_dir = RAW_DIR / system
    out_dir = EXTRACTED_DIR / system
    out_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists():
        print(f"[SKIP] Missing folder: {raw_dir}")
        return []

    files = sorted(p for p in raw_dir.iterdir() if p.is_file())
    if not files:
        print(f"[EMPTY] {system}")
        return []

    used_names: set[str] = set()
    records: list[dict] = []
    skipped = 0

    for path in tqdm(files, desc=f"Extracting {system}"):
        if path.suffix.lower() not in {".zip", ".csv", ".json"}:
            records.append({
                "system": system,
                "source_file": path.name,
                "status": f"skipped_unsupported ({path.suffix.lower()})",
                "encoding": "",
                "inner_files": "",
                "parquet_file": "",
            })
            continue

        stem = clean_stem(path.name)
        if stem in used_names:
            stem = f"{stem}_{path.suffix.lstrip('.').lower()}"
        used_names.add(stem)

        out_path = out_dir / f"{stem}.parquet"
        if out_path.exists() and not overwrite:
            skipped += 1
            continue

        try:
            df_raw, enc, inner = read_single_file(path)
            df_out, stats = prepare_dataframe(df_raw, system, path.name)
            df_out.to_parquet(out_path, index=False)

            records.append({
                "system": system,
                "source_file": path.name,
                "encoding": enc,
                "inner_files": inner,
                "parquet_file": out_path.name,
                **stats,
            })
        except Exception as exc:
            records.append({
                "system": system,
                "source_file": path.name,
                "status": f"error: {exc}",
                "encoding": "",
                "inner_files": "",
                "parquet_file": "",
            })

    if skipped:
        print(f"  Skipped {skipped} already-extracted file(s) in {system} (use --overwrite to rebuild).")
    return records


def save_summary(new_records: list[dict]) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = LOGS_DIR / "extract_summary.csv"
    if not new_records:
        return summary_path

    new_df = pd.DataFrame(new_records)
    if summary_path.exists():
        old_df = pd.read_csv(summary_path)
        updated_keys = set(zip(new_df["system"], new_df["source_file"]))
        keep_mask = [
            (s, f) not in updated_keys
            for s, f in zip(old_df["system"], old_df["source_file"])
        ]
        final_df = pd.concat([old_df[keep_mask], new_df], ignore_index=True)
    else:
        final_df = new_df

    final_df = final_df.sort_values(["system", "source_file"]).reset_index(drop=True)
    final_df.to_csv(summary_path, index=False)
    return summary_path


def load_extracted(system: str, months: list[str] | None = None) -> pd.DataFrame:
    """فایل‌های parquet یک سیستم را لود و بر اساس زمان شروع (برای استریم) مرتب می‌کند."""
    sys_dir = EXTRACTED_DIR / system
    files = sorted(sys_dir.glob("*.parquet"))
    if months:
        files = [f for f in files if any(m in f.name for m in months)]
    if not files:
        raise FileNotFoundError(f"No parquet files found in {sys_dir}")

    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    if "started_at" in df.columns:
        df = df.sort_values("started_at", kind="mergesort", na_position="last").reset_index(drop=True)
    return df


def stream_windows(df: pd.DataFrame, window: str = "1h"):
    """نوار نقاله: رکوردها را در پنجره‌های زمانی (مثلاً '1h' یا '1D') برمی‌گرداند."""
    if "started_at" not in df.columns:
        raise ValueError("DataFrame has no 'started_at' column.")
    valid = df[df["started_at"].notna()]
    for window_start, batch in valid.groupby(pd.Grouper(key="started_at", freq=window)):
        yield window_start, batch


def main():
    parser = argparse.ArgumentParser(description="Extract raw bike-share files to Parquet.")
    parser.add_argument("systems", nargs="*", help="Optional system folder names (default: all).")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing parquet files.")
    args = parser.parse_args()

    systems = args.systems or sorted(p.name for p in RAW_DIR.iterdir() if p.is_dir())
    all_records: list[dict] = []

    for system in systems:
        all_records.extend(extract_system(system, overwrite=args.overwrite))

    summary_path = save_summary(all_records)
    print(f"\nDone. Summary saved to: {summary_path}")

    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        print("\nOverview by system & status:")
        print(summary.groupby(["system", "status"]).size().to_string())


if __name__ == "__main__":
    main()