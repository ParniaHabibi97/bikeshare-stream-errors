# Bike-Share Stream Error Benchmark

This repository contains the code, error profiles, cleaning reports, and evaluation results for my Master's thesis project on **real-world data errors in bike-share trip streams**.

The main idea is simple: most data quality benchmarks inject errors randomly (uniformly) into clean datasets. In real streaming data, however, errors follow time-of-day patterns, happen in bursts, and often co-occur with other anomalies. In this project, I analyze **51+ million real bike-share trips** across **8 cities and 3 different platforms**, clean representative streams, and build **profile-based streaming error benchmarks** to test how well different anomaly detectors behave compared to real-world streams.

---

## Research Questions & Pipeline Overview

1. **RQ1 (Error Profiling & Auditing):** What data errors actually occur in public bike-share streams, how often do they happen, and how precise are rule-based detectors?
2. **RQ2 (Cleanability):** Which structural errors can be reliably cleaned (remaining rate $r < 5\%$) without distorting valid edge cases?
3. **RQ3 (Realistic Benchmark Injection):** Does profile-based error injection reproduce real-stream error distributions (measured via **Jensen-Shannon Divergence**) and detector rankings (measured via **Kendall's $\tau$**) better than standard uniform random injection?

```mermaid
flowchart LR
    A[Raw Bike-Share Streams<br/>8 Systems / 51M+ Rows] --> B[RQ1: Error Profiling<br/>& Manual Audit 143 rows]
    B --> C[RQ2: Rule-Based Cleaning<br/>+ Change Logs]
    C --> D[Profile Extraction<br/>Hourly P, Bursts, Co-occurrence]
    D --> E[RQ3: 5 Benchmark Variants<br/>profile_1x, uniform_1x, 2x, burst, multi]
    E --> F[5 Detectors Evaluation<br/>JSD, F1, Kendall's Tau, No-FD Ablation]
```

---

## Datasets Covered (51,081,990 Trips)

| System | Platform | Raw Records | RQ1 Profiling | Manual Audit | RQ2 Cleaning | RQ3 Benchmark |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `baywheels` | Lyft (US) | 10,177,878 | Yes | — | — | — |
| `bluebikes` | Lyft (US) | 9,134,266 | Yes | Yes | Q3 2025 (1.67M) | Q3 2025 |
| `capitalbikeshare` | Lyft (US) | 12,683,655 | Yes | — | — | — |
| `citibike_jc` | Lyft (US) | 1,941,515 | Yes | — | — | — |
| `divvy` | Lyft (US) | 11,798,777 | Yes | — | — | — |
| `bergen` | Norway (UIP) | 504,876 | Yes | Yes | Full | Full |
| `oslo` | Norway (UIP) | 2,252,104 | Yes | — | — | — |
| `indego` | BCycle (US) | 2,588,919 | Yes | Yes | Full | Full |

---

## Key Findings

### 1. Platform-Specific Error Patterns (RQ1 & RQ2)
* **Bluebikes 25-Hour Auto-Timeout:** Unreturned classic bikes are automatically closed after $\approx 25\text{ hours}$ ($89{,}978\text{--}89{,}996\text{ s}$) with missing end coordinates and missing end station IDs.
* **Indego Virtual Station `3000`:** 100% of Indego's $41{,}447$ `missing_coords` rows ($1.60\%$) are tied to virtual station `3000` (a disguised missing value).
* **Indego Minute Rounding:** Timestamps are rounded to whole minutes, causing $96.2\%$ of `neg_or_zero_duration` flags ($772$ rows) to be $0\text{ s}$ same-station trips. Including `bike_id` in duplicate detection also eliminated $41{,}621$ false duplicate flags.
* **Cleanability (RQ2):** Across all three platforms, structural errors (`missing_coords`, `out_of_bounds_coords`, `impossible_speed_45kmh`, `fd_station_name`, `neg_or_zero_duration`) were completely cleaned ($r = 0.0\%$), while ambiguous outliers (`very_short_under_60s`, `long_over_2h`) were flagged rather than removed.

### 2. Profile-Based vs. Uniform Injection (RQ3)

To avoid artificial inflation from station-name functional dependency (`fd_station_name`) flags, we ran a controlled **no-FD ablation** (`src/ablation_no_fd.py`) on Bergen and Bluebikes (Indego has zero FD errors).

| Metric | Bergen (Norway) | Bluebikes (Lyft, Q3) | Indego (BCycle, Full) |
| :--- | :---: | :---: | :---: |
| Dominant Non-FD Error | `impossible_speed` (541) | `missing_coords` + 25h timeout (1,136) | `missing_coords` / station `3000` (41,447) |
| `JSD` (`profile_1x` vs. `uniform_1x`) | `0.003782` vs. `0.017078` (**4.52x better**) | `0.004542` vs. `0.033992` (**7.48x better**) | `0.000129` vs. `0.002724` (**21.12x better**) |
| `Kendall's tau` (`profile_1x` / `uniform_1x`) | `1.0` / `1.0` | **`0.8`** / `0.6` | `1.0` / `1.0` |
| Burst Masking on `D3_rolling_zscore` | `-4.07%` F1 drop | `-4.75%` F1 drop | `-1.64%` F1 drop |

* **Why Co-occurrence Matters:** On Bluebikes, because `profile_1x` preserves the real 25-hour timeout co-occurring with `missing_coords`, statistical and ML detectors (`D3_rolling_zscore`, `D4_global_iqr`, `D5_isolation_forest`) match their real-stream F1 scores almost identically. Under `uniform_1x`, their F1 scores collapse by **33x to 90x** and their ranking flips.

---

## Analytical Charts

### Hourly Error Distribution (Real Stream vs. Profile-Based vs. Uniform)

| Bergen | Bluebikes | Indego |
| :---: | :---: | :---: |
| ![Bergen Hourly](results/figures/rq3_hourly_distribution_bergen_all.png) | ![Bluebikes Hourly](results/figures/rq3_hourly_distribution_bluebikes_202507_202508_202509.png) | ![Indego Hourly](results/figures/rq3_hourly_distribution_indego_all.png) |

### Detector F1-Score Across Real Stream & Benchmark Variants

| Bergen | Bluebikes | Indego |
| :---: | :---: | :---: |
| ![Bergen F1](results/figures/rq3_detector_f1_bergen_all.png) | ![Bluebikes F1](results/figures/rq3_detector_f1_bluebikes_202507_202508_202509.png) | ![Indego F1](results/figures/rq3_detector_f1_indego_all.png) |

---

## Repository Structure

```text
bikeshare-stream-errors/
├── docs/
│   └── label_guide.md          # Manual audit rules & domain threshold justifications
├── results/
│   ├── figures/                # PNG plots for RQ3 hourly fidelity & detector F1
│   ├── audit_sample_labeled.csv# 143 manually audited records (RQ1 precision)
│   ├── cleaning_report_*.csv   # RQ2 before/after cleaning metrics
│   ├── error_profile_*.json    # Extracted real-stream error profiles
│   └── rq3_*.csv               # JSD, Kendall's tau, F1, and no-FD ablation tables
├── src/
│   ├── detectors.py            # Shared geospatial & kinematic helper functions
│   ├── clean.py                # RQ2 rule-based cleaning & change-log generator
│   ├── profile_errors.py       # Real-stream error profiler (hourly, burst, co-occurrence)
│   ├── inject.py               # RQ3 benchmark generator (5 variants with ground truth)
│   ├── evaluate_rq3.py         # 5-detector benchmark evaluation (JSD & Kendall's tau)
│   └── ablation_no_fd.py       # Controlled ablation excluding FD station-name errors
├── requirements.txt
└── .gitignore
```

*(Note: Raw, cleaned, and injected `.parquet` files and large `.csv` change logs are excluded via `.gitignore` to keep the repository lightweight.)*

---

## How to Reproduce

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Place extracted parquet files** in `data/extracted/<system>/` (e.g., `bergen`, `bluebikes`, `indego`).

3. **Run the full RQ2 + RQ3 pipeline (example for `bergen` and `indego`):**
   ```bash
   python src/clean.py bergen
   python src/profile_errors.py bergen
   python src/inject.py bergen --tag all
   python src/evaluate_rq3.py bergen --tag all
   python src/ablation_no_fd.py bergen --tag all

   python src/clean.py indego
   python src/profile_errors.py indego
   python src/inject.py indego --tag all
   python src/evaluate_rq3.py indego --tag all
   ```