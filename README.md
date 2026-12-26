# Bike-Share Stream Error Benchmark

This repository contains the code, error profiles, cleaning reports, and evaluation results for my Master's thesis project on **real-world data errors in bike-share trip streams**.

The main idea is simple: most data quality benchmarks inject errors randomly (uniformly) into clean datasets. In real streaming data, however, errors follow time-of-day patterns, happen in bursts, and often co-occur with other anomalies. In this project, I analyze **51+ million real bike-share trips** across **8 cities and 3 different platforms**, clean representative streams, build **profile-based and stream-extended error benchmarks**, and evaluate **12 detectors** (7 external data-quality/ML/streaming tools + 5 internal baselines).

---

## Research Questions & Pipeline Overview

1. **RQ1 (Error Profiling & Auditing):** What data errors actually occur in public bike-share streams, how often do they happen, and how precise are rule-based detectors?
2. **RQ2 (Cleanability):** Which structural errors can be reliably cleaned (remaining rate $r < 5\%$) without distorting valid edge cases?
3. **RQ3 (Realistic Benchmark Injection):** Does profile-based error injection reproduce real-stream error distributions (measured via **Jensen-Shannon Divergence**) and detector rankings (measured via **Kendall's $\tau$**) better than standard uniform random injection?
4. **RQ4 (Tool & Stream Benchmark Evaluation):** How do commercial/open-source schema validators (`Pandera`, `Great Expectations`), batch anomaly detectors (`IsolationForest`, `PyOD HBOS/ECOD`), and online streaming models (`River Half-Space Trees`) perform across 12 real-world and stream-specific error categories?

```mermaid
flowchart LR
    A[Raw Bike-Share Streams<br/>8 Systems / 51M+ Rows] --> B[RQ1: Error Profiling<br/>& Extended Audit]
    B --> C[RQ2: Rule-Based Cleaning<br/>+ Change Logs]
    C --> D[Profile Extraction<br/>Hourly P, Bursts, Co-occurrence]
    D --> E[RQ3: 6 Benchmark Variants<br/>profile_1x, uniform_1x, 2x, burst, multi, stream_extended]
    E --> F[RQ3/RQ4 Evaluation<br/>7 External Tools + 5 Internal Baselines<br/>JSD, Kendall's Tau, P/R/F1, Outage Windows]
```

---

## Datasets Covered (51,081,990 Trips)

| System | Platform | Raw Records | RQ1 Profiling | Manual Audit | RQ2 Cleaning | RQ3/RQ4 Benchmark |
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
- **Bluebikes 25-Hour Auto-Timeout:** Unreturned classic bikes are automatically closed after $\approx 25\text{ hours}$ ($89{,}978\text{--}89{,}996\text{ s}$) with missing end coordinates and missing end station IDs.
- **Indego Virtual Station `3000`:** 100% of Indego's $41{,}447$ `missing_coords` rows ($1.60\%$) are tied to virtual station `3000` (a disguised missing value).
- **Indego Minute Rounding:** Timestamps are rounded to whole minutes, causing $96.2\%$ of `neg_or_zero_duration` flags ($772$ rows) to be $0\text{ s}$ same-station trips. Including `bike_id` in duplicate detection also eliminated $41{,}621$ false duplicate flags.
- **Cleanability (RQ2):** Across all three platforms, structural errors (`missing_coords`, `out_of_bounds_coords`, `impossible_speed_45kmh`, `fd_station_name`, `neg_or_zero_duration`) were completely cleaned ($r = 0.0\%$), while ambiguous outliers (`very_short_under_60s`, `long_over_2h`) were flagged rather than removed.

### 2. Profile-Based vs. Uniform Injection (RQ3)

To avoid artificial inflation from station-name functional dependency (`fd_station_name`) flags, we ran a controlled **no-FD ablation** (`src/ablation_no_fd.py`) on Bergen and Bluebikes (Indego has zero FD errors).

| Metric | Bergen (Norway) | Bluebikes (Lyft, Q3) | Indego (BCycle, Full) |
| :--- | :---: | :---: | :---: |
| Dominant Non-FD Error | `impossible_speed` (541) | `missing_coords` + 25h timeout (1,136) | `missing_coords` / station `3000` (41,447) |
| `JSD` (`profile_1x` vs. `uniform_1x`) | `0.003782` vs. `0.017078` (**4.52x better**) | `0.004542` vs. `0.033992` (**7.48x better**) | `0.000129` vs. `0.002724` (**21.12x better**) |
| `Kendall's tau` (`profile_1x` / `uniform_1x`) | `1.0` / `1.0` | **`0.8`** / `0.6` | `1.0` / `1.0` |
| Burst Masking on `D3_rolling_zscore` | `-4.07%` F1 drop | `-4.75%` F1 drop | `-1.64%` F1 drop |

- **Why Co-occurrence Matters:** On Bluebikes, because `profile_1x` preserves the real 25-hour timeout co-occurring with `missing_coords`, statistical and ML detectors (`D3_rolling_zscore`, `D4_global_iqr`, `D5_isolation_forest`) match their real-stream F1 scores almost identically. Under `uniform_1x`, their F1 scores collapse by **33x to 90x** and their ranking flips.

### 3. Stream-Extended Benchmark & External Tools Evaluation (RQ4)

We evaluated 7 external tools alongside 5 internal baselines on the `stream_extended` benchmark covering **12 error types** (including `disguised_epoch_ts`, `incorrect_ref_orphan_station`, `unit_mismatch_duration`, `stale_timestamp`, `out_of_order_arrival`) plus **3 injected daytime outage windows** (`missing_tuple_window`, detected at **3/3 = 100% window recall** on all three platforms).

| Tool | Bergen F1 | Indego F1 | Bluebikes F1 | Mean F1 | Mean Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Pandera (Schema)** | 0.108 | 0.864 | 0.195 | 0.389 | 0.44 |
| **Pandera (Full Rules)** | **0.521** | 0.073 | **0.561** | 0.385 | 7.57 |
| **Great Expectations** | 0.161 | **0.886** | 0.281 | **0.442** | 4.77 |
| **Sklearn IForest** | 0.060 | 0.440 | 0.068 | 0.189 | 8.00 |
| **PyOD HBOS** | 0.140 | 0.369 | 0.157 | 0.222 | 4.43 |
| **PyOD ECOD** | 0.192 | 0.226 | 0.184 | 0.201 | 3.52 |
| **River HST (Stream, 100k)** | 0.123 | 0.551 | 0.179 | 0.284 | 3.33 |

- **Schema Validators vs. Relational/Stream Errors:** `Pandera (Schema)` and `Great Expectations` maintain near-perfect Precision (`0.998–1.000`) and excel on Indego (`F1 = 0.864–0.886`) where single-column `missing_coords` dominates, but drop to `F1 = 0.108–0.281` on Bergen and Bluebikes where relational `fd_station_name` dominates.
- **Timestamp Granularity Pitfall:** `Pandera (Full Rules)` achieves `Recall ≈ 1.000` everywhere and leads on Bergen (`0.521`) and Bluebikes (`0.561`), but collapses on Indego (`F1 = 0.073`, `P = 0.038`) because minute-level timestamps cause naive `arr_diff == 0` stale checks to flag 58.7% of valid trips.
- **Blind Spot of Unsupervised ML/Streaming Models:** While `PyOD ECOD` excels on numerical/kinematic outliers (`impossible_speed`, `out_of_bounds_coords`) and `PyOD HBOS` / `River HST` capture duplicates and stale bursts, all statistical/ML models fail on textual functional dependencies (`fd_station_name` recall `< 3%`).

---

## Analytical Charts

### Hourly Error Distribution (Real Stream vs. Profile-Based vs. Uniform)

| Bergen | Bluebikes | Indego |
| :---: | :---: | :---: |
| ![Bergen Hourly](results/figures/rq3_hourly_distribution_bergen_all.png) | ![Bluebikes Hourly](results/figures/rq3_hourly_distribution_bluebikes_202507_202508_202509.png) | ![Indego Hourly](results/figures/rq3_hourly_distribution_indego_all.png) |

### Detector F1-Score Across Real Stream & Benchmark Variants (RQ3)

| Bergen | Bluebikes | Indego |
| :---: | :---: | :---: |
| ![Bergen F1](results/figures/rq3_detector_f1_bergen_all.png) | ![Bluebikes F1](results/figures/rq3_detector_f1_bluebikes_202507_202508_202509.png) | ![Indego F1](results/figures/rq3_detector_f1_indego_all.png) |

### External Tools vs. Internal Baselines (`stream_extended`, RQ4)

![Per-Error-Type Recall Heatmap](results/thesis_artifacts/fig1_recall_heatmap.png)

| Overall F1 Across Platforms | Precision vs. Recall Trade-off |
| :---: | :---: |
| ![F1 by Platform](results/thesis_artifacts/fig2_f1_by_platform.png) | ![PR Trade-off](results/thesis_artifacts/fig3_precision_recall_tradeoff.png) |

---

## Repository Structure

```text
bikeshare-stream-errors/
├── docs/
│   └── label_guide.md              # Manual audit rules & domain threshold justifications
├── results/
│   ├── figures/                    # PNG plots for RQ3 hourly fidelity & detector F1
│   ├── thesis_artifacts/           # Final publication-ready PDF/PNG figures & LaTeX tables
│   ├── audit_sample_labeled.csv    # 143 manually audited records (RQ1 precision)
│   ├── cleaning_report_*.csv       # RQ2 before/after cleaning metrics
│   ├── error_profile_*.json        # Extracted real-stream error profiles
│   ├── injected_manifest_*.json    # Benchmark ground-truth & outage window manifests
│   ├── rq3_*.csv                   # JSD, Kendall's tau, F1, and no-FD ablation tables
│   └── tools_*.csv                 # External tools & internal baselines benchmark results
├── src/
│   ├── detectors.py                # Shared geospatial & kinematic helper functions
│   ├── audit_extended_errors.py    # Extended error & stream-artifact auditor across systems
│   ├── clean.py                    # RQ2 rule-based cleaning & change-log generator
│   ├── profile_errors.py           # Real-stream error profiler (hourly, burst, co-occurrence)
│   ├── inject.py                   # Benchmark generator (6 variants incl. stream_extended)
│   ├── evaluate_rq3.py             # RQ3 5-detector evaluation (JSD & Kendall's tau)
│   ├── ablation_no_fd.py           # Controlled ablation excluding FD station-name errors
│   ├── detectors_tools.py          # RQ4 benchmark (Pandera, GX, IForest, PyOD, River + baselines)
│   └── make_thesis_artifacts.py    # Consolidates results into LaTeX tables & 300 DPI figures
├── requirements.txt                # Locked Python 3.12 dependencies
└── .gitignore
```

*(Note: Raw, cleaned, and injected `.parquet` files and large `.csv` change logs are excluded via `.gitignore` to keep the repository lightweight.)*

---

## How to Reproduce

1. **Create a Python 3.12 virtual environment and install locked dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Place extracted parquet files** in `data/extracted/<system>/` (e.g., `bergen`, `bluebikes`, `indego`).

3. **Run the RQ2 + RQ3 pipeline (example for `bergen` and `indego`):**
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

4. **Run the RQ4 stream-extended benchmark and generate thesis artifacts:**
   ```bash
   python src/inject.py bergen --only-extended
   python src/inject.py indego --only-extended
   python src/inject.py bluebikes --tag 202507_202508_202509 --only-extended

   python src/detectors_tools.py bergen --variant stream_extended --river-max-rows 100000 --include-internal-baselines
   python src/detectors_tools.py indego --variant stream_extended --river-max-rows 100000 --include-internal-baselines
   python src/detectors_tools.py bluebikes --tag 202507_202508_202509 --variant stream_extended --river-max-rows 100000 --include-internal-baselines

   python src/make_thesis_artifacts.py
   ```