# Manual Audit Label Guide (RQ1)

This guide defines the labeling rules used to manually audit the 143 stratified sample records in `results/audit_sample_labeled.csv`. Its purpose is to keep error assessment consistent, transparent, and reproducible across the three bike-share platforms studied (**Lyft**, **Norway / Urban Infrastructure Partner**, and **BCycle**).

---

## 1. Label Definitions

Each flagged record is assigned one of three mutually exclusive labels in the `audit_label` column, along with a short justification in `notes`:

* **`confirmed` (Definite Data Error):** The record is physically, logically, or technically impossible, or it is missing essential trip information that should be present according to the platform's rules.
* **`plausible_but_rare` (Valid Edge Case — Not an Error):** The record looks unusual statistically, but it can realistically happen in real-world bike-share operations without any system or sensor failure.
* **`not_assessable` (Ambiguous Without External Context):** From the single trip record alone, it is impossible to tell whether the anomaly was caused by a real user action or a system/logging fault.

---

## 2. Error-Type Decision Rules

### 2.1 Impossible Speed (`impossible_speed_45kmh`)
* **Threshold Justification:** Straight-line (Haversine) speed above **$45\text{ km/h}$** is used as a conservative domain heuristic. Shared city bikes are heavy ($\approx 20\text{ kg}$) and typically average $10\text{--}15\text{ km/h}$. Legal e-bike assist limits are $25\text{ km/h}$ in Europe/Norway and $32\text{ km/h}$ ($20\text{ mph}$) in the US. Because Haversine distance is always shorter than actual street distance, a straight-line average above $45\text{ km/h}$ implies real street speeds of $55\text{--}65+\text{ km/h}$, which is physically impossible.
* **Labeling Rules:**
  * Clear physical impossibility (e.g., $3\text{ km}$ in $67\text{ s}$ or $600\text{ m}$ in $9\text{ s}$) $\rightarrow$ **`confirmed`**.
  * **Indego Minute-Rounding Exception:** Indego timestamps are rounded to whole minutes. A trip reported as $60\text{ s}$ could have lasted up to $119\text{ s}$. If recalculating with $119\text{ s}$ drops the speed into a realistic range ($\le 30\text{ km/h}$) $\rightarrow$ **`plausible_but_rare`**; if it remains borderline $\rightarrow$ **`not_assessable`**; if it is still impossible $\rightarrow$ **`confirmed`**.

### 2.2 Missing Coordinates (`missing_coords`)
* Missing start or end latitude/longitude $\rightarrow$ **`confirmed`**.
* **Platform-Specific Patterns Identified:**
  * **Bluebikes (Lyft):** Co-occurs with missing `end_station_id` and a duration of $89{,}978\text{--}89{,}996\text{ s}$ ($\approx 25\text{ hours}$), indicating an automatic system timeout for unreturned/improperly docked bikes.
  * **Indego (BCycle):** 100% of `missing_coords` rows ($41{,}447$ records) co-occur with virtual station ID **`3000`** (a disguised missing value used for manual/administrative trip closures).

### 2.3 Missing Station ID (`missing_station_id` / `classic_missing_station`)
* If `rideable_type == classic_bike` (must be locked at a physical dock) $\rightarrow$ **`confirmed`**.
* If `rideable_type == electric_bike` (dockless parking is permitted on Lyft systems) $\rightarrow$ **`plausible_but_rare`** (noted as `dockless e-bike`).

### 2.4 Negative or Zero Duration (`neg_or_zero_duration`)
* Strictly negative duration (`ended_at < started_at`) $\rightarrow$ **`confirmed`**.
* **Indego Zero-Duration (`duration_sec == 0`):** Because Indego rounds timestamps to the minute, trips starting and ending at the same station within the same minute appear as $0\text{ s}$ ($96.2\%$ of Indego's `neg_or_zero_duration` flags). Since these may be valid quick cancellations (e.g., flat tire check) $\rightarrow$ **`not_assessable`**.

### 2.5 Out-of-Bounds Coordinates (`out_of_bounds_coords`)
* Coordinates at `(0, 0)` (Null Island / disguised missing) or outside the city's geographic bounding box $\rightarrow$ **`confirmed`**.

### 2.6 Very Short Trips (`very_short_under_60s`)
* Same start/end station (or $< 50\text{ m}$ apart) with duration $15\text{--}59\text{ s}$ (likely a user checking out and immediately returning a faulty bike) $\rightarrow$ **`plausible_but_rare`**.
* Short duration combined with impossible distance/speed $\rightarrow$ **`confirmed`**.

### 2.7 Long Trips (`long_over_2h`)
* Duration between $2\text{ h}$ and $\approx 6\text{ h}$ with valid start/end stations (e.g., leisure/tourism) $\rightarrow$ **`plausible_but_rare`**.
* Duration matching the $\approx 25\text{ h}$ auto-timeout with missing end coordinates/station, or virtual station `3000` $\rightarrow$ **`confirmed`**.
* Ambiguous multi-hour trips with very short distance where user hold vs. dock lock failure cannot be distinguished $\rightarrow$ **`not_assessable`**.

---

## 3. Audit Summary (143 Records)

* **`confirmed`:** 67 records
* **`plausible_but_rare`:** 53 records
* **`not_assessable`:** 23 records

Full record-level labels and notes are stored in `results/audit_sample_labeled.csv`.