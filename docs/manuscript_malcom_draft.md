# Draft Manuscript — MALCOM

> **Status:** working draft, belum siap submit. Dokumen ini mengikuti struktur New MALCOM Template, tetapi belum menggantikan file `.docx` resmi. Untuk scope manuscript, eksperimen klasifikasi ISPU/LinearSVC dan artefak `*_seed_summary.csv` tidak digunakan sebagai hasil penelitian utama.
>
> **Placeholder yang wajib diisi:** nama seluruh author, affiliation, corresponding email, acknowledgments, author bibliography, foto author, tanggal submission, dan final reference verification.

## English Title

**Cross-Station PM2.5 Forecasting in Indonesia Using OpenAQ Hourly Data**

## Judul Bahasa Indonesia

**Prediksi PM2.5 Antarstasiun di Indonesia Menggunakan Data Per Jam OpenAQ**

> Kedua title terdiri dari kurang dari 14 kata. Title ini sengaja tidak mengklaim algoritma baru atau generalisasi nasional.

## Authors and Affiliations

**[Author 1]¹**, **[Author 2]¹**, **[Author 3]¹**, **[Author 4]¹**

¹[Department], [Faculty/University], Indonesia

**Corresponding author:** [Full name], [Department], [Faculty/University], Indonesia.  
**Email:** [corresponding email]

## Abstract

Hourly PM2.5 forecasting is difficult to evaluate because a model can appear useful when tested only at stations seen during training. This study evaluates whether machine-learning regression provides improvement over persistence for 1-, 3-, 6-, and 24-hour horizons using an OpenAQ Indonesia snapshot. The pipeline uses historical PM2.5 and cyclic time features, Spark MLlib Linear Regression and Random Forest, persistence and diurnal persistence baselines, temporal cutoffs with horizon embargo, and five-fold held-out-station evaluation. Random Forest improves mean absolute error over persistence by 3.5%, 14.0%, 23.6%, and 6.5% across the four horizons in the held-out-station evaluation. In the later temporal test, the corresponding improvements are 3.9%, 14.8%, 24.1%, and 7.0%. A seven-day moving-block bootstrap keeps stations observed on the same date together and produces positive temporal-block intervals for the persistence comparison across all horizons and temporal splits. The results indicate that the practical value of the tested features is strongest at 3–6 hours. The study is an empirical evaluation of an OpenAQ snapshot, not a new forecasting algorithm or external validation of Indonesian air quality.

**Keywords:** cross-station forecasting, OpenAQ, PM2.5, persistence baseline, Random Forest

## Abstrak

Prediksi PM2.5 per jam sulit dievaluasi karena model dapat terlihat bermanfaat jika hanya diuji pada stasiun yang pernah digunakan saat training. Penelitian ini mengevaluasi apakah regresi machine learning memberi improvement terhadap persistence untuk horizon 1, 3, 6, dan 24 jam menggunakan snapshot OpenAQ Indonesia. Pipeline menggunakan historical PM2.5 dan fitur waktu cyclic, Linear Regression dan Random Forest dari Spark MLlib, baseline persistence dan diurnal persistence, temporal cutoff dengan horizon embargo, serta evaluasi five-fold held-out station. Pada evaluasi held-out station, Random Forest menurunkan mean absolute error terhadap persistence sebesar 3,5%, 14,0%, 23,6%, dan 6,5% pada keempat horizon. Pada temporal test yang lebih akhir, improvement-nya adalah 3,9%, 14,8%, 24,1%, dan 7,0%. Seven-day moving-block bootstrap mempertahankan stasiun pada tanggal yang sama dan menghasilkan interval temporal-block positif untuk perbandingan terhadap persistence pada seluruh horizon dan temporal split. Hasil menunjukkan bahwa nilai praktis fitur yang diuji paling kuat pada horizon 3–6 jam. Studi ini merupakan empirical evaluation pada snapshot OpenAQ, bukan forecasting algorithm baru atau external validation kualitas udara Indonesia.

**Kata Kunci:** OpenAQ, PM2.5, baseline persistence, prediksi antarstasiun, Random Forest

## 1. INTRODUCTION

PM2.5 is an important air-quality indicator whose concentration can change substantially across time and location. Short-horizon forecasting may support monitoring and operational decision-making, but model evaluation must distinguish performance on familiar stations from performance on stations excluded from training. A model that performs well only on stations seen during training does not necessarily provide useful evidence for deployment at another monitoring location.

Persistence is a necessary baseline in this setting. For short horizons, the latest observation can already be a strong forecast because adjacent PM2.5 observations are temporally correlated. Therefore, a complex model should be judged by its improvement over persistence rather than by its absolute error alone. A same-hour-previous-day baseline, referred to here as diurnal persistence, provides an additional comparison when the required observation is available.

Previous studies have used machine learning, deep learning, spatiotemporal models, multiple stations, and OpenAQ data for air-quality prediction [1]–[5]. These studies differ in temporal resolution, predictors, geographical coverage, target definition, and validation design. Consequently, their reported scores cannot be compared directly with this study. The combination of multiple horizons, persistence, and multiple stations is also not claimed as methodological novelty.

This study focuses on an empirical question: how much improvement over persistence is obtained by the tested Spark MLlib regressors when the forecast is evaluated at held-out stations and at later temporal blocks? The contributions are limited to: (1) an openly documented evaluation design for an OpenAQ Indonesia snapshot; (2) comparison of Linear Regression and Random Forest with persistence and diurnal persistence across four exact-hour horizons; (3) held-out-station results that exclude test stations from training; and (4) station-level and temporal-block robustness analyses that make the dependence structure explicit.

The study does not propose a new algorithm, does not claim Spark superiority, and does not claim that the snapshot represents all Indonesian monitoring sites. The research questions are:

1. Does either regression model improve MAE and RMSE over persistence across 1-, 3-, 6-, and 24-hour horizons?
2. Does the improvement remain when test stations are completely excluded from training?
3. Is the improvement consistent across stations and temporal blocks?

## 2. MATERIALS AND METHOD

### 2.1 Dataset and OpenAQ Snapshot

The dataset was obtained from OpenAQ API v3 through the hourly sensor resource `/v3/sensors/{sensor_id}/hours`, which provides hourly mean values [6]. The local raw snapshot contains 182,546 long-format rows from 83 OpenAQ locations, observed from 1 January 2025 to 2 December 2026 UTC. Of these rows, 175,586 have parameter `pm25`. The processed table contains 76 locations after preprocessing.

The exact snapshot is described in `docs/openaq_snapshot_manifest.json`, including row counts, timestamp range, parameter counts, file size, and SHA-256 hash. The raw CSV is not tracked in Git. Current location metadata for all 83 locations was retrieved from `/v3/locations/{location_id}` and stored in `docs/openaq_location_metadata.json`. This metadata is query-time metadata rather than historical provenance. Because the raw CSV does not retain `sensor_id`, current sensor candidates cannot be linked conclusively to each historical observation.

OpenAQ states that hourly values are mean values from measurements and that licensing depends on the original data provider [6]–[8]. The study therefore reports prediction performance for the observed snapshot and does not interpret the values as equivalent reference-monitor measurements or as population exposure estimates.

### 2.2 Preprocessing and Feature Construction

Null and negative values are removed before the analysis table is constructed. Measurements are pivoted into one row per location and timestamp, while an observed flag is retained before any imputation. PM2.5 target and baseline values are required to be observed; imputed PM2.5 values are not used as targets or baselines.

For an origin time \(t\) and horizon \(h\), the target is the observed PM2.5 value at exactly \(t+h\). A pair is discarded if the target timestamp does not match the exact horizon or if either required PM2.5 observation is unavailable. The model uses 13 predictors: current PM2.5, PM2.5 lag and difference features, 3-, 6-, and 24-hour rolling features, rolling dispersion and range features, and cyclic hour and month features. Timestamp-based windows are used rather than assuming that consecutive rows represent consecutive hours. Missing historical feature values are filled according to the implementation in `src/spark/03_pm25_regression.py`.

### 2.3 Models and Baselines

Two Spark MLlib regressors are evaluated:

- **Linear Regression:** `maxIter=50`, `regParam=0.1`.
- **Random Forest Regressor:** 80 trees, maximum depth 8, subsampling rate 0.8, seed 42.

The primary baseline is persistence, which predicts the target using PM2.5 at the origin time. Diurnal persistence uses the PM2.5 observation exactly 24 hours before the origin time. It is evaluated only where that observation is available. At the 24-hour horizon, diurnal persistence and persistence are numerically identical for valid pairs.

### 2.4 Temporal and Held-Out-Station Evaluation

For each horizon, valid forecast origins are ordered by time. The 60th and 80th percentiles are used as temporal cutoffs. Training origins end one full horizon before the applicable cutoff, creating an embargo so that a training target does not cross the test boundary.

Two temporal tests are reported:

1. **Temporal middle:** training through the 60th percentile with embargo; test origins in the interval after the 60th and through the 80th percentile.
2. **Temporal late:** training through the 80th percentile with embargo; test origins after the 80th percentile.

For held-out-station evaluation, stations with valid test pairs after the 80th-percentile cutoff are randomly assigned with seed 42 to five disjoint folds. All observations from the held-out stations are excluded from that fold's training set. Each eligible station occurs in exactly one test fold. The latest run covered 55 eligible stations for every horizon.

### 2.5 Metrics and Robustness Analysis

The primary metrics are mean absolute error (MAE) and root mean square error (RMSE). Relative improvement is reported as MAE skill:

\[
\mathrm{MAE\ skill}=1-\frac{\mathrm{MAE}_{model}}{\mathrm{MAE}_{baseline}}.
\]

Station-level uncertainty uses paired bootstrap resampling with stations as the sampling unit and 2,000 replicates. This avoids treating every hourly observation as an independent replicate. A separate temporal robustness analysis aggregates absolute-error sums by station and date, then performs a seven-day moving-block bootstrap with 5,000 replicates. All stations observed on a sampled date are retained together. The resulting interval is conditional on the evaluated stations and test dates; it is not an external validation interval or a national-population confidence interval.

### 2.6 Research Workflow

The workflow is:

```text
OpenAQ hourly snapshot
        ↓
Quality filtering and observed flags
        ↓
Location–timestamp pivot and feature construction
        ↓
Exact-horizon target pairing
        ↓
Temporal cutoff and horizon embargo
        ├── Temporal middle and late tests
        └── Five held-out-station folds
                    ↓
       Linear Regression / Random Forest
                    ↓
      Persistence and diurnal persistence
                    ↓
       MAE, RMSE, skill, station bootstrap
                    ↓
            Temporal-block bootstrap
```

This flowchart should be redrawn as a native Word figure for the final MALCOM submission. The final figure caption should be placed below the figure according to the template.

## 3. RESULTS AND DISCUSSION

### 3.1 Snapshot and Evaluation Coverage

The raw snapshot contains 83 locations and 175,586 PM2.5 rows. Preprocessing retains 76 locations. Exact-horizon pairing and the test cutoffs produce 55 eligible held-out stations for each horizon. The number of test pairs in the late temporal test is 31,967, 31,646, 31,419, and 30,630 for horizons 1, 3, 6, and 24 hours, respectively. The corresponding middle temporal test counts are 31,866, 31,522, 31,332, and 30,543.

**Table 1. Dataset and evaluation coverage.**

| Item | Value |
|---|---:|
| Raw long-format rows | 182,546 |
| PM2.5 rows | 175,586 |
| Raw OpenAQ locations | 83 |
| Processed locations | 76 |
| Held-out eligible stations per horizon | 55 |
| Forecast horizons | 1, 3, 6, 24 hours |
| Held-out station folds | 5 |
| Station bootstrap replicates | 2,000 |
| Temporal-block bootstrap replicates | 5,000 |

### 3.2 Held-Out-Station Results

**Table 2. Random Forest MAE skill in five held-out-station folds.**

| Horizon | Mean MAE skill | Skill SD | Minimum | Maximum | Positive station-CI lower bounds |
|---:|---:|---:|---:|---:|---:|
| 1 hour | 3.5% | 1.0% | 2.1% | 4.7% | 1/5 |
| 3 hours | 14.0% | 3.2% | 9.9% | 18.0% | 4/5 |
| 6 hours | 23.6% | 4.1% | 17.8% | 28.7% | 5/5 |
| 24 hours | 6.5% | 1.3% | 5.0% | 8.0% | 2/5 |

Random Forest improves over persistence at every horizon in the held-out-station evaluation. The largest average improvement occurs at six hours, followed by three hours. The one-hour improvement is small, although all five fold-level point estimates are positive. The 24-hour improvement is also positive but less consistent according to the station-level interval check.

Compared with diurnal persistence, Random Forest achieves mean MAE skill of 46.2%, 15.7%, 7.1%, and 6.5% for 1-, 3-, 6-, and 24-hour horizons. The relatively high one-hour result should not be interpreted as a universal advantage over all forecasting baselines: it is calculated on the paired subset where the 24-hour-prior observation is available. At 24 hours the two persistence definitions coincide.

### 3.3 Temporal Results

**Table 3. Random Forest temporal evaluation.**

| Horizon | Middle temporal MAE skill | Late temporal MAE skill | Middle vs diurnal | Late vs diurnal |
|---:|---:|---:|---:|---:|
| 1 hour | 6.8% | 3.9% | 52.1% | 46.3% |
| 3 hours | 16.0% | 14.8% | 24.4% | 16.3% |
| 6 hours | 23.2% | 24.1% | 13.5% | 7.5% |
| 24 hours | 8.7% | 7.0% | 8.7% | 7.0% |

The temporal results preserve the main pattern from the held-out-station evaluation. The six-hour horizon produces the largest improvement in both temporal periods. The late-period result is close to the middle-period result at six hours, while the one-hour result decreases from 6.8% to 3.9%. This difference indicates that performance is not constant across time, even though the direction of the persistence comparison remains positive in the reported temporal tests.

### 3.4 Temporal-Block Bootstrap Results

**Table 4. Seven-day temporal-block 95% CI for Random Forest MAE skill versus persistence.**

| Horizon | Middle temporal CI | Late temporal CI | Positive fraction, middle | Positive fraction, late |
|---:|---:|---:|---:|---:|
| 1 hour | [4.1%, 9.1%] | [1.2%, 6.7%] | 1.0000 | 0.9986 |
| 3 hours | [11.4%, 20.1%] | [10.5%, 19.1%] | 1.0000 | 1.0000 |
| 6 hours | [17.3%, 28.7%] | [19.5%, 27.9%] | 1.0000 | 0.9848 |
| 24 hours | [4.1%, 12.9%] | [1.4%, 12.1%] | 1.0000 | 0.9926 |

The temporal-block intervals remain above zero for the reported percentile ranges, although the late-period interval at one hour is relatively close to zero. This supports a positive conditional skill estimate across the observed test dates, but it does not establish that the same interval would hold for a new period, a new provider, or the national monitoring population.

### 3.5 Discussion

The results answer the first research question affirmatively for the tested snapshot: both the point estimates and the temporal-block bootstrap results show improvement over persistence at all four horizons for Random Forest. The improvement is horizon-dependent rather than monotonic. It peaks at six hours and decreases at 24 hours, suggesting that the tested historical and cyclic features add the most value at intermediate horizons in this dataset.

The second question is addressed by the held-out-station design. The model is evaluated on stations excluded entirely from training, and the gain remains positive in every fold at the point-estimate level. This is evidence against a conclusion that the reported gain is only caused by testing on familiar stations. It is not evidence of generalization to every Indonesian station because the eligible stations come from one snapshot and have heterogeneous data availability and metadata.

The third question is addressed through station-level bootstrap and temporal-block analysis. The station-level results are most consistent at six hours, while the one- and 24-hour results have fewer folds with positive lower bounds. The temporal-block results are positive, but the resampling unit is a date block within the observed test period. The two analyses answer different robustness questions and should not be treated as independent replications.

### 3.6 Limitations and Reproducibility

Several limitations constrain the interpretation. First, the raw snapshot does not preserve sensor IDs, so current API metadata cannot establish historical sensor provenance for each row. Second, OpenAQ aggregates sources with different instruments and providers; calibration, measurement uncertainty, and reference-monitor equivalence are not available in this analysis. Third, exact-horizon pairing selects periods with both origin and target observations, which may introduce coverage bias. Fourth, the temporal-block bootstrap is conditional on the observed stations and test dates and is not an external validation. Fifth, the literature mapping in this repository is an initial audit rather than a PRISMA systematic review.

The code, split rules, metrics, station-level results, station-day results, data manifest, and query-time metadata are retained in the repository. The raw CSV is excluded from Git because of size and source-data licensing considerations. Reproduction requires access to the same snapshot or an explicitly documented replacement snapshot, the project environment, and the OpenAQ attribution and source-license conditions applicable to the data.

## 4. CONCLUSION

This study evaluated hourly PM2.5 regression at 1-, 3-, 6-, and 24-hour horizons using an OpenAQ Indonesia snapshot. Random Forest improved MAE over persistence in five held-out-station folds and in two temporal test periods. The strongest and most consistent improvement occurred at the three- and six-hour horizons, with the largest point estimate at six hours. Seven-day temporal-block bootstrap intervals for the persistence comparison remained positive across the reported temporal periods, conditional on the evaluated stations and test dates.

The contribution is an empirical comparison and evaluation design, not a new forecasting algorithm. The results should be interpreted as evidence for this snapshot and its eligible stations, not as a claim about national air-quality forecasting performance. Future work should preserve sensor-level provenance, add an independently collected test period, and validate predictions against appropriately documented reference monitors or provider-specific quality information.

## ACKNOWLEDGMENTS

**[Complete only if an institution or funding agency directly supported this work.]**

## REFERENCES

> The following list is a working reference list. Every entry must be checked against the publisher or DOI page and cited consistently in the final manuscript. The final MALCOM manuscript should use the journal’s required IEEE formatting.

[1] D. A. Safira, H. Kuswanto, and M. Ahsan, “Improving the Forecast Accuracy of PM2.5 Using SETAR-Tree Method: Case Study in Jakarta, Indonesia,” *Atmosphere*, vol. 16, no. 1, Art. no. 23, 2025, doi: 10.3390/atmos16010023.

[2] I. G. N. M. Jaya and H. Folmer, “High-Resolution Spatiotemporal Forecasting with Missing Observations Including an Application to Daily Particulate Matter 2.5 Concentrations in Jakarta Province, Indonesia,” *Mathematics*, vol. 12, no. 18, Art. no. 2899, 2024, doi: 10.3390/math12182899.

[3] S. Febrian and S. D. Permai, “PM2.5 Index Prediction in Central Jakarta Using Pollution and Meteorological Data With CNN-LSTM,” *E3S Web of Conferences*, vol. 680, Art. no. 00067, 2025, doi: 10.1051/e3sconf/202568000067.

[4] K. Khati and D. Khati, “Forecasting Hourly PM2.5 Changes at Two Monitoring Stations in Kathmandu with Open Data: Explainable Machine Learning Benchmarked Against Persistence,” EarthArXiv preprint, 2026, doi: 10.31223/X58811.

[5] S. Shukla and G. Goel, “Does a Station Graph Help? Multi-Horizon PM2.5 Forecasting at Twelve Beijing Monitoring Stations,” *International Journal of Computer Sciences and Engineering*, vol. 14, no. 11, pp. 27–37, 2026, doi: 10.26438/ijcse.v14i11.7606.

[6] OpenAQ, “Measurements,” OpenAQ Documentation. [Online]. Available: https://docs.openaq.org/resources/measurements. [Accessed: Dec. 9, 2026].

[7] OpenAQ, “Frequently Asked Questions,” OpenAQ Documentation. [Online]. Available: https://docs.openaq.org/about/faq. [Accessed: Dec. 9, 2026].

[8] OpenAQ, “Licenses,” OpenAQ Documentation. [Online]. Available: https://docs.openaq.org/resources/licenses. [Accessed: Dec. 9, 2026].

[9] World Health Organization, *WHO Global Air Quality Guidelines: Particulate Matter (PM2.5 and PM10), Ozone, Nitrogen Dioxide, Sulfur Dioxide and Carbon Monoxide*. Geneva, Switzerland: WHO, 2021.

## AUTHOR BIBLIOGRAPHY

### [Author 1]

**[Insert author photo.]**  
[Write a brief biography covering affiliation, research interests, and relevant experience.]

### [Author 2]

**[Insert author photo.]**  
[Write a brief biography covering affiliation, research interests, and relevant experience.]

### [Author 3]

**[Insert author photo.]**  
[Write a brief biography covering affiliation, research interests, and relevant experience.]

### [Author 4]

**[Insert author photo.]**  
[Write a brief biography covering affiliation, research interests, and relevant experience.]

## Submission Checklist

- [ ] Replace all author, affiliation, email, biography, and photo placeholders.
- [ ] Redraw the workflow as a native Word figure and add a figure caption below it.
- [ ] Convert tables to the MALCOM Word format; keep table title above each table.
- [ ] Verify every citation and reference using the publisher/DOI record.
- [ ] Add original-provider attribution required by OpenAQ metadata and source terms.
- [ ] Confirm whether an Acknowledgments section is needed.
- [ ] Check manuscript length is 6–11 pages after Word formatting.
- [ ] Complete and sign `Publication Ethics Statement.docx` only after all authors approve it.
- [ ] Check the current MALCOM template, scope, fees, and submission status before submission.
