<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="TerraWatch AI logo" width="120">
  </picture>
</p>

<h1 align="center"><b>Terra</b>Watch AI</h1>
<p align="center"><i>Earth System Trend Detective: can we see the fire season coming?</i></p>

TerraWatch AI links long-term climate trends in South Sumatra, Indonesia, to satellite-detected fire activity, and turns that link into a weekly, explainable, cell-level risk estimate. It was built for the **NASA Space Apps Challenge 2026 (Jakarta)**, challenge *Be An Earth System Trend Detective!*

> **Status:** research prototype. It estimates the probability of **satellite fire detections**, not of fire ignition, and it is not an operational alarm system.

## What it answers

| Challenge question | Answer for South Sumatra |
|---|---|
| What is changing? | No significant long-term rainfall trend (Mann-Kendall p = 0.91). Dry extremes stand out instead. |
| How much? | Sen's slope +1.7 mm/yr (95% CI -29 to +25). Dry spells of up to 35 days. |
| Where? | Fire detections cluster: 37% fall in 10% of the 0.25° cells. |
| Significant? | Trend: no. Dry years vs fire: yes (see below). |

## Key results

**Regional analysis (submission, NASA GPM IMERG V07 + FIRMS MODIS Terra, 2001-2024)**

- Aug-Oct rainfall vs fire detections: Spearman rho = -0.92 (24 years, p < 0.001). Province-only check: rho = -0.91. Correlation, not causation.
- 42% of all detections fell in 3 years: 2006, 2015, 2019.
- Regional weekly model, walk-forward 2010-2024: PR-AUC 0.87 (rain + soil) vs 0.37 (season only).

**Cell-level model (0.25° grid, 133 cells inside the province)**

Target: at least one qualifying FIRMS detection in the cell during days t+1 to t+7. Overall positive rate 5.1% in the walk-forward period. Each year from 2010 to 2024 is predicted using only earlier years (7-day gap), 103,873 cell-weeks.

| Feature set | PR-AUC | PR-AUC, onset weeks* |
|---|---|---|
| No-skill reference (positive rate) | 0.051 | 0.030 |
| Season only | 0.172 | 0.085 |
| Cell climatology | 0.214 | 0.111 |
| Persistence (naive) | 0.227 | 0.030 |
| Cell fire history | 0.444 | 0.157 |
| Position + environment (no fire history) | 0.399 | 0.207 |
| **Fire history + environment (final model)** | **0.520** | **0.261** |

\*Onset weeks: cells with no detection in the previous 7 days (98,599 rows).

Final model: ROC-AUC 0.912. Calibrated Brier score 0.0333 vs 0.0482 for always predicting the base rate.

Differences are reported with 95% intervals from a bootstrap over **years** (weeks within a year are not independent):

- Fire history vs cell climatology: +0.224 (+0.158 to +0.269).
- Environment added on top of fire history: +0.073 (+0.052 to +0.104) with gridded inputs, +0.044 (+0.017 to +0.084) with regional averages. **The intervals overlap, so "gridded is better" is not established.**
- Peat map added to the full model: +0.001 (-0.003 to +0.004), no gain. Peat is kept only as an explanatory layer.

**Reliability (out-of-sample, fixed risk categories)**

| Category | Cell-weeks | Mean predicted | Observed |
|---|---|---|---|
| Low (<5%) | 83,039 | 1.1% | 1.0% |
| Moderate (5-15%) | 12,073 | 8.5% | 8.5% |
| Elevated (15-30%) | 4,313 | 21.2% | 22.6% |
| High (30-50%) | 2,379 | 38.8% | 41.8% |
| Very high (≥50%) | 2,069 | 68.0% | 70.4% |

High and Very high are about 4.3% of cell-weeks but hold about 46% of active cell-weeks. The Low category still holds about 15%. Category cutoffs are provisional UI choices fixed in advance, not validated operational thresholds.

SHAP (model behaviour, not causes): the largest influences are 60-day rainfall, days since last fire, 90-day rainfall and 30-day rainfall.

**Do not compare** regional PR-AUC (0.87) with cell-level PR-AUC (0.52): the labels are different.

## Figures

**Regional analysis (submission)**

| | |
|---|---|
| Rainfall trend (Sen's slope, annual and Jun-Sep) | ![Rainfall trend](results/figures/fig_trend.png) |
| Monthly rainfall anomalies (robust z-score) | ![Rainfall anomaly](results/figures/fig_anomaly.png) |
| Longest dry spell per year | ![Dry spell](results/figures/fig_dryspell.png) |
| Rainfall vs fire detections | ![Rainfall and fire](results/figures/fig_fire_link.png) |
| Fire detections inside South Sumatra | ![Fire density](results/figures/fig_fire_density_province.png) |
| Regional model, precision-recall | ![ML results](results/figures/fig_ml.png) |
| Regional model, walk-forward (3 years with most fire) | ![Walk-forward](results/figures/fig_walkforward.png) |
| Regional model, leave-one-year-out | ![LOYO](results/figures/fig_loyo.png) |
| Regional model, SHAP | ![SHAP](results/figures/fig_shap_summary.png) |

**Cell-level model**

| | |
|---|---|
| Reliability by risk category | ![Reliability](results/fig_reliability_cells.png) |
| SHAP, final cell-level model | ![SHAP cells](results/fig_shap_cells.png) |
| Example week, Sep 2015 (high-activity year) | ![Map 2015](results/map_2015-09-02.png) |
| Example week, Sep 2022 | ![Map 2022](results/map_2022-09-28.png) |

The 2012 and 2015 example weeks were picked because they had the most activity (best case), so they show what the model can do, not typical weeks.

## How it works

1. **Data:** daily rainfall (GPM IMERG Final V07), monthly soil wetness (MERRA-2), active fires (FIRMS MODIS C6.1, Terra only, confidence ≥ 50, vegetation-fire type, 2001-2024).
2. **Grid:** 0.25° cells kept if at least 20% of their area is inside the province boundary.
3. **Features at time t (no future information):** season (sin/cos of day of year), cell position, fire history (7/30/90/365-day counts, days since last fire), rainfall (7/30/60/90 days), consecutive dry days (< 1 mm/day), soil wetness of the last *completed* month.
4. **Model:** Random Forest (class-weighted) + Platt calibration.
5. **Evaluation:** walk-forward by year, baselines (persistence, cell climatology, season only), bootstrap over years.
6. **Trend layer:** Mann-Kendall with tie correction, seasonal Mann-Kendall, Sen's slope, robust z-score anomalies.

Scientific rules followed throughout: no data leakage, chronological validation, missing values never silently become zero, native resolution preserved (resampling is not claimed to add resolution), and "no detection" is not "no fire".

## Dashboard

Interactive prototype: https://terrawatch-ai.streamlit.app

Pages: Overview, Risk map, Trend Detective, AI insights, Historical events, Limitations. The map shows **past** weeks from the walk-forward evaluation. A live forecast needs a near-real-time data pipeline (see roadmap).

## Repository layout

```
app.py                      Streamlit entry point
dashboard/                  pages, components, data loaders
src/terrawatch/
  ingestion/                FIRMS, GPM, MERRA-2, Earthdata, peat
  preprocessing/            spatial, gridded, static layers
  features/                 labels, environment features
  evaluation/               walk-forward validation, risk categories, maps
  intelligence/             prediction, explainability (SHAP)
scripts/                    build_dataset, train_model, generate_predictions, ...
tests/                      offline tests
config/region.geojson       South Sumatra boundary
notebooks/                  regional analysis (submission notebook, unchanged)
results/                    metrics, figures, walk-forward predictions
results/figures/            regional-analysis figures
assets/                     logo
```

## Reproduce

Requires NASA Earthdata credentials for gridded downloads (`EARTHDATA_USERNAME`, `EARTHDATA_PASSWORD`) and the FIRMS archive CSV. Never commit credentials.

```bash
git clone https://github.com/HndrxCodes/TerraWatch-AI.git
cd TerraWatch-AI
pip install -r requirements.txt

python scripts/build_dataset.py --firms <firms.csv> --region config/region.geojson \
  --precip <cell_precip_daily.parquet> --sm <cell_sm_monthly.parquet> \
  --out data/features/cell_weekly_final.parquet
python scripts/train_model.py --data data/features/cell_weekly_final.parquet \
  --region config/region.geojson --trees 100
python scripts/generate_predictions.py --firms <firms.csv> --region config/region.geojson \
  --precip <cell_precip_daily.parquet> --sm <cell_sm_monthly.parquet>

pytest tests/
```

The regional analysis is in `notebooks/terrawatch-ai.ipynb` (Kaggle-style input paths). The trained model file is not committed.

## Limitations

- FIRMS shows satellite detections, not every fire and not burned area. Cloud cover and overpass timing matter.
- Correlation and SHAP do not establish causation.
- Soil wetness is MERRA-2 reanalysis at 0.625° x 0.5°; many cells share a source value (nearest cell, no interpolation).
- 13 high-activity episodes in the regional analysis; the largest were flagged late. This is a dry-conditions monitor, not yet a long-lead alarm.
- Onset-week precision is still low, so the output is not ready as an operational alert.
- Platt calibration was fitted across years (including years after the target year), so true forecast calibration may be slightly worse.
- Predictions for dates inside the training period are in-sample and must not be used to claim skill.

## Roadmap

- Public, mobile-friendly web app (Indonesian by default) with plain-language risk explanations.
- Real forecasts: near-real-time inputs (IMERG Early/Late, FIRMS NRT). GEOS-FP only as weather context, never as a training predictor without archived forecasts.
- Per-cell trend maps with false-discovery-rate control, Isolation Forest anomalies, SMAP and MODIS NDVI/EVI, district summaries.
- Action advice per risk level only together with fire-management practitioners (e.g. BPBD, Manggala Agni).

## Data, licenses and credits

- NASA GPM IMERG Final Daily V07 (`GPM_3IMERGDF`), NASA MERRA-2 `M2TMNXLND` V5.12.4, NASA FIRMS MODIS C6.1 (Terra). Please cite the original data providers.
- Non-NASA: geoBoundaries (province boundary), NOAA PSL HadISST Dipole Mode Index (used in an experiment).
- Global Peatland Map 2.0 (Greifswald Mire Centre / UNEP, 2022), CC BY-NC-SA 4.0. Used only in an experiment, not in the final model. Derived peat files carry the same license and the raw raster is not included.
- Map tiles on the dashboard: Carto basemap, subject to the provider's terms.
- Code: GPL-3.0 (see `LICENSE`).

## Author

[@HndrxCodes](https://github.com/HndrxCodes)

  