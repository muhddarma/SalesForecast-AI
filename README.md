
# SalesForecast-AI

## AI-Powered Retail Sales Forecasting

### A Comparative Investigation of Statistical, Machine Learning and Deep Learning Models for Retail Sales Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Forecasting-orange)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458)
![Statsmodels](https://img.shields.io/badge/Statsmodels-Time%20Series-green)
![Dataset](https://img.shields.io/badge/Dataset-Walmart%20M5-blue)
![Reproducibility](https://img.shields.io/badge/Integrity-SHA256-blue)
![Progress](https://img.shields.io/badge/Progress-2%2F8%20Days-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

SalesForecast-AI is an independent artificial intelligence
research project investigating statistical, machine learning
and deep learning approaches to retail sales forecasting.

The project uses historical Walmart retail sales from the
M5 Forecasting dataset to investigate temporal sales
patterns, forecasting accuracy, model interpretability,
uncertainty estimation and business decision support.

The research emphasizes mathematical understanding,
controlled experimentation, chronological evaluation,
data leakage prevention and reproducible machine learning.

Rather than assuming that more complex artificial
intelligence models necessarily produce better forecasts,
the project will compare multiple forecasting approaches
under consistent experimental conditions.

The final objective is to develop an interactive retail
sales forecasting application supported by verified
experimental evidence.

---

## Table of Contents

- [Research Objectives](#research-objectives)
- [Research Questions](#research-questions)
- [Research Roadmap](#research-roadmap)
- [Dataset](#dataset)
- [Experimental Design](#experimental-design)
- [Day 1 Research](#day-1--research-foundations-and-dataset-acquisition)
- [Day 2 Research](#day-2--exploratory-data-analysis-trend-and-seasonality)
- [Planned Forecasting Models](#planned-forecasting-models)
- [Evaluation Metrics](#evaluation-metrics)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Reusable Source Modules](#reusable-source-modules)
- [Research Visualizations](#research-visualizations)
- [Installation](#installation)
- [Research Reproduction](#research-reproduction)
- [Research Integrity](#research-integrity)
- [Research Limitations](#research-limitations)
- [Planned Application](#planned-application)
- [Research Progress](#research-progress)
- [References](#references)
- [Author](#author)
- [License](#license)

---

## Research Objectives

1. Investigate mathematical foundations of time-series forecasting.
2. Acquire and verify real-world retail sales data.
3. Establish reproducible chronological dataset partitions.
4. Investigate trend, seasonality and sales variability.
5. Examine autocorrelation and stationarity.
6. Investigate selling-price and calendar associations.
7. Characterize demand intermittency.
8. Implement statistical forecasting baselines.
9. Develop feature-engineered machine learning models.
10. Investigate recurrent neural network forecasting.
11. Compare forecasting models under controlled conditions.
12. Prevent temporal information leakage.
13. Investigate forecasting uncertainty.
14. Evaluate model interpretability.
15. Investigate hypothetical inventory decision costs.
16. Develop an interactive forecasting application.
17. Preserve reproducible experimental evidence.

---

## Research Questions

### RQ1 — Statistical Forecasting

How effectively can traditional statistical models
forecast daily retail sales?

### RQ2 — Machine Learning

Can feature-engineered machine learning models
outperform traditional forecasting baselines?

### RQ3 — Deep Learning

Can recurrent neural networks improve retail sales
forecasting under controlled experimental conditions?

### RQ4 — Temporal and Explanatory Variables

How are historical sales, trend, seasonality,
selling prices and calendar events associated
with retail sales?

### RQ5 — Forecast Uncertainty

How reliable are estimated forecasting intervals?

### RQ6 — Business Impact

How can forecasting errors influence hypothetical
inventory management decisions?

### RQ7 — Computational Efficiency

What trade-offs exist between forecasting accuracy,
computational cost and model interpretability?

---

## Research Roadmap

| Day | Research Milestone | Status |
|---:|---|---|
| 1 | Research foundations, dataset acquisition and provenance | Completed |
| 2 | Exploratory data analysis, trend and seasonality | Completed |
| 3 | Statistical forecasting and baseline models | Pending |
| 4 | Feature engineering and machine learning | Pending |
| 5 | LSTM deep learning forecasting | Pending |
| 6 | Hyperparameter tuning and walk-forward validation | Pending |
| 7 | Explainability, uncertainty and business impact | Pending |
| 8 | Final reproducibility audit and forecasting application | Pending |

### Current Progress

**2 of 8 research milestones completed — 25%.**

---

## Dataset

### Walmart M5 Forecasting Dataset

The research uses the Walmart M5 Forecasting dataset,
originally published through the M5 Forecasting competition.

Official dataset:

https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

The dataset contains historical daily retail sales,
product identifiers, calendar information and weekly
selling prices.

### Original Dataset Files

| File | Description |
|---|---|
| sales_train_evaluation.csv | Historical daily product sales |
| calendar.csv | Dates, events and SNAP indicators |
| sell_prices.csv | Historical weekly selling prices |

### Experimental Dataset Configuration

| Property | Value |
|---|---|
| Selected store | CA_1 |
| Selected product category | FOODS |
| Selected product series | 20 |
| Historical days per series | 1,941 |
| Total processed observations | 38,820 |
| Training observations | 37,700 |
| Validation observations | 560 |
| Test observations | 560 |
| Forecast horizon | 28 days |
| Random seed | 42 |
| Target variable | Observed daily unit sales |

### Product Selection

Products are selected using training-period
information exclusively.

Eligible products must contain at least 365
positive-sales observations during training.

Products are ranked according to their mean
daily training sales.

The twenty highest-ranked eligible product
series form the experimental subset.

Ties are resolved using product-store identifiers.

Validation and test sales are not used during
product selection.

### Dataset Provenance

The original dataset files are fingerprinted
using SHA-256.

The project preserves:

- Original file names.
- Dataset source.
- File sizes.
- SHA-256 fingerprints.
- Dataset schema information.
- Selected-series manifests.
- Chronological partition manifests.
- Processed dataset fingerprints.

Locally recorded fingerprints establish file
identity relative to the recorded research
artifacts.

They do not independently authenticate the
original dataset publisher.

### Dataset Licensing

The M5 dataset remains subject to its applicable
competition rules and usage conditions.

The original dataset and restricted derived
records are not automatically covered by this
repository's MIT software license.

Users reproducing the research should obtain
the dataset from its official source.

---

## Experimental Design

### Chronological Dataset Partitioning

Time-series observations are divided chronologically
rather than randomly.

| Partition | Historical Days | Days per Product | Observations |
|---|---|---:|---:|
| Training | 1–1885 | 1,885 | 37,700 |
| Validation | 1886–1913 | 28 | 560 |
| Test | 1914–1941 | 28 | 560 |
| Total | 1–1941 | 1,941 | 38,820 |

### Experimental Structure

    Historical retail sales
             |
             v
    Training partition
    Days 1–1885
             |
             v
    Validation partition
    Days 1886–1913
             |
             v
    Test partition
    Days 1914–1941

### Forecasting Protocol

The principal forecasting protocol uses a
fixed-origin 28-day forecast horizon.

Forecasting models must not access actual
future sales observations when generating
fixed-origin forecasts.

Rolling one-step forecasting experiments,
if conducted, will be documented separately.

### Data Leakage Prevention

The project applies the following principles:

- Training-only product selection.
- Chronological experimental partitions.
- Independent series-day partition membership.
- Training-only exploratory sales analysis.
- Training-fitted preprocessing parameters.
- Historical lag features.
- Shifted rolling-window features.
- Validation-based model selection.
- Test exclusion from hyperparameter tuning.
- Explicit future covariate availability checks.

Future selling prices may only be used when
their availability at the forecast origin
can be justified.

---

## Day 1 — Research Foundations and Dataset Acquisition

### Research Notebook

[Day 1 Notebook](notebooks/01_research_foundations_and_dataset_acquisition.ipynb)

### Research Objective

Establish a reproducible dataset and experimental
framework for subsequent retail sales forecasting
investigations.

### Completed Investigations

- Research question formulation.
- M5 dataset acquisition.
- Dataset provenance recording.
- Original file fingerprinting.
- Dataset schema verification.
- Memory-efficient product selection.
- Training-only product ranking.
- Wide-to-long dataset transformation.
- Calendar feature integration.
- Weekly selling-price integration.
- Chronological dataset partitioning.
- Partition overlap verification.
- Missing-value investigation.
- Zero-sales analysis.
- Descriptive training statistics.
- Data dictionary development.
- Processed dataset restoration.
- Dataset fingerprint rejection testing.
- Reusable source module development.
- Standalone source execution.
- Automated integrity verification.
- Historical archive preservation.

### Dataset Preparation Pipeline

    Original M5 files
           |
           v
    Dataset schema verification
           |
           v
    Training-only product selection
           |
           v
    Wide-to-long transformation
           |
           v
    Calendar integration
           |
           v
    Selling-price integration
           |
           v
    Chronological partitioning
           |
           v
    Dataset quality verification
           |
           v
    Verified processed dataset

### Mathematical Foundations

A time series is represented as:

$$
Y=\{y_1,y_2,\ldots,y_T\}
$$

The forecasting objective is:

$$
\hat{y}_{T+h}
=
f(y_1,y_2,\ldots,y_T,X)
$$

where:

- $T$ is the forecast origin.
- $h$ is the forecast horizon.
- $X$ represents available explanatory variables.
- $\hat{y}_{T+h}$ represents predicted future sales.

### Day 1 Research Inventory

| Component | Count |
|---|---:|
| Original dataset files | 3 |
| Selected product series | 20 |
| Processed observations | 38,820 |
| Training observations | 37,700 |
| Validation observations | 560 |
| Test observations | 560 |
| Research figures | 6 |
| Reusable source modules | 4 |
| Dataset validation tests | 8 |
| Research findings | 10 |
| Research limitations | 12 |
| Forecasting models trained | 0 |

### Day 1 Research Significance

Day 1 establishes the dataset identity,
experimental partitions and reproducibility
infrastructure required for subsequent research.

No forecasting accuracy claim is made.

### Research Evidence

[Day 1 Experimental Artifacts](experiments/research_foundations/)

---

## Day 2 — Exploratory Data Analysis, Trend and Seasonality

### Research Notebook

[Day 2 Notebook](notebooks/02_exploratory_data_analysis_and_seasonality.ipynb)

### Research Objective

Investigate the statistical and temporal
characteristics of historical retail sales
before forecasting model development.

All exploratory sales analysis is restricted
to the original training partition.

### Completed Investigations

- Historical Day 1 archive recovery.
- Historical SHA-256 artifact verification.
- Original processed dataset restoration.
- Historical partition manifest verification.
- Daily sales aggregation.
- Weekly sales aggregation.
- Monthly sales aggregation.
- Yearly sales aggregation.
- Day-of-week sales patterns.
- Month-of-year sales patterns.
- Product-level weekday seasonality.
- Moving averages.
- Rolling standard deviations.
- Rolling feature leakage verification.
- Robust STL decomposition.
- Trend strength estimation.
- Seasonal strength estimation.
- Autocorrelation analysis.
- Partial autocorrelation analysis.
- Augmented Dickey-Fuller testing.
- KPSS stationarity testing.
- First differencing.
- Weekly seasonal differencing.
- Selling-price and sales correlations.
- Weekly price-change investigation.
- Calendar-event associations.
- SNAP sales associations.
- Demand intermittency analysis.
- Product-level correlation analysis.
- Statistical source module development.
- Independent standalone execution.
- Automated integrity verification.

### Day 2 Experimental Configuration

| Property | Configuration |
|---|---|
| Analysis partition | Training only |
| Selected products | 20 |
| Training days | 1,885 |
| Training observations | 37,700 |
| STL seasonal period | 7 days |
| STL robustness | Enabled |
| Rolling windows | 7, 28 and 90 days |
| Maximum ACF lag | 56 |
| Maximum PACF lag | 28 |
| Stationarity significance threshold | 0.05 |
| ADI threshold | 1.32 |
| CV squared threshold | 0.49 |
| Figure resolution | 300 DPI |
| Forecasting models trained | 0 |

### Moving Averages

A trailing moving average is defined as:

$$
MA_t^{(w)}
=
\frac{1}{w}
\sum_{i=0}^{w-1}y_{t-i}
$$

The research investigates three windows:

- 7 days for short-term weekly behaviour.
- 28 days for approximately monthly behaviour.
- 90 days for longer-term behaviour.

Descriptive rolling statistics may include
the current observation.

Predictive rolling features must exclude
the current target observation.

Example:

```python
series.shift(1).rolling(window=7).mean()
```

### Rolling Standard Deviation

Rolling standard deviation measures changing
local variability within a time series.

$$
s_t^{(w)}
=
\sqrt{
\frac{1}{w-1}
\sum_{i=0}^{w-1}
(y_{t-i}-MA_t^{(w)})^2
}
$$

### STL Decomposition

Seasonal-Trend Decomposition using LOESS
separates observed sales into:

$$
y_t=T_t+S_t+R_t
$$

Where:

- $T_t$ represents trend.
- $S_t$ represents seasonality.
- $R_t$ represents residual variation.

The research uses robust STL with a
seven-day seasonal period.

### Seasonal Strength

$$
F_S=
\max
\left(
0,
1-
\frac{\operatorname{Var}(R_t)}
{\operatorname{Var}(S_t+R_t)}
\right)
$$

### Trend Strength

$$
F_T=
\max
\left(
0,
1-
\frac{\operatorname{Var}(R_t)}
{\operatorname{Var}(T_t+R_t)}
\right)
$$

The strength measures describe estimated
components under the selected decomposition.

They do not establish forecasting superiority.

### Autocorrelation

Autocorrelation investigates relationships
between observations separated by time lags.

$$
\rho_k=
\frac{
\sum_{t=k+1}^{T}
(y_t-\bar{y})(y_{t-k}-\bar{y})
}{
\sum_{t=1}^{T}(y_t-\bar{y})^2
}
$$

The research investigates selected lags
including 1, 7, 14, 28 and 56 days.

### Partial Autocorrelation

Partial autocorrelation investigates
relationships between lagged observations
after accounting for intermediate lags.

The research compares autocorrelation
and partial autocorrelation for original
and first-differenced aggregate sales.

### Stationarity Diagnostics

Two complementary statistical tests
are investigated.

| Test | Null Hypothesis |
|---|---|
| Augmented Dickey-Fuller | The series contains a unit root |
| KPSS | The series is level stationary under the constant-only specification |

### Joint Interpretation

| ADF Result | KPSS Result | Interpretation |
|---|---|---|
| Reject | Do not reject | Consistent with stationarity |
| Do not reject | Reject | Consistent with nonstationarity |
| Reject | Reject | Conflicting evidence |
| Do not reject | Do not reject | Inconclusive |

Failure to reject a null hypothesis does
not establish that the hypothesis is true.

### First Differencing

$$
\Delta y_t=y_t-y_{t-1}
$$

### Seasonal Differencing

$$
\Delta_7 y_t=y_t-y_{t-7}
$$

### Selling-Price Analysis

The research investigates Pearson and
Spearman correlations between historical
selling prices and observed sales.

Pearson correlation measures linear
association.

Spearman correlation measures monotonic
association.

Observed price-sales relationships do
not independently establish causation
or price elasticity.

### Calendar and SNAP Analysis

Historical sales are compared across:

- Event and non-event dates.
- Calendar-event categories.
- SNAP-indicated and non-indicated dates.
- Weekday-specific SNAP observations.

These investigations are descriptive.

The research does not estimate causal
policy effects or individual customer behaviour.

### Demand Intermittency

Average Demand Interval is calculated as:

$$
ADI=\frac{T}{N_+}
$$

where $N_+$ represents the number of
positive-sales observations.

The squared coefficient of variation is:

$$
CV^2=
\left(
\frac{\sigma_+}{\mu_+}
\right)^2
$$

### Demand Classification

| Category | ADI | CV Squared |
|---|---|---|
| Smooth | Below 1.32 | Below 0.49 |
| Erratic | Below 1.32 | At least 0.49 |
| Intermittent | At least 1.32 | Below 0.49 |
| Lumpy | At least 1.32 | At least 0.49 |

These thresholds are descriptive heuristics
rather than universal forecasting rules.

### Product Relationships

Pearson and Spearman correlation matrices
are calculated across the twenty selected
product series.

The number of unique product pairs is:

$$
\binom{20}{2}=190
$$

Correlation between product sales does not
independently establish substitution,
complementarity or causal relationships.

### Day 2 Research Inventory

| Component | Count |
|---|---:|
| Training observations | 37,700 |
| Selected products | 20 |
| Historical training days | 1,885 |
| Product-weekday summaries | 140 |
| Product STL decompositions | 20 |
| Aggregate STL decompositions | 1 |
| Product stationarity diagnostics | 60 |
| Aggregate stationarity diagnostics | 3 |
| Product ADF and KPSS tests | 120 |
| Product autocorrelation records | 1,140 |
| Unique product correlation pairs | 190 |
| Research figures | 12 |
| New reusable source modules | 3 |
| Total reusable source modules | 7 |
| Source unit tests | 16 |
| Research findings | 12 |
| Research limitations | 14 |
| Forecasting models trained | 0 |

### Day 2 Research Significance

Day 2 establishes statistical evidence
supporting subsequent forecasting model
development.

The investigations provide information
about temporal patterns, seasonal structure,
historical dependence and demand variability.

The measured findings are preserved in the
original execution-generated research records.

No forecasting model superiority claim
is made during this milestone.

### Research Evidence

[Day 2 Experimental Artifacts](experiments/exploratory_data_analysis/)

---

## Planned Forecasting Models

The subsequent research milestones will
investigate multiple forecasting approaches.

### Statistical Forecasting

| Model | Research Purpose |
|---|---|
| Naive forecasting | Elementary reference baseline |
| Seasonal naive | Weekly seasonal reference |
| Moving average | Historical smoothing baseline |
| Simple exponential smoothing | Level-based forecasting |
| Holt's method | Trend-based forecasting |
| Holt-Winters | Trend and seasonal forecasting |
| SARIMA | Seasonal autoregressive modeling |

### Machine Learning

| Model | Research Purpose |
|---|---|
| Linear regression | Interpretable regression baseline |
| Random Forest | Nonlinear ensemble forecasting |
| XGBoost | Gradient-boosted forecasting |

### Deep Learning

| Model | Research Purpose |
|---|---|
| LSTM | Sequential neural network forecasting |

The final model inventory may be adjusted
according to computational feasibility and
measured experimental behaviour.

No forecasting model has been trained
as of Day 2.

---

## Evaluation Metrics

### Mean Absolute Error

$$
MAE=
\frac{1}{N}
\sum_{t=1}^{N}
|y_t-\hat{y}_t|
$$

### Root Mean Squared Error

$$
RMSE=
\sqrt{
\frac{1}{N}
\sum_{t=1}^{N}
(y_t-\hat{y}_t)^2
}
$$

### Weighted Absolute Percentage Error

$$
WAPE=
\frac{
\sum_t|y_t-\hat{y}_t|
}{
\sum_t|y_t|
}
\times100
$$

WAPE is undefined when the denominator is zero.

### Mean Absolute Scaled Error

For seasonal period $m$:

$$
MASE=
\frac{
\frac{1}{H}
\sum_{h=1}^{H}
|y_{T+h}-\hat{y}_{T+h}|
}{
\frac{1}{T-m}
\sum_{t=m+1}^{T}
|y_t-y_{t-m}|
}
$$

### Root Mean Squared Scaled Error

$$
RMSSE=
\sqrt{
\frac{
\frac{1}{H}
\sum_{h=1}^{H}
(y_{T+h}-\hat{y}_{T+h})^2
}{
\frac{1}{T-1}
\sum_{t=2}^{T}
(y_t-y_{t-1})^2
}
}
$$

The scaling convention, leading-zero
treatment and undefined denominators
will be documented during model evaluation.

### Forecast Bias

$$
Bias=
\frac{1}{N}
\sum_{t=1}^{N}
(\hat{y}_t-y_t)
$$

Under this convention:

- Positive bias indicates overforecasting.
- Negative bias indicates underforecasting.

### Planned Additional Evaluation

- Computational training time.
- Forecast generation latency.
- Prediction interval coverage.
- Prediction interval width.
- Model interpretability.
- Hypothetical inventory costs.

The project does not claim to reproduce
the official hierarchical M5 competition
scoring procedure.

---

## Technology Stack

### Currently Used Technologies

| Technology | Purpose |
|---|---|
| Python | Principal programming language |
| NumPy | Numerical computation |
| Pandas | Dataset processing |
| Matplotlib | Research visualizations |
| SciPy | Statistical analysis |
| Statsmodels | Time-series statistical diagnostics |
| Pillow | Figure verification |
| Google Colab | Research execution |
| Google Drive | Persistent research storage |
| Jupyter Notebook | Research documentation |
| GitHub | Research publication |
| SHA-256 | Artifact fingerprinting |

### Planned Technologies

| Technology | Purpose |
|---|---|
| Scikit-learn | Machine learning |
| XGBoost | Gradient boosting |
| PyTorch | Recurrent neural networks |
| SHAP | Model explainability |
| Streamlit | Interactive forecasting application |

Planned technologies are not presented
as completed implementations.

---

## Repository Structure

    SalesForecast-AI/
    |
    |-- README.md
    |-- LICENSE
    |-- .gitignore
    |
    |-- notebooks/
    |   |-- 01_research_foundations_and_dataset_acquisition.ipynb
    |   `-- 02_exploratory_data_analysis_and_seasonality.ipynb
    |
    |-- data/
    |   `-- manifests/
    |
    |-- experiments/
    |   |-- research_foundations/
    |   `-- exploratory_data_analysis/
    |
    |-- figures/
    |
    `-- src/
        |-- research_utils.py
        |-- data_validation.py
        |-- time_series_split.py
        |-- dataset_loader.py
        |-- time_series_statistics.py
        |-- seasonal_analysis.py
        `-- stationarity.py

Additional directories for trained models,
later experiments, application development
and final research reports will be introduced
during subsequent milestones.

Restricted dataset contents and complete
historical research archives are preserved
privately where required.

---

## Reusable Source Modules

The research currently contains seven
reusable Python source modules.

| Module | Responsibility | Introduced |
|---|---|---|
| research_utils.py | SHA-256 fingerprints and JSON utilities | Day 1 |
| data_validation.py | Dataset structure and target validation | Day 1 |
| time_series_split.py | Chronological dataset partitioning | Day 1 |
| dataset_loader.py | Verified processed dataset restoration | Day 1 |
| time_series_statistics.py | Rolling statistics and demand characteristics | Day 2 |
| seasonal_analysis.py | STL decomposition and autocorrelation | Day 2 |
| stationarity.py | ADF and KPSS diagnostics | Day 2 |

### Source Module Growth

| Research Day | Total Modules |
|---|---:|
| Day 1 | 4 |
| Day 2 | 7 |

The original four Day 1 source modules
are recovered without intentional
modification during Day 2.

### Example — Leakage-Safe Rolling Statistics

```python
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path("src").resolve())
)

from time_series_statistics import (
    trailing_statistics
)

sales = [
    10, 12, 15, 11,
    14, 16, 18, 20
]

statistics = trailing_statistics(
    sales,
    window=3,
    exclude_current=True
)

print(statistics)
```

### Example — Demand Characteristics

```python
from time_series_statistics import (
    demand_characteristics
)

result = demand_characteristics(
    [0, 5, 0, 5, 0, 5]
)

print(result)
```

### Example — Seasonal Decomposition

```python
import numpy as np

from seasonal_analysis import (
    decompose_series
)

t = np.arange(140)

sales = (
    20
    + 0.05 * t
    + 4 * np.sin(
        2 * np.pi * t / 7
    )
)

components = decompose_series(
    sales,
    period=7,
    robust=True
)

print(components.head())
```

The examples use synthetic values rather
than restricted M5 dataset records.

---

## Research Visualizations

The first two research milestones generate
eighteen research figures at 300 DPI.

### Day 1 Figures

| Figure | Research Purpose |
|---|---|
| day01_aggregate_daily_sales.png | Historical aggregate sales |
| day01_selected_product_comparison.png | Product sales comparison |
| day01_zero_sales_distribution.png | Zero-sales frequency |
| day01_missing_price_distribution.png | Missing-price frequency |
| day01_chronological_split.png | Experimental partition structure |
| day01_representative_sales_series.png | Representative product behaviour |

### Day 2 Figures

| Figure | Research Purpose |
|---|---|
| day02_aggregate_moving_averages.png | Historical smoothing |
| day02_monthly_sales_trend.png | Monthly temporal patterns |
| day02_weekday_seasonality.png | Weekly seasonality |
| day02_month_of_year_seasonality.png | Calendar-month patterns |
| day02_rolling_volatility.png | Changing sales variability |
| day02_aggregate_stl_decomposition.png | Trend and seasonal components |
| day02_product_seasonal_strength.png | Product component strengths |
| day02_acf_pacf_comparison.png | Historical dependence |
| day02_stationarity_comparison.png | Statistical diagnostics |
| day02_price_sales_correlations.png | Price-sales associations |
| day02_demand_classification.png | Demand intermittency |
| day02_product_correlation_heatmap.png | Product relationships |

### Chronological Experimental Design

![Chronological Dataset Partition](figures/day01_chronological_split.png)

### Figure Preservation

All research figures are preserved in
the corresponding verified research archives.

Public figure availability depends on
applicable dataset redistribution conditions.

The figure inventory does not imply that
every generated figure is publicly distributed.

---

## Installation

### Step 1 — Obtain the Repository

Clone the repository using its GitHub URL.

```bash
git clone REPOSITORY_URL
cd SalesForecast-AI
```

Replace REPOSITORY_URL with the actual
repository URL.

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3 — Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 4 — Install Research Dependencies

```bash
python -m pip install numpy pandas matplotlib scipy statsmodels pillow tabulate
```

For local notebook execution:

```bash
python -m pip install notebook ipykernel
```

### Step 5 — Launch Jupyter

```bash
python -m notebook
```

The original notebook-specific dependency
records remain authoritative for historical
environment reproduction.

---

## Research Reproduction

### Recommended Environment

The original research workflow uses
Google Colab with CPU execution.

Google Colab:

https://colab.research.google.com/

### Step 1 — Acquire the Dataset

Download the three required M5 files
from the official competition page.

### Step 2 — Prepare Google Drive

The original research storage uses:

    MyDrive/
    `-- SalesForecast-AI/
        |-- datasets/
        |   `-- M5/
        |       |-- sales_train_evaluation.csv
        |       |-- calendar.csv
        |       `-- sell_prices.csv
        |-- Day01/
        `-- Day02/

### Step 3 — Execute Day 1

Open:

    01_research_foundations_and_dataset_acquisition.ipynb

Execute the notebook cells sequentially.

The notebook constructs the processed
dataset and preserves a verified
research archive.

### Step 4 — Preserve Day 1 Artifacts

The original research archive is:

    salesforecast_day01_exports.zip

The notebook additionally preserves:

    experiment_complete.json
    latest_verified_run.json

### Step 5 — Execute Day 2

Open:

    02_exploratory_data_analysis_and_seasonality.ipynb

The notebook recovers the verified
Day 1 archive and original dataset.

No additional dataset download is
required when the historical archive
is available.

### Step 6 — Preserve Day 2 Artifacts

The Day 2 research archive is:

    salesforecast_day02_exports.zip

The complete archive and completion
record are preserved in a versioned
Google Drive research directory.

### Execution Order

| Order | Notebook |
|---:|---|
| 1 | Research foundations and dataset acquisition |
| 2 | Exploratory data analysis and seasonality |

Later research notebooks will build
upon these historical artifacts.

---

## Research Integrity

The project emphasizes transparent
and reproducible experimental evidence.

### Verification Mechanisms

- Dataset schema verification.
- SHA-256 dataset fingerprinting.
- Chronological partition verification.
- Duplicate observation detection.
- Dataset round-trip verification.
- Invalid input testing.
- Fingerprint mismatch rejection.
- Historical source identity verification.
- Rolling feature leakage testing.
- STL reconstruction verification.
- Statistical output accounting.
- Source module syntax verification.
- Source module unit testing.
- Standalone Python execution.
- Figure readability verification.
- Figure resolution verification.
- Artifact manifest generation.
- ZIP archive integrity verification.
- Persistent storage verification.

### Research Verification Inventory

| Component | Day 1 | Day 2 |
|---|---:|---:|
| Designed integrity checks | 35 | 44 |
| Manifest-covered artifacts | 39 | 64 |
| Archive members | 40 | 65 |
| Research figures | 6 | 12 |
| Reusable source modules | 4 | 7 |

These counts describe the notebook
verification and export design.

Actual pass counts and file fingerprints
are recorded in the execution-generated
integrity audits and completion records.

### SHA-256 Verification

```python
import hashlib
from pathlib import Path

def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()
```

A matching SHA-256 fingerprint establishes
file identity relative to the recorded
reference.

It does not independently establish
scientific correctness, dataset authenticity
or forecasting reliability.

### Historical Artifact Preservation

The project uses versioned research runs
to reduce accidental overwriting of
historical experimental evidence.

The original research archives should
be retained when exact historical
reproduction is required.

Failed verification checks should be
investigated rather than bypassed.

---

## Research Limitations

### 1. Restricted Product Subset

The research investigates twenty relatively
active product series.

The subset is not representative of
every Walmart product.

### 2. Single Retail Store

The selected products originate from
store CA_1.

### 3. Single Product Category

Only FOODS products are investigated.

### 4. Product Selection Bias

Training-period activity-based selection
may underrepresent highly intermittent
products.

### 5. Observed Sales Versus Demand

Observed unit sales do not necessarily
represent unconstrained customer demand.

Inventory availability and unobserved
retail conditions may influence sales.

### 6. Missing Selling Prices

Missing prices require careful treatment
during feature engineering.

Future observations must not be used
to fill historical predictive features.

### 7. Future Covariate Availability

Historical selling prices do not establish
that future prices are known when forecasts
are generated.

### 8. Historical Retail Conditions

The M5 dataset represents historical
retail conditions.

The results may not generalize to
current retail markets.

### 9. Weekly Seasonal Decomposition

A seven-day STL period does not capture
every possible seasonal structure.

### 10. Descriptive Decomposition

STL components estimated using the entire
training series are not automatically
leakage-safe historical forecasting features.

### 11. Stationarity Test Assumptions

ADF and KPSS results depend on their
statistical assumptions and configurations.

### 12. Multiple Statistical Comparisons

Product-level stationarity tests are
exploratory and unadjusted for multiple
comparisons.

### 13. Correlation Versus Causation

Price, calendar and product correlations
do not independently establish causal effects.

### 14. Demand Classification Heuristics

ADI and CV squared thresholds are
descriptive classification conventions.

### 15. Geographic Generalization

The selected US retail data do not
establish equivalent forecasting performance
in Nigeria or other markets.

### 16. Dataset Redistribution

Public research artifact availability
depends on applicable dataset terms.

### 17. Current Research Stage

No forecasting model has been trained
or evaluated during Days 1–2.

Forecasting performance claims require
subsequent experimental evidence.

---

## Planned Application

The final research milestone will develop
an interactive retail sales forecasting
application.

### Proposed Application Features

- Product selection.
- Historical sales visualization.
- Forecast horizon selection.
- Statistical model forecasts.
- Machine learning forecasts.
- Deep learning forecasts.
- Forecast model comparison.
- Forecast uncertainty visualization.
- Model interpretability.
- Hypothetical inventory cost analysis.
- Verified model restoration.
- Interactive Streamlit interface.

### Proposed Application Architecture

    User
      |
      v
    Streamlit interface
      |
      v
    Product selection
      |
      v
    Historical sales and available features
      |
      v
    Verified forecasting model
      |
      v
    Future sales predictions
      |
      v
    Forecast uncertainty
      |
      v
    Business decision-support visualization

The application remains a planned
deliverable as of Day 2.

It will be presented as an educational
research demonstration rather than a
production inventory management system.

---

## Research Progress

### Completed Research Inventory

| Component | Current Count |
|---|---:|
| Completed research milestones | 2 |
| Research notebooks | 2 |
| Selected retail product series | 20 |
| Historical observations | 38,820 |
| Training observations | 37,700 |
| Research figures generated | 18 |
| Reusable source modules | 7 |
| Documented daily research findings | 22 |
| Documented daily research limitations | 26 |
| Forecasting models trained | 0 |
| Completed forecasting applications | 0 |

Daily findings and limitations may overlap
across research milestones.

### Progress Summary

    Day 1  [Completed]
    Day 2  [Completed]
    Day 3  [Pending]
    Day 4  [Pending]
    Day 5  [Pending]
    Day 6  [Pending]
    Day 7  [Pending]
    Day 8  [Pending]

**Overall completion: 25%.**

### Next Research Milestone

Day 3 — Statistical Forecasting and
Baseline Models.

The next milestone will introduce
statistical forecasting experiments
using the verified historical dataset
and chronological evaluation protocol.

---

## References

### Forecasting Principles

Hyndman, R. J., and Athanasopoulos, G.

Forecasting: Principles and Practice,
Third Edition.

https://otexts.com/fpp3/

### M5 Forecasting Competition

Makridakis, S., Spiliotis, E.,
and Assimakopoulos, V.

M5 Accuracy Competition:
Results, Findings, and Conclusions.

International Journal of Forecasting.

https://doi.org/10.1016/j.ijforecast.2021.11.013

### Official M5 Dataset

https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

### STL Decomposition

Cleveland, R. B., Cleveland, W. S.,
McRae, J. E., and Terpenning, I. (1990).

STL: A Seasonal-Trend Decomposition
Procedure Based on Loess.

Journal of Official Statistics,
6(1), 3–73.

### Augmented Dickey-Fuller Testing

Dickey, D. A., and Fuller, W. A. (1979).

Distribution of the Estimators for
Autoregressive Time Series With a Unit Root.

Journal of the American Statistical Association.

https://doi.org/10.1080/01621459.1979.10482531

### KPSS Stationarity Testing

Kwiatkowski, D., Phillips, P. C. B.,
Schmidt, P., and Shin, Y. (1992).

Testing the Null Hypothesis of Stationarity
Against the Alternative of a Unit Root.

Journal of Econometrics.

https://doi.org/10.1016/0304-4076(92)90104-Y

### Demand Classification

Syntetos, A. A., Boylan, J. E.,
and Croston, J. D. (2005).

On the Categorization of Demand Patterns.

Journal of the Operational Research Society.

https://doi.org/10.1057/palgrave.jors.2601841

### Software Documentation

- Python: https://docs.python.org/3/
- NumPy: https://numpy.org/doc/
- Pandas: https://pandas.pydata.org/docs/
- SciPy: https://docs.scipy.org/doc/scipy/
- Statsmodels: https://www.statsmodels.org/
- Matplotlib: https://matplotlib.org/stable/
- Jupyter: https://docs.jupyter.org/
- Google Colab: https://colab.research.google.com/

---

## Research Transparency

AI-assisted development, explanation
and debugging are used throughout the
research workflow.

The project emphasizes mathematical
understanding, controlled experimentation
and transparent reporting.

Measured results must originate from
executed research notebooks.

The project does not claim:

- State-of-the-art forecasting performance.
- Universal model superiority.
- Globally optimal hyperparameters.
- Causal price effects.
- Guaranteed business profitability.
- Production-grade forecasting reliability.

The original experimental records
remain authoritative for measured
research findings.

---

## Author

**Darma**

Independent AI learner and aspiring
artificial intelligence researcher.

### Research Interests

- Artificial intelligence.
- Machine learning.
- Deep learning.
- Natural language processing.
- Computer vision.
- Time-series forecasting.
- Predictive analytics.
- Business intelligence.
- Financial risk modeling.
- Explainable artificial intelligence.
- Reproducible machine learning.

### Research Portfolio

| Project | Principal Research Area | Status |
|---|---|---|
| HausaBridge | Low-resource Hausa–English machine translation | Completed |
| NeuralNetwork-FromScratch | Neural network mathematics and implementation | Completed |
| SalesForecast-AI | Time-series forecasting and business intelligence | In progress |
| FinancialRisk-AI | Explainable and cost-sensitive financial risk modeling | Planned |

SalesForecast-AI extends the research
portfolio into time-series analysis,
predictive business intelligence and
applied machine learning.

---

## Acknowledgments

This project acknowledges the researchers
and open-source communities responsible
for the forecasting methods, statistical
techniques, datasets and software libraries
used throughout the research.

Special acknowledgment is given to:

- The M5 Forecasting competition organizers.
- Walmart and the M5 dataset contributors.
- The NumPy development community.
- The Pandas development community.
- The SciPy development community.
- The Statsmodels development community.
- The Matplotlib development community.
- The broader open-source AI research community.

---

## License

The original project source code is
licensed under the MIT License.

See [LICENSE](LICENSE) for details.

Third-party datasets, software libraries
and referenced research materials retain
their respective licensing conditions.

The MIT License does not automatically
grant redistribution rights to the
Walmart M5 dataset.

---

## Project Status

**Research in Progress — Day 2 of 8**

Completed:

- Research foundations.
- Dataset acquisition.
- Dataset provenance.
- Chronological experimental design.
- Exploratory data analysis.
- Moving averages.
- Rolling variability.
- Seasonal decomposition.
- Autocorrelation analysis.
- Stationarity diagnostics.
- Price-sales associations.
- Calendar and SNAP analysis.
- Demand intermittency analysis.
- Product correlation analysis.
- Reusable statistical source modules.
- Research artifact preservation.

Upcoming:

- Statistical forecasting.
- Machine learning forecasting.
- LSTM forecasting.
- Hyperparameter optimization.
- Walk-forward validation.
- Forecast uncertainty.
- Explainable artificial intelligence.
- Business impact analysis.
- Final forecasting application.

---

## Research Statement

SalesForecast-AI investigates the application
of artificial intelligence to retail sales
forecasting through mathematical understanding,
controlled experimentation and reproducible
scientific evaluation.

The first two research milestones establish
the historical dataset, chronological
experimental protocol and statistical
understanding required for subsequent
forecasting investigations.

Future milestones will compare statistical,
machine learning and deep learning models
using documented experimental conditions
and measured forecasting results.

The final objective is a transparent,
reproducible and practically demonstrated
retail sales forecasting research system.

---

**SalesForecast-AI**

*Predictive intelligence. Mathematical understanding.
Scientific experimentation. Reproducible artificial intelligence.*

**Researcher: Darma**
