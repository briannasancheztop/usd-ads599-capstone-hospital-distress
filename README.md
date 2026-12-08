# Predicting Hospital Financial Distress: An Early Warning System

**ADS 599 Capstone Project · M.S. Applied Data Science · University of San Diego**
**Team:** Brianna Sanchez, Kamran Shirazi, Ramon Gonzalez

Hospitals usually show financial warning signs years before they cut services or close, and those signs are already in the cost reports every Medicare hospital files each year. This project uses CMS Hospital Provider Cost Reports (2015–2022) to predict whether a U.S. hospital will be in **financial distress next year**, explains each prediction with SHAP, and shares the results in an interactive dashboard and web app.

**Start here:** [`main_notebook.ipynb`](main_notebook.ipynb) walks through the whole project in a white paper format and runs in seconds without downloading any data.

| Live tool | What it does |
|---|---|
| [Tableau watchlist dashboard](https://public.tableau.com/app/profile/ramon.gonzalez7391/viz/HospitalFinancialDistressRiskDashboard_17961124513190/WatchlistDashboard) | Ranks 4,536 hospitals by 2022 risk, maps flag rates by state, and shows each hospital's top risk drivers |
| [Hospital Deep Dive (Streamlit)](https://usd-ads599-capstone-hospital-distress.streamlit.app/) | Explains one hospital's score, compares it with similar hospitals, and tests how financial changes would affect its risk |

![Watchlist dashboard](images/dashboard_watchlist.png)

## Table of contents
- [Project overview](#project-overview)
- [Key results](#key-results)
- [Repository structure](#repository-structure)
- [How to run the project](#how-to-run-the-project)
- [Data](#data)
- [Methods](#methods)
- [Limitations and next steps](#limitations-and-next-steps)
- [Team](#team)
- [AI disclosure](#ai-disclosure)

## Project overview

**Question:** can one year of a hospital's financial and operating data predict whether it will be in financial distress the next year, and which factors are the biggest warning signs?

**Target:** a hospital-year is labeled distressed if the hospital has a negative total margin the following year or stops filing cost reports (closure, merger, or conversion).

**Users:** state health departments, healthcare lenders and consultants, and hospital leaders who need a short list of hospitals to review first.

## Key results

Test year 2021 (never used for training or tuning):

| Model | PR-AUC [95% CI] | ROC-AUC | Precision, top 20% |
|---|---|---|---|
| Random forest | 0.721 [0.698, 0.741] | 0.782 | 78.5% |
| **XGBoost (final model)** | **0.709 [0.685, 0.731]** | **0.780** | **75.9%** |
| Logistic regression | 0.690 [0.666, 0.713] | 0.764 | 75.0% |
| Neural network (MLP) | 0.685 [0.660, 0.709] | 0.767 | 74.0% |
| Margin ranking (baseline) | 0.657 [0.632, 0.681] | 0.737 | 72.3% |
| Random guess (baseline) | 0.423 | 0.500 | 42.3% |

- About **3 in 4 hospitals in XGBoost's top 20%** were distressed the next year.
- The strongest warning signs were **current total margin, operating margin, and last year's margin**. Year-over-year changes in cash, margin, and current ratio also ranked in the top 10.
- XGBoost was chosen before scoring the test year: it tied random forest in cross-validation, was more consistent across years, overfit less, and gives fast SHAP explanations for the dashboard.

## Repository structure

The layout follows the course's recommended structure: one main notebook, a code library, an image folder, a data folder, and other materials.

```
usd-ads599-capstone-hospital-distress/
├── main_notebook.ipynb          # Main notebook (white paper format) – start here
├── README.md
├── requirements.txt             # Python packages for the full project
│
├── src/                         # Code library
│   ├── pipeline.py              # 1. Download CMS cost reports, remove duplicates, load SQLite
│   ├── features.py              # 2. Build ratios, distress label, lag features, winsorizing
│   ├── model_prep.py            # 3. Time-based split and preprocessing pipeline
│   ├── eda.py                   # EDA charts and summary numbers
│   └── whitepaper.py            # Helper functions used by the main notebook
│
├── notebooks/                   # Working notebooks
│   ├── eda_provider_type.ipynb          # Which facility types to keep
│   ├── eda_missingness.ipynb            # MCAR / MAR / MNAR checks and attrition
│   ├── eda_negative_liabilities.ipynb   # Are negative liabilities errors?
│   └── modeling.ipynb                   # Baselines, models, tuning, test results, SHAP, 2022 scores
│
├── images/                      # Pipeline diagram and dashboard screenshots
├── reports/                     # Saved results tables, text summaries, and charts
│   ├── figures/                 # EDA, precision-recall, and SHAP charts
│   └── modeling/                # Cross-validation, validation, test, bootstrap, and SHAP tables
├── data/                        # Created by src/pipeline.py (too large for GitHub)
│
└── app/                         # Other materials: Hospital Deep Dive Streamlit app
    ├── app.py
    ├── requirements.txt
    └── data/                    # 2022 scores, SHAP values, history, and the trained model
```

## How to run the project

Requires Python 3.9 or later.

```bash
git clone https://github.com/briannasancheztop/usd-ads599-capstone-hospital-distress.git
cd usd-ads599-capstone-hospital-distress
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Just read the results:** open `main_notebook.ipynb`. It only reads files already in the repo.

**Rebuild everything from the raw data** (run from the project folder):

```bash
python src/pipeline.py      # 1. download, clean, and load the CMS data
python src/features.py      # 2. build ratios, the distress label, and lag features
python src/model_prep.py    # 3. split by year, preprocess, and run a quick baseline
python src/eda.py           # 4. EDA charts (reports/figures/) and summary (reports/eda_summary.txt)
```

Then run the notebooks in `notebooks/`. `modeling.ipynb` trains the models, writes the results tables to `reports/modeling/`, and exports the 2022 risk scores used by the dashboard and app.

**Run the app locally:**

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

The optional AI summary needs an OpenAI key in `.streamlit/secrets.toml`. Everything else works without it.

## Data

- **Source:** [CMS Hospital Provider Cost Report](https://data.cms.gov/provider-compliance/cost-report/hospital-provider-cost-report), built from the Healthcare Cost Report Information System (HCRIS).
- **Raw data:** 49,117 reports from 6,594 hospitals, 2015–2022 (118 fields each).
- **Analytic sample:** 36,874 hospital-years from 4,909 short-term acute and critical access hospitals, after removing 764 duplicate reports and 330 federal hospital-years.
- **Labeled sample:** 31,933 hospital-years (2015–2021), 32.2% distressed, including 373 hospitals that stopped filing.

The raw files and database are too large for GitHub. `src/pipeline.py` downloads them into `data/`, creating `data/raw/` (yearly CSVs), `data/hospital_cost_reports.db` (SQLite tables), and `data/quality/` (quality checks).

## Methods

1. **Cleaning:** removed duplicates, kept STH and CAH hospitals, removed federal hospitals, set impossible values to missing, and counted exits as distress.
2. **Features:** profitability, liquidity, leverage, size, occupancy, payer mix, revenue growth, plus the prior-year value and one-year change for key ratios. Ratios capped at the 1st and 99th percentiles of the training years.
3. **Split:** train 2015–2019, validate 2020, test 2021. All preprocessing fit on training years only.
4. **Models:** random guess and margin-ranking baselines, logistic regression, random forest, XGBoost, and an MLP neural network, tuned with rolling time-based cross-validation (2017–2020 folds).
5. **Evaluation:** PR-AUC (main metric), ROC-AUC, and recall and precision at the top 10%, 20%, and 30%, with 1,000-sample bootstrap confidence intervals.
6. **Explainability:** SHAP values for every hospital.
7. **Deployment:** XGBoost retrained on 2015–2021 and used to score the 2022 reports for the dashboard and app.

## Limitations and next steps

- A single negative year is a noisy target. Predicting closures or two years of losses in a row should give a cleaner signal.
- Days cash on hand excludes investments, some facility types appear miscoded, and some exits are mergers rather than closures.
- Scores are rankings, not probabilities. Monotonic constraints and calibration would make them easier to trust.
- We tested on one unusual year (right after pandemic relief ended) and did not measure accuracy by hospital group.

## Team

| Name | Contact |
|---|---|
| Brianna Sanchez | briannasanchez@sandiego.edu |
| Kamran Shirazi | kshirazi@sandiego.edu |
| Ramon Gonzalez | ramongonzalez@sandiego.edu |

All three members worked on every part of the project.

## AI disclosure

We used Claude (Anthropic) to help locate and verify sources, guide early drafts, and develop the Python code for the data pipeline, EDA, feature engineering, modeling notebook, and Streamlit app. We reviewed the sources and code, tested and edited everything, and take full responsibility for the content. The Hospital Deep Dive app uses OpenAI's GPT-4o-mini to write optional plain-language summaries from the numbers shown on each hospital's page.
