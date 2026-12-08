"""
Helper functions for the main notebook (main_notebook.ipynb).

The main notebook reads the saved results in reports/, images/, and app/data/ so a reader can
follow the whole project without downloading the CMS data or retraining the models. The code
that produced these files is in src/ and notebooks/.

AI assistance: parts of this code were drafted with help from Claude (Anthropic).
The team reviewed, tested, and edited all of it.
"""

from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_DIR / "reports"
MODELING_DIR = REPORTS_DIR / "modeling"
IMAGES_DIR = PROJECT_DIR / "images"
APP_DATA_DIR = PROJECT_DIR / "app" / "data"

# Model names used in the saved tables -> names used in the paper
MODEL_LABELS = {
    "Logit (balanced)": "Logistic regression",
    "Random forest": "Random forest",
    "XGBoost": "XGBoost (final model)",
    "MLP": "Neural network (MLP)",
    "Margin ranking": "Margin ranking (baseline)",
}
FACILITY_LABELS = {"STH": "Short-term acute", "CAH": "Critical access"}
LOCATION_LABELS = {"R": "Rural", "U": "Urban"}


def show_figure(path, width=750):
    """Display a saved chart; path is relative to the project folder (e.g. 'images/x.png')."""
    from IPython.display import Image, display

    display(Image(filename=str(PROJECT_DIR / path), width=width))


def data_funnel():
    """Rows kept at each data preparation step (numbers from the pipeline and EDA reports)."""
    by_year = pd.read_csv(REPORTS_DIR / "rows_by_year.csv")
    steps = [
        ("Raw cost reports, 2015-2022", by_year["raw_rows"].sum()),
        ("After removing duplicate reports", by_year["clean_rows"].sum()),
        ("Short-term acute + critical access hospitals", 37_204),
        ("After removing federal hospitals", 36_874),
        ("Hospital-years with a next-year label", 31_933),
    ]
    funnel = pd.DataFrame(steps, columns=["Step", "Hospital-years"])
    funnel["Hospital-years"] = funnel["Hospital-years"].map("{:,}".format)
    return funnel


def data_split():
    """Time-based train, validation, and test split (Table 5.3 in the paper)."""
    return pd.DataFrame(
        {
            "Split": ["Training", "Validation", "Test"],
            "Feature years": ["2015-2019", "2020", "2021"],
            "Outcome years": ["2016-2020", "2021", "2022"],
            "Rows": ["22,897", "4,531", "4,505"],
            "Distress rate": ["31.3%", "26.6%", "42.3%"],
        }
    )


# Settings chosen for each model in notebooks/04_modeling.ipynb (Table 5.4 in the paper)
FINAL_CV_SETTINGS = {
    "Logit (balanced)": "Logit (balanced)",
    "Random forest": "RF leaf=20 max_features=0.3",
    "XGBoost": "XGB depth=3 min_child_weight=10",
    "MLP": "MLP (128, 64) alpha=0.01",
}


def fmt3(value):
    """Round to 3 decimals, rounding halves up (0.6805 -> 0.681) like the paper."""
    return f"{value + 1e-9:.3f}"


def cv_summary():
    """Rolling cross-validation PR-AUC by fold for the final setting of each model."""
    cv = pd.read_csv(MODELING_DIR / "cv_rolling_pr_auc.csv").set_index("model")
    table = cv.loc[list(FINAL_CV_SETTINGS.values())].reset_index()
    table["model"] = list(map(MODEL_LABELS.get, FINAL_CV_SETTINGS))
    table.columns = ["Model", "2017", "2018", "2019", "2020", "Mean", "SD"]
    return table.round(3).sort_values("Mean", ascending=False).reset_index(drop=True)


def test_results():
    """Test-year (2021) results with 95% bootstrap confidence intervals (Table 6.1)."""
    results = pd.read_csv(MODELING_DIR / "test_2021_all.csv")
    ci = pd.read_csv(MODELING_DIR / "test_2021_bootstrap_ci.csv", index_col=0)
    table = pd.DataFrame({"Model": results["model"].map(MODEL_LABELS)})
    table["PR-AUC [95% CI]"] = [
        f"{fmt3(row.pr_auc)} [{fmt3(ci.loc[row.model, 'ci_low'])}, "
        f"{fmt3(ci.loc[row.model, 'ci_high'])}]"
        for row in results.itertuples()
    ]
    table["ROC-AUC"] = results["roc_auc"].map("{:.3f}".format)
    for k in (10, 20, 30):
        table[f"Recall, top {k}%"] = results[f"recall_top{k}"].map("{:.1%}".format)
        table[f"Precision, top {k}%"] = results[f"precision_top{k}"].map("{:.1%}".format)
    random_guess = {"Model": "Random guess (baseline)", "PR-AUC [95% CI]": "0.423"}
    random_guess.update({"ROC-AUC": "0.500"})
    for k in (10, 20, 30):
        random_guess[f"Recall, top {k}%"] = f"{k:.1f}%"
        random_guess[f"Precision, top {k}%"] = "42.3%"
    return pd.concat([table, pd.DataFrame([random_guess])], ignore_index=True)


def pr_auc_by_stage():
    """PR-AUC across training, cross-validation, validation, and test years (Table 6.2)."""
    val = pd.read_csv(MODELING_DIR / "val_2020_cutoffs.csv").set_index("model")
    test = pd.read_csv(MODELING_DIR / "test_2021_all.csv").set_index("model")
    # Training PR-AUC comes from the overfitting check in notebooks/04_modeling.ipynb
    train = {"Logit (balanced)": 0.693, "Random forest": 0.837, "XGBoost": 0.759, "MLP": 0.780}
    full_cv = pd.read_csv(MODELING_DIR / "cv_rolling_pr_auc.csv").set_index("model")
    rows = []
    for model, label in MODEL_LABELS.items():
        row = {"Model": label, "Training": "n/a", "CV mean (SD)": "n/a"}
        if model in FINAL_CV_SETTINGS:
            fold = full_cv.loc[FINAL_CV_SETTINGS[model]]
            row["Training"] = fmt3(train[model])
            row["CV mean (SD)"] = f"{fmt3(fold['mean'])} ({fmt3(fold['std'])})"
        row["Validation 2020"] = fmt3(val.loc[model, "pr_auc"])
        row["Test 2021"] = fmt3(test.loc[model, "pr_auc"])
        rows.append(row)
    return pd.DataFrame(rows)


def shap_top_features(n=10):
    """Top features by mean |SHAP| for XGBoost, with their rank in random forest."""
    rank = pd.read_csv(MODELING_DIR / "shap_rank_xgb_vs_rf.csv", index_col=0)
    top = rank.sort_values("XGB rank").head(n)
    out = pd.DataFrame(
        {
            "Feature": top.index,
            "Mean |SHAP|, XGBoost": top["XGBoost"].round(3).values,
            "XGBoost rank": top["XGB rank"].values,
            "Random forest rank": top["RF rank"].values,
        }
    )
    overlap = (top["RF rank"] <= n).sum()
    return out, overlap


def load_watchlist():
    """2022 risk scores for every scored hospital (output of the final model)."""
    return pd.read_csv(APP_DATA_DIR / "risk_scores_latest.csv", dtype={"provider_ccn": str})


def watchlist_summary(scores, tier=20):
    """Headline numbers for one flag tier (the four numbers at the top of the dashboard)."""
    flagged = scores[scores[f"flag_top{tier}"] == 1]
    return pd.DataFrame(
        {
            "Measure": [
                "Hospitals scored",
                f"Hospitals flagged (top {tier}%)",
                "Median total margin of flagged hospitals",
                "Share of flagged hospitals that are rural",
            ],
            "Value": [
                f"{len(scores):,}",
                f"{len(flagged):,}",
                f"{flagged['total_margin'].median():.1%}",
                f"{(flagged['rural_urban'] == 'R').mean():.0%}",
            ],
        }
    )


def flag_rate_by_group(scores, tier=20):
    """Share of hospitals flagged in each facility type, ownership, and location group."""
    groups = {
        "Facility type": scores["ccn_facility_type"].map(FACILITY_LABELS),
        "Ownership": scores["control_group"],
        "Location": scores["rural_urban"].map(LOCATION_LABELS).fillna("Unknown"),
    }
    rows = []
    for group_name, values in groups.items():
        rates = scores[f"flag_top{tier}"].groupby(values).agg(["mean", "size"])
        for level, rate in rates.iterrows():
            rows.append(
                {
                    "Group": group_name,
                    "Level": level,
                    "Hospitals": f"{int(rate['size']):,}",
                    "Share flagged": f"{rate['mean']:.0%}",
                }
            )
    return pd.DataFrame(rows)


def top_hospitals(scores, n=10):
    """The n riskiest hospitals with their top three risk drivers."""
    top = scores.sort_values("risk_score", ascending=False).head(n)
    return pd.DataFrame(
        {
            "Hospital": top["hospital_name"].str.title().str.replace(r"\s+", " ", regex=True),
            "State": top["state_code"],
            "Type": top["ccn_facility_type"],
            "Risk percentile": (top["risk_percentile"] * 100).round(1),
            "Total margin": top["total_margin"].map("{:.1%}".format),
            "Top risk driver": top["driver_1"].str.replace(r" \(.*\)", "", regex=True),
        }
    ).reset_index(drop=True)
