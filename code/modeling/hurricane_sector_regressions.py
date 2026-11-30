"""OLS regressions of sector cumulative abnormal returns (CAR) on US hurricane landfalls.

Usage from the repository root:
    python code/modeling/hurricane_sector_regressions.py

Input: data/regression_datasets/us_landfall_sector_car_dataset.csv
       (built by code/data_gathering/build_landfall_car_dataset.py)
Outputs in reports/hurricane_regressions/:
    coefficients.csv            every coefficient with clustered SE, p-value, 95% CI, BH q-value
    model_fit.csv               n, clusters, R2 and adjusted R2 for every model
    sector_difference_tests.csv Wald tests that a hurricane effect is equal across sectors
    event_window_means.csv      mean CAR by sector and window (and post - pre), with and without 2008
    model_summaries.txt         statsmodels summaries of the primary models

Questions and models (each fit separately for every sector and CAR window):
    intensity   CAR ~ wind + controls
    geography   CAR ~ gulf + controls
    combined    CAR ~ wind + gulf + controls             (primary model)
    major       CAR ~ major_hurricane + gulf + controls  (category robustness check)
    ex_2008     combined model without the Sept 2008 storms (Gustav, Ike - Lehman collapse)
Controls are log VIX and SPY's prior 5-session return, both measured before the
pre-landfall window. Wind is per 10 kt; wind and controls are centered, so the
intercept is the CAR of an average-strength Atlantic Coast storm in average conditions.

Sector comparison uses a fully interacted model pooling all four sectors
(CAR ~ sector x (wind + gulf + controls)) and Wald tests of equal slopes.

Standard errors are clustered by event cluster: storms whose event windows
overlap share a cluster, and the four sectors of one storm always do. This
handles repeated sector observations per hurricane and overlapping events.
Inference uses t / F distributions with (clusters - 1) degrees of freedom.
"""

from pathlib import Path

import numpy as np
import pandas as pd
# Imported directly: statsmodels.api fails to import with newer scipy versions.
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "regression_datasets" / "us_landfall_sector_car_dataset.csv"
OUTPUT_DIR = ROOT / "reports" / "hurricane_regressions"

SECTORS = ["energy", "utilities", "financials", "industrials"]
WINDOWS = {"car_pre": "Pre [-5,-1]", "car_post5": "Post [0,+4]", "car_post10": "Post [0,+9]"}
CONTROLS = "log_vix_c + spy_prev_5d_return_c"
MODELS = {
    "intensity": f"wind_10kt_c + {CONTROLS}",
    "geography": f"gulf + {CONTROLS}",
    "combined": f"wind_10kt_c + gulf + {CONTROLS}",
    "major": f"major_hurricane + gulf + {CONTROLS}",
}
PRIMARY_MODEL = "combined"
HURRICANE_TERMS = ["wind_10kt_c", "gulf", "major_hurricane"]
# Gustav and Ike (Sept 2008): Ike's event day is the Lehman Brothers bankruptcy.
CRISIS_STORMS = ["Gustav (2008)", "Ike (2008)"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    storms = df.drop_duplicates("storm_id")
    # Center on the storm-level means so every sector shares the same reference storm.
    df["wind_10kt_c"] = (df["landfall_wind_kts"] - storms["landfall_wind_kts"].mean()) / 10
    for col in ["log_vix", "spy_prev_5d_return"]:
        df[f"{col}_c"] = df[col] - storms[col].mean()
    return df


def fit(formula, data):
    """OLS with event-cluster-robust SEs and t inference on (clusters - 1) df."""
    return OLS.from_formula(formula, data).fit(
        cov_type="cluster", cov_kwds={"groups": data["event_cluster"].to_numpy()}, use_t=True)


def tidy(result, **labels):
    ci = result.conf_int()
    return pd.DataFrame({
        **labels,
        "term": result.params.index,
        "coef": result.params.values,
        "std_err": result.bse.values,
        "t": result.tvalues.values,
        "p_value": result.pvalues.values,
        "ci_low": ci[0].values,
        "ci_high": ci[1].values,
    })


def fit_row(result, data, **labels):
    return {**labels, "n": int(result.nobs), "n_clusters": data["event_cluster"].nunique(),
            "r2": result.rsquared, "adj_r2": result.rsquared_adj}


def sector_models(df):
    """Every model x window x sector fit, plus the 2008-excluded robustness fit."""
    coefs, fits, summaries = [], [], []
    ex_2008 = df[~df["hurricane_name"].isin(CRISIS_STORMS)]
    for window, window_label in WINDOWS.items():
        for sector in SECTORS:
            runs = [(name, rhs, df) for name, rhs in MODELS.items()]
            runs.append(("ex_2008", MODELS[PRIMARY_MODEL], ex_2008))
            for name, rhs, data in runs:
                subset = data[data["sector"] == sector]
                result = fit(f"{window} ~ {rhs}", subset)
                labels = {"model": name, "window": window, "sector": sector}
                coefs.append(tidy(result, **labels))
                fits.append(fit_row(result, subset, **labels))
                if name == PRIMARY_MODEL:
                    summaries.append(f"=== {sector} | {window_label} | {name} ===\n"
                                     f"{result.summary()}\n")
    return pd.concat(coefs, ignore_index=True), pd.DataFrame(fits), summaries


def add_q_values(coefs):
    """Benjamini-Hochberg q-values across the primary model's hurricane coefficients."""
    coefs["q_value"] = np.nan
    mask = (coefs["model"] == PRIMARY_MODEL) & coefs["term"].isin(HURRICANE_TERMS)
    coefs.loc[mask, "q_value"] = multipletests(coefs.loc[mask, "p_value"], method="fdr_bh")[1]
    return coefs


def sector_difference_tests(df):
    """Pooled fully interacted model: are hurricane slopes equal across sectors?"""
    rhs = " + ".join(f"C(sector):{term}" for term in MODELS[PRIMARY_MODEL].split(" + "))
    rows, coefs = [], []
    for window in WINDOWS:
        result = fit(f"{window} ~ 0 + C(sector) + {rhs}", df)
        coefs.append(tidy(result, model="pooled_interaction", window=window))
        names = list(result.params.index)
        for term in ["wind_10kt_c", "gulf"]:
            slots = [names.index(f"C(sector)[{s}]:{term}") for s in SECTORS]
            # Equality: each sector's slope minus the first sector's slope is zero.
            equal = np.zeros((len(slots) - 1, len(names)))
            for i, slot in enumerate(slots[1:]):
                equal[i, slots[0]], equal[i, slot] = -1, 1
            joint_zero = np.zeros((len(slots), len(names)))
            for i, slot in enumerate(slots):
                joint_zero[i, slot] = 1
            for hypothesis, matrix in [("equal_across_sectors", equal), ("all_zero", joint_zero)]:
                test = result.wald_test(matrix, use_f=True, scalar=True)
                rows.append({"window": window, "term": term, "hypothesis": hypothesis,
                             "f_stat": test.statistic, "df_num": int(test.df_num),
                             "df_denom": int(test.df_denom), "p_value": float(test.pvalue)})
    return pd.DataFrame(rows), pd.concat(coefs, ignore_index=True)


def event_window_means(df):
    """Mean CAR per sector and window, and the post - pre difference, with clustered CIs.

    Computed on the full sample and again without the Sept 2008 storms.
    """
    df = df.assign(post5_minus_pre=df["car_post5"] - df["car_pre"],
                   post10_minus_pre=df["car_post10"] - df["car_pre"])
    samples = {"all": df, "ex_2008": df[~df["hurricane_name"].isin(CRISIS_STORMS)]}
    rows = []
    for sample, data in samples.items():
        for outcome in [*WINDOWS, "post5_minus_pre", "post10_minus_pre"]:
            for sector in SECTORS:
                subset = data[data["sector"] == sector]
                result = fit(f"{outcome} ~ 1", subset)
                ci = result.conf_int().iloc[0]
                rows.append({"sample": sample, "window": outcome, "sector": sector,
                             "mean_car": result.params.iloc[0], "std_err": result.bse.iloc[0],
                             "p_value": result.pvalues.iloc[0], "ci_low": ci[0], "ci_high": ci[1],
                             "n": int(result.nobs), "share_positive": (subset[outcome] > 0).mean()})
    means = pd.DataFrame(rows)
    means["q_value"] = np.nan
    for sample in samples:
        mask = (means["sample"] == sample) & means["window"].isin(WINDOWS)
        means.loc[mask, "q_value"] = multipletests(means.loc[mask, "p_value"], method="fdr_bh")[1]
    return means


def print_highlights(coefs, tests, means):
    pct = lambda v: f"{v:+.2%}"
    print("\nMean CAR by window (clustered 95% CI)")
    for _, r in means[(means["sample"] == "all") & means["window"].isin(WINDOWS)].iterrows():
        print(f"  {r['sector']:<12}{WINDOWS[r['window']]:<13}{pct(r['mean_car'])}  "
              f"[{pct(r['ci_low'])}, {pct(r['ci_high'])}]  p={r['p_value']:.3f}  q={r['q_value']:.3f}")

    primary = coefs[(coefs["model"] == PRIMARY_MODEL) & coefs["term"].isin(["wind_10kt_c", "gulf"])]
    print("\nCombined model: hurricane terms (wind per 10 kt, Gulf vs Atlantic)")
    for _, r in primary.iterrows():
        flag = " *" if r["p_value"] < 0.05 else ""
        print(f"  {r['sector']:<12}{WINDOWS[r['window']]:<13}{r['term']:<12}{pct(r['coef'])}  "
              f"[{pct(r['ci_low'])}, {pct(r['ci_high'])}]  p={r['p_value']:.3f}  q={r['q_value']:.3f}{flag}")

    print("\nSector difference tests (pooled interaction model)")
    for _, r in tests.iterrows():
        print(f"  {WINDOWS[r['window']]:<13}{r['term']:<12}{r['hypothesis']:<22}"
              f"F({r['df_num']},{r['df_denom']})={r['f_stat']:.2f}  p={r['p_value']:.3f}")


def main():
    df = load_data()
    coefs, fits, summaries = sector_models(df)
    coefs = add_q_values(coefs)
    tests, pooled_coefs = sector_difference_tests(df)
    means = event_window_means(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([coefs, pooled_coefs], ignore_index=True).to_csv(OUTPUT_DIR / "coefficients.csv", index=False)
    fits.to_csv(OUTPUT_DIR / "model_fit.csv", index=False)
    tests.to_csv(OUTPUT_DIR / "sector_difference_tests.csv", index=False)
    means.to_csv(OUTPUT_DIR / "event_window_means.csv", index=False)
    (OUTPUT_DIR / "model_summaries.txt").write_text("\n".join(summaries))

    print_highlights(coefs, tests, means)
    print(f"\nSaved results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
