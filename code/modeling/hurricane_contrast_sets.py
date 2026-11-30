"""Contrast-set mining: hurricane characteristics vs positive/negative sector returns.

Usage from the repository root:
    python code/modeling/hurricane_contrast_sets.py

One row = one hurricane. All output is written to reports/contrast_hurricane_results/.
No extra datasets or ZIP files are required.
"""

from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact

# Repository root (this file lives in code/modeling/).
ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = (
    ROOT
    / "data"
    / "sector_datasets"
    / "conceptual_complete_dataset.csv"
)
OUTPUT = ROOT / "reports" / "contrast_hurricane_results"
SECTORS = ("energy", "utilities", "financials", "industrials")
MIN_GROUP_SUPPORT = 0.10  # pattern occurs in >=10% of at least one group
MIN_PATTERN_COUNT = 8  # at least 8 hurricane records overall
MAX_PATTERN_SIZE = 2  # single characteristics and pairs
MAX_PLOTS = 12


def prepare_features(df):
    """Create Boolean items; missing numeric values do not count as a category."""
    x = pd.DataFrame(index=df.index)
    cat = pd.to_numeric(
        df["severity"].astype(str).str.extract(r"([1-5])", expand=False),
        errors="coerce",
    )
    x["Category_1_2"] = cat.between(1, 2)
    x["Category_3"] = cat.eq(3)
    x["Category_4_5"] = cat.ge(4)

    damage = pd.to_numeric(df["damage_billions"], errors="coerce")
    x["Damage_1B_or_more"] = damage.ge(1)
    x["Damage_5B_or_more"] = damage.ge(5)
    duration = pd.to_numeric(df["duration_days"], errors="coerce")
    x["Duration_10d_or_more"] = duration.ge(10)

    vix = pd.to_numeric(df["vix"], errors="coerce")
    x["VIX_25_or_more"] = vix.ge(25)
    x["VIX_below_15"] = vix.lt(15)
    spy = pd.to_numeric(df["spy_prev_5d_return"], errors="coerce")
    x["SPY_prior_5d_positive"] = spy.gt(0)
    x["SPY_prior_5d_negative"] = spy.lt(0)

    # Pre-event market variables are available for each sector.
    # Dataset's timing conventions should be verified before predictive use.
    for sector in SECTORS:
        vol = pd.to_numeric(df[f"{sector}_20d_volatility"], errors="coerce")
        threshold = vol.quantile(0.75)
        x[f"{sector}_high_volatility"] = vol.ge(threshold) & vol.notna()
        prev = pd.to_numeric(df[f"{sector}_prev_5d_return"], errors="coerce")
        x[f"{sector}_prior_positive"] = prev.gt(0)
        x[f"{sector}_prior_negative"] = prev.lt(0)

    # Geographic location is intentionally omitted: free-text location can
    # contain multiple countries and does not identify US landfall reliably.
    return x.fillna(False).astype(bool)


def candidate_patterns(features):
    """Enumerate frequent single items and nonredundant pairs."""
    names = list(features.columns)
    for size in range(1, MAX_PATTERN_SIZE + 1):
        for items in combinations(names, size):
            # Avoid obvious mutually exclusive or nested conditions.
            if "Category_1_2" in items and (
                "Category_3" in items or "Category_4_5" in items
            ):
                continue
            if "Category_3" in items and "Category_4_5" in items:
                continue
            if "Damage_1B_or_more" in items and "Damage_5B_or_more" in items:
                continue
            if "SPY_prior_5d_positive" in items and "SPY_prior_5d_negative" in items:
                continue
            if "VIX_25_or_more" in items and "VIX_below_15" in items:
                continue
            if any(
                f"{s}_prior_positive" in items and f"{s}_prior_negative" in items
                for s in SECTORS
            ):
                continue
            yield items, features[list(items)].all(axis=1)


def adjust_bh(p_values):
    """Benjamini-Hochberg false-discovery-rate adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    corrected = ranked * len(p) / np.arange(1, len(p) + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    result = np.empty_like(corrected)
    result[order] = np.clip(corrected, 0, 1)
    return result


def analyze_sector(df, features, sector):
    """Compare pattern prevalence between negative and positive return groups."""
    outcome = pd.to_numeric(df[f"{sector}_5d_abnormal_return"], errors="coerce")
    valid = outcome.notna() & outcome.ne(0)
    negative = valid & outcome.lt(0)
    positive = valid & outcome.gt(0)
    n_neg, n_pos = int(negative.sum()), int(positive.sum())
    print(
        f"{sector:12s}: {n_neg} negative, {n_pos} positive, {(~valid).sum()} excluded"
    )
    if min(n_neg, n_pos) < 5:
        return pd.DataFrame()

    rows = []
    for items, present in candidate_patterns(features):
        neg_yes = int((present & negative).sum())
        pos_yes = int((present & positive).sum())
        neg_support = neg_yes / n_neg
        pos_support = pos_yes / n_pos
        if neg_yes + pos_yes < MIN_PATTERN_COUNT:
            continue
        if max(neg_support, pos_support) < MIN_GROUP_SUPPORT:
            continue
        table = [[neg_yes, n_neg - neg_yes], [pos_yes, n_pos - pos_yes]]
        odds_ratio, p_value = fisher_exact(table, alternative="two-sided")
        rows.append(
            {
                "sector": sector,
                "pattern": " + ".join(items),
                "pattern_size": len(items),
                "negative_events": neg_yes,
                "negative_total": n_neg,
                "positive_events": pos_yes,
                "positive_total": n_pos,
                "negative_support": neg_support,
                "positive_support": pos_support,
                "support_difference_pp": (neg_support - pos_support) * 100,
                "odds_ratio": odds_ratio,
                "p_value": p_value,
            }
        )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["adjusted_p_value"] = adjust_bh(result["p_value"].to_numpy())
    return result.sort_values(
        ["adjusted_p_value", "p_value", "pattern"], ignore_index=True
    )


def plot_sector(result, sector):
    """Plot the strongest contrasts with actual group percentages."""
    if result.empty:
        return
    top = result.head(MAX_PLOTS).iloc[::-1]
    y = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(11, max(5, len(top) * 0.48)))
    ax.barh(y - 0.2, top["negative_support"] * 100, height=0.38, label="Negative CAR")
    ax.barh(y + 0.2, top["positive_support"] * 100, height=0.38, label="Positive CAR")
    ax.set_yticks(y, top["pattern"])
    ax.set_xlabel("Within-group support (%)")
    ax.set_title(f"{sector.title()}: strongest contrast sets (exploratory)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{sector}_contrast_sets.png", dpi=180)
    plt.close(fig)


def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Place conceptual_complete_dataset.csv here: {DATA_FILE}"
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # index_col=False is deliberate: preserves columns even if CSV row formatting varies.
    df = pd.read_csv(DATA_FILE, index_col=False)
    print(f"Loaded {len(df)} hurricane records from {DATA_FILE.name}")
    features = prepare_features(df)
    features.to_csv(OUTPUT / "categorical_features.csv", index=False)
    all_results = []
    for sector in SECTORS:
        result = analyze_sector(df, features, sector)
        if result.empty:
            print(f"  No eligible contrast patterns for {sector}")
            continue
        result.to_csv(OUTPUT / f"{sector}_contrast_results.csv", index=False)
        plot_sector(result, sector)
        all_results.append(result)
        print(
            result[["pattern", "support_difference_pp", "p_value", "adjusted_p_value"]]
            .head(5)
            .to_string(index=False)
        )
        print()
    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        # Correct across all sectors and patterns, not only within each sector.
        combined["global_adjusted_p_value"] = adjust_bh(combined["p_value"].to_numpy())
        combined.sort_values("global_adjusted_p_value").to_csv(
            OUTPUT / "all_contrast_results.csv", index=False
        )
        print(
            "Globally FDR-significant patterns (q < 0.05):",
            int((combined["global_adjusted_p_value"] < 0.05).sum()),
        )
    print(f"Results saved in: {OUTPUT}")


if __name__ == "__main__":
    main()
