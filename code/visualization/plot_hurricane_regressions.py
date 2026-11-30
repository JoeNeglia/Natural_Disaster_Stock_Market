"""Plot the US-landfall hurricane event-study regressions.

Usage from the repository root:
    python code/visualization/plot_hurricane_regressions.py

Inputs: data/regression_datasets/us_landfall_sector_{car_dataset,daily_ar}.csv
        reports/hurricane_regressions/{coefficients,event_window_means}.csv
        (built by build_landfall_car_dataset.py and hurricane_sector_regressions.py)
Outputs in reports/figures/:
    hurricane_event_windows.png  mean CAR by sector before and after landfall
    hurricane_car_paths.png      daily cumulative abnormal return, Gulf vs Atlantic landfalls
    hurricane_intensity.png      10-day CAR vs landfall wind, with the regression line
    hurricane_coefficients.png   wind and Gulf coefficients by sector and window
"""

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Shared palette and rcParams with the classification figures.
from plot_classification_results import AXIS, GRID, INK, INK_SECONDARY, MUTED, SURFACE


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "regression_datasets"
RESULTS_DIR = ROOT / "reports" / "hurricane_regressions"
FIGURES_DIR = ROOT / "reports" / "figures"

SECTORS = ["energy", "utilities", "financials", "industrials"]
WINDOWS = {"car_pre": "Pre-landfall [-5, -1]", "car_post5": "Post 5 days [0, +4]",
           "car_post10": "Post 10 days [0, +9]"}
# Categorical slots 1-3 (validated for all-pairs use in light mode), fixed order.
WINDOW_COLORS = {"car_pre": "#2a78d6", "car_post5": "#eb6834", "car_post10": "#1baf7a"}
REGION_COLORS = {"Gulf": "#2a78d6", "Atlantic": "#eb6834"}
PERCENT = matplotlib.ticker.PercentFormatter(1.0, decimals=1)


def style_axis(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)


def finish(fig, title, subtitle, handles, filename, ncol=None):
    # Header offsets are fixed in inches so short and tall figures get the same spacing.
    top = lambda inches: 1 - inches / fig.get_figheight()
    fig.suptitle(title, x=0.01, y=top(0.12), ha="left", va="top", fontsize=13, color=INK)
    fig.text(0.01, top(0.45), subtitle, ha="left", va="top", fontsize=9, color=INK_SECONDARY)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, top(0.68)), ncol=ncol or len(handles),
               frameon=False, fontsize=9, labelcolor=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, top(1.05)), h_pad=2.5, w_pad=3)
    path = FIGURES_DIR / filename
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


def dot_with_ci(ax, x, y, low, high, color):
    ax.plot([low, high], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
    ax.scatter(x, y, s=55, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)


def plot_event_windows(means):
    means = means[means["sample"] == "all"].set_index(["sector", "window"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    offsets = dict(zip(WINDOWS, [-0.22, 0, 0.22]))
    for i, sector in enumerate(SECTORS):
        for window, offset in offsets.items():
            r = means.loc[(sector, window)]
            dot_with_ci(ax, r["mean_car"], i + offset, r["ci_low"], r["ci_high"], WINDOW_COLORS[window])
            if r["p_value"] < 0.05:
                ax.text(r["ci_high"], i + offset, f"  p={r['p_value']:.2f}, q={r['q_value']:.2f}",
                        va="center", fontsize=8, color=INK_SECONDARY)
    ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
    ax.set_yticks(range(len(SECTORS)), [s.capitalize() for s in SECTORS])
    ax.set_ylim(len(SECTORS) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(PERCENT)
    ax.set_xlabel("Mean cumulative abnormal return (95% CI, clustered by overlapping events)")
    style_axis(ax)
    ax.tick_params(axis="y", colors=INK_SECONDARY)
    handles = [Line2D([], [], marker="o", color=c, linewidth=2, markersize=7, label=WINDOWS[w])
               for w, c in WINDOW_COLORS.items()]
    finish(fig, "Sector abnormal returns before and after US hurricane landfall",
           "46 US Category 1+ landfalls, 2002-2024. Only financials over 10 days excludes zero, "
           "and it fails the multiple-testing correction.",
           handles, "hurricane_event_windows.png")


def cumulative_from_landfall(daily):
    """Cumulative AR anchored at 0 on the close before landfall (day -1)."""
    daily = daily.sort_values("day")
    post = daily[daily["day"] >= 0].groupby(["storm_id", "sector"])["ar"].cumsum()
    # Days before landfall: minus the abnormal return still to come before day -1's close.
    pre = daily[daily["day"] < 0].iloc[::-1].groupby(["storm_id", "sector"])["ar"].cumsum()
    pre = -(pre - daily.loc[pre.index, "ar"])
    return daily.assign(car=pd.concat([pre, post]))


def plot_car_paths(daily):
    paths = cumulative_from_landfall(daily)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
    for ax, sector in zip(axes.flat, SECTORS):
        subset = paths[paths["sector"] == sector]
        ax.axvspan(-0.5, 9.5, color="#f0efec", zorder=0)
        ends = {}
        for region, color in REGION_COLORS.items():
            by_day = subset[subset["region"] == region].groupby("day")["car"]
            mean, se = by_day.mean(), by_day.std() / np.sqrt(by_day.count())
            ax.fill_between(mean.index, mean - 1.96 * se, mean + 1.96 * se, color=color, alpha=0.12, linewidth=0)
            ax.plot(mean.index, mean, color=color, linewidth=2)
            ends[region] = mean.iloc[-1]
        # End labels, nudged apart when the two regions finish close together.
        gap = 0.06 * np.diff(ax.get_ylim())[0]
        high, low = sorted(ends, key=ends.get, reverse=True)
        mid = (ends[high] + ends[low]) / 2
        label_y = {high: max(ends[high], mid + gap / 2), low: min(ends[low], mid - gap / 2)}
        for region, value in ends.items():
            ax.text(9.3, label_y[region], f" {value + 0:+.1%}".replace("-0.0%", "+0.0%"),
                    color=INK_SECONDARY, fontsize=8, va="center")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(-0.5, color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)))
        n = subset.drop_duplicates("storm_id")["region"].value_counts()
        ax.set_title(f"{sector.capitalize()}  (Gulf n={n['Gulf']}, Atlantic n={n['Atlantic']})",
                     loc="left", fontsize=11, color=INK)
        ax.yaxis.set_major_formatter(PERCENT)
        ax.set_xlim(-10, 11.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        style_axis(ax, "y")
    for ax in axes[1]:
        ax.set_xlabel("Trading days from landfall session (day 0)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative abnormal return")
    handles = [Line2D([], [], color=c, linewidth=2, label=f"{r} Coast landfall") for r, c in REGION_COLORS.items()]
    handles.append(Patch(color=AXIS, alpha=0.4, label="95% CI across storms"))
    finish(fig, "Average abnormal return path around landfall: Gulf vs. Atlantic Coast",
           "Market-model abnormal returns vs. SPY, set to 0 at the close before landfall. "
           "Shaded area = post-landfall window.",
           handles, "hurricane_car_paths.png")


def plot_intensity(car, coefs):
    window = "car_post10"
    combined = coefs[(coefs["model"] == "combined") & (coefs["window"] == window)].set_index(["sector", "term"])
    storms = car.drop_duplicates("storm_id")
    mean_wind, gulf_share = storms["landfall_wind_kts"].mean(), storms["gulf"].mean()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
    for ax, sector in zip(axes.flat, SECTORS):
        subset = car[car["sector"] == sector]
        for region, color in REGION_COLORS.items():
            pts = subset[subset["region"] == region]
            ax.scatter(pts["landfall_wind_kts"], pts[window], s=34, color=color,
                       edgecolor=SURFACE, linewidth=1.2, zorder=3)
        # Model line: wind effect with Gulf share and controls held at their sample means.
        wind = np.linspace(storms["landfall_wind_kts"].min(), storms["landfall_wind_kts"].max(), 50)
        c = lambda term: combined.loc[(sector, term), "coef"]
        line = c("Intercept") + c("gulf") * gulf_share + c("wind_10kt_c") * (wind - mean_wind) / 10
        ax.plot(wind, line, color=INK, linewidth=1.8, zorder=4)
        slope = combined.loc[(sector, "wind_10kt_c")]
        ax.set_title(f"{sector.capitalize()}   {slope['coef']:+.2%} per 10 kt (p={slope['p_value']:.2f})",
                     loc="left", fontsize=11, color=INK)
        for _, r in subset.loc[subset[window].abs().nlargest(2).index].iterrows():
            ax.annotate(r["hurricane_name"], (r["landfall_wind_kts"], r[window]), xytext=(5, 0),
                        textcoords="offset points", fontsize=7.5, color=INK_SECONDARY, va="center")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.yaxis.set_major_formatter(PERCENT)
        style_axis(ax, "y")
    for ax in axes[1]:
        ax.set_xlabel("Wind speed at strongest US landfall (kt)")
    for ax in axes[:, 0]:
        ax.set_ylabel("10-day CAR [0, +9]")
    handles = [Line2D([], [], marker="o", linestyle="", color=c, markersize=7, label=f"{r} Coast")
               for r, c in REGION_COLORS.items()]
    handles.append(Line2D([], [], color=INK, linewidth=1.8, label="Regression fit (controls at means)"))
    finish(fig, "Does a stronger landfall move sector returns?",
           "10-day abnormal return vs. landfall wind. Slopes from CAR ~ wind + Gulf + log VIX + prior SPY return; "
           "none is significant.",
           handles, "hurricane_intensity.png")


def plot_coefficients(coefs):
    combined = coefs[coefs["model"] == "combined"].set_index(["term", "sector", "window"])
    terms = {"wind_10kt_c": "Landfall wind (per +10 kt)", "gulf": "Gulf Coast vs. Atlantic Coast landfall"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True)
    offsets = dict(zip(WINDOWS, [-0.22, 0, 0.22]))
    for ax, (term, label) in zip(axes, terms.items()):
        for i, sector in enumerate(SECTORS):
            for window, offset in offsets.items():
                r = combined.loc[(term, sector, window)]
                dot_with_ci(ax, r["coef"], i + offset, r["ci_low"], r["ci_high"], WINDOW_COLORS[window])
        ax.axvline(0, color=MUTED, linewidth=1, zorder=1)
        ax.set_title(label, loc="left", fontsize=11, color=INK)
        ax.set_yticks(range(len(SECTORS)), [s.capitalize() for s in SECTORS])
        ax.set_ylim(len(SECTORS) - 0.5, -0.5)
        ax.xaxis.set_major_formatter(PERCENT)
        ax.set_xlabel("Effect on CAR (95% CI)")
        style_axis(ax)
        ax.tick_params(axis="y", colors=INK_SECONDARY)
    handles = [Line2D([], [], marker="o", color=c, linewidth=2, markersize=7, label=WINDOWS[w])
               for w, c in WINDOW_COLORS.items()]
    finish(fig, "Hurricane effects by sector and event window",
           "Coefficients from CAR ~ wind + Gulf + log VIX + prior SPY return, fit per sector; "
           "SEs clustered by overlapping events.",
           handles, "hurricane_coefficients.png")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    car = pd.read_csv(DATA_DIR / "us_landfall_sector_car_dataset.csv")
    daily = pd.read_csv(DATA_DIR / "us_landfall_sector_daily_ar.csv")
    coefs = pd.read_csv(RESULTS_DIR / "coefficients.csv")
    means = pd.read_csv(RESULTS_DIR / "event_window_means.csv")
    plot_event_windows(means)
    plot_car_paths(daily)
    plot_intensity(car, coefs)
    plot_coefficients(coefs)


if __name__ == "__main__":
    main()
