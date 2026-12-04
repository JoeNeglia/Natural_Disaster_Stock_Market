"""Top-10 event studies of sector ETF reactions to hurricanes, tornadoes, wildfires and floods.

Usage from the repository root:
    python code/modeling/event_study/disaster_event_studies.py

Inputs: data/disaster_data/{us_landfall_hurricanes_hurdat, major_tornadoes_2000_2026,
        major_wildfires_2000_2026, major_floods_2000_2026}.csv and data/stock_data/market_raw.csv
Outputs in reports/event_study_results/, for each disaster:
    <disaster>_CAAR.png                                   market-model event study:
                                                          average abnormal returns, days -5..+10
    top_10_<disaster>_5_trading_day_abnormal_returns.png  5-day abnormal return, CAR(0,+4),
                                                          per event and sector
    <disaster>_top10_events.csv, <disaster>_daily_abnormal_returns.csv,
    <disaster>_event_CAR.csv, <disaster>_CAR_summary.csv

Event selection: the 10 strongest hurricanes by US landfall category then wind
speed, and the 10 most damaging tornadoes, wildfires and floods. Records within
5 trading days of a stronger selected one (several tornadoes in one outbreak,
or one storm's flood logged twice) count once, keeping the strongest, and
events without full market data are skipped.
Day 0 is the first trading session on or after the event date.

Event study (the CAAR figure): for each event and sector a market model
    sector return = alpha + beta * SPY return
is fit on trading days -120..-21. Abnormal return = actual - predicted, over
days -5..+10. CAAR is the cross-event average, cumulated from day -5. Each
sector's CAR(0,+4) is tested against zero with a t-test across the 10 events.

The heatmap shows the same abnormal returns per event: each sector's CAR(0,+4),
with the cross-event average (the CAAR figure's legend value) in the last row.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "visualization"))
# Shared palette and rcParams with the classification figures.
from plot_classification_results import (  # noqa: E402
    AXIS, DIVERGING, GRID, INK, INK_SECONDARY, MUTED, SURFACE,
)


DATA_DIR = ROOT / "data" / "disaster_data"
MARKET_CSV = ROOT / "data" / "stock_data" / "market_raw.csv"
OUTPUT = ROOT / "reports" / "event_study_results"

N_EVENTS = 10
SECTOR_ETFS = {"Energy": "XLE", "Utilities": "XLU", "Financials": "XLF", "Industrials": "XLI"}
SECTOR_COLORS = {"Energy": "#eb6834", "Utilities": "#1f9e74", "Financials": "#2a78d6", "Industrials": "#8b5cf6"}
ESTIMATION = (-120, -21)
WINDOW = (-5, 10)
CAR_DAYS = (0, 4)
DEDUPE_DAYS = 5     # records closer than this many sessions are one event
MIN_ESTIMATION_DAYS = 80


def billions(x):
    return f"${x / 1e9:.2f}B"


def load_hurricanes():
    df = pd.read_csv(DATA_DIR / "us_landfall_hurricanes_hurdat.csv")
    # The strongest US landfall: the one whose category and wind rank the storm.
    df["event_date"] = pd.to_datetime(df["landfall_time"])
    df["category"] = df["landfall_category"].str.extract(r"(\d)").astype(int)
    df = df.sort_values(["category", "landfall_wind_mph", "event_date"], ascending=[False, False, True])
    df["label"] = df["hurricane_name"] + " · Cat " + df["category"].astype(str) + ", " \
        + df["landfall_wind_mph"].round().astype(int).astype(str) + " mph"
    return df


def load_damage_ranked(filename, date_format, state_col, extra=None):
    df = pd.read_csv(DATA_DIR / filename)
    df["event_date"] = pd.to_datetime(df["start_date"], format=date_format)
    df = df.dropna(subset=["event_date", "total_damage_usd"])
    df = df.sort_values("total_damage_usd", ascending=False)
    detail = df["event_date"].dt.strftime("%b %Y")
    if extra:
        detail += ", " + df[extra].astype(str)
    df["label"] = (df[state_col].str.split(",").str[0].str.strip().str.title()
                   + " (" + detail + ") | " + df["total_damage_usd"].map(billions))
    return df


DISASTERS = {
    "hurricane": {
        "load": load_hurricanes,
        "title": "Top 10 Strongest US Hurricane Landfalls",
        "day0": "landfall",
    },
    "tornado": {
        "load": lambda: load_damage_ranked("major_tornadoes_2000_2026.csv", "%d-%b-%y %H:%M:%S",
                                           "state", "tornado_magnitude"),
        "title": "Top 10 Most Damaging Tornadoes",
        "day0": "tornado",
    },
    "wildfire": {
        "load": lambda: load_damage_ranked("major_wildfires_2000_2026.csv", "%Y-%m-%d %H:%M:%S", "state"),
        "title": "Top 10 Most Damaging Wildfires",
        "day0": "fire start",
    },
    "flood": {
        "load": lambda: load_damage_ranked("major_floods_2000_2026.csv", "%Y-%m-%d %H:%M:%S", "states"),
        "title": "Top 10 Most Damaging Floods",
        "day0": "flood start",
    },
}


def load_market():
    market = pd.read_csv(MARKET_CSV, low_memory=False)
    market["Date"] = pd.to_datetime(market["Date"], errors="coerce")
    market = market.dropna(subset=["Date"]).sort_values("Date").drop_duplicates("Date").set_index("Date")
    closes = pd.DataFrame({t: pd.to_numeric(market[f"{t}_Close"], errors="coerce")
                           for t in ["SPY", *SECTOR_ETFS.values()]})
    return closes.pct_change(fill_method=None)


def select_events(ranked, trading_dates):
    """Top events by rank with full market data, none within DEDUPE_DAYS sessions of another."""
    positions = trading_dates.searchsorted(ranked["event_date"].dt.normalize())
    ranked = ranked.assign(t0=positions)
    usable = (ranked["t0"] + ESTIMATION[0] >= 0) & (ranked["t0"] + WINDOW[1] < len(trading_dates))
    ranked = ranked[usable].copy()
    ranked["event_trading_date"] = trading_dates[ranked["t0"]]
    # Ranked best-first, so a record close to an already-chosen one (same outbreak
    # or storm, e.g. Harvey's two flood records) is the weaker duplicate: skip it.
    chosen = []
    for idx, t0 in ranked["t0"].items():
        if all(abs(t0 - ranked.at[c, "t0"]) > DEDUPE_DAYS for c in chosen):
            chosen.append(idx)
        if len(chosen) == N_EVENTS:
            break
    events = ranked.loc[chosen].sort_values("event_date").reset_index(drop=True)
    # Labels identify events in every table, so they must be unique.
    repeats = events.groupby("label").cumcount()
    events["label"] = events["label"].where(repeats == 0, events["label"] + " #" + (repeats + 1).astype(str))
    return events


def abnormal_returns(events, returns):
    """Market-model abnormal returns for every event, sector and day in WINDOW."""
    rows = []
    for event in events.itertuples():
        for sector, ticker in SECTOR_ETFS.items():
            est = returns.iloc[event.t0 + ESTIMATION[0]: event.t0 + ESTIMATION[1] + 1][["SPY", ticker]].dropna()
            if len(est) < MIN_ESTIMATION_DAYS:
                continue
            beta = np.cov(est["SPY"], est[ticker], ddof=1)[0, 1] / est["SPY"].var()
            alpha = est[ticker].mean() - beta * est["SPY"].mean()
            win = returns.iloc[event.t0 + WINDOW[0]: event.t0 + WINDOW[1] + 1]
            abnormal = win[ticker] - (alpha + beta * win["SPY"])
            for day, (date, ar) in zip(range(WINDOW[0], WINDOW[1] + 1), abnormal.items()):
                rows.append({"event": event.label, "sector": sector, "relative_day": day,
                             "date": date.date(), "abnormal_return": ar, "alpha": alpha, "beta": beta})
    return pd.DataFrame(rows)


def event_cars(daily):
    """CAR(0,+4) for every event and sector, as a decimal."""
    post = daily[daily["relative_day"].between(*CAR_DAYS)]
    return post.groupby(["sector", "event"])["abnormal_return"].sum()


def car_summary(cars):
    rows = []
    for sector in SECTOR_ETFS:
        values = cars[sector].to_numpy()
        n = len(values)
        t_stat, p = stats.ttest_1samp(values, 0)
        margin = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
        rows.append({"sector": sector, "n_events": n, "mean_CAR_pct": 100 * values.mean(),
                     "CI_low_pct": 100 * (values.mean() - margin), "CI_high_pct": 100 * (values.mean() + margin),
                     "t_stat": t_stat, "p_value": p, "share_positive_pct": 100 * (values > 0).mean()})
    return pd.DataFrame(rows)


def plot_caar(daily, summary, name, config):
    aar = daily.groupby(["sector", "relative_day"])["abnormal_return"].mean().unstack(0)
    caar = aar.cumsum() * 100
    stats_by_sector = summary.set_index("sector")

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.axvline(0, color=MUTED, linestyle=(0, (3, 3)), linewidth=1)
    ax.axvspan(CAR_DAYS[0], CAR_DAYS[1], color=GRID, alpha=0.45, linewidth=0)
    for sector in SECTOR_ETFS:
        s = stats_by_sector.loc[sector]
        label = f"{sector}  CAR(0,+4) = {s['mean_CAR_pct']:+.2f}%  (p = {s['p_value']:.2f})"
        ax.plot(caar.index, caar[sector], marker="o", markersize=4, linewidth=2,
                color=SECTOR_COLORS[sector], label=label)

    ax.text(0.1, 1.0, f"day 0 = {config['day0']}", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=8, color=MUTED)
    ax.text((CAR_DAYS[0] + CAR_DAYS[1]) / 2, 0.01, "CAR(0,+4) window", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xlim(WINDOW[0] - 0.5, WINDOW[1] + 0.5)
    ax.set_xticks(range(WINDOW[0], WINDOW[1] + 1))
    ax.set_xlabel("Trading days relative to event")
    ax.set_ylabel("Cumulative average abnormal return (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2, frameon=False, fontsize=9,
              labelcolor=INK_SECONDARY)

    fig.suptitle(f"{config['title']}: Cumulative Average Abnormal Returns", x=0.01, ha="left",
                 fontsize=13, color=INK)
    fig.text(0.01, 0.925, "Market-model event study (alpha, beta vs. SPY fit on days -120 to -21); "
             f"average of {daily['event'].nunique()} events. p-values: t-test of CAR(0,+4) against zero.",
             ha="left", fontsize=9, color=INK_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    path = OUTPUT / f"{name}_CAAR.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")


def plot_event_cars(cars, summary, events, name, config):
    sectors = list(SECTOR_ETFS)
    grid = (cars.unstack("sector") * 100).reindex(index=events["label"], columns=sectors)
    stats_by_sector = summary.set_index("sector")
    average = stats_by_sector.loc[sectors, "mean_CAR_pct"].to_numpy()
    values = np.vstack([grid.to_numpy(), average])
    row_labels = list(grid.index) + ["Average (CAAR)"]
    # Cap the color scale so one extreme event doesn't wash out every other
    # cell; values past the cap show at full color.
    limit = max(np.nanpercentile(np.abs(grid.to_numpy()), 90), 1)

    fig, ax = plt.subplots(figsize=(9.5, 1.6 + 0.5 * len(row_labels)))
    image = ax.imshow(values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for i in range(values.shape[0]):
        for j, sector in enumerate(sectors):
            value = values[i, j]
            text = f"{value:+.2f}%"
            if i == len(grid):
                text += f"\np = {stats_by_sector.loc[sector, 'p_value']:.2f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9 if i < len(grid) else 8.5,
                    fontweight="bold" if i == len(grid) else "normal",
                    color=SURFACE if abs(value) > 0.6 * limit else INK)

    ax.set_xticks(range(len(sectors)), [f"{s} ({SECTOR_ETFS[s]})" for s in sectors])
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.xaxis.tick_top()
    ax.tick_params(colors=INK_SECONDARY, length=0)
    ax.set_xticks(np.arange(-0.5, len(sectors)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.axhline(len(grid) - 0.5, color=SURFACE, linewidth=6)
    for spine in ax.spines.values():
        spine.set_visible(False)

    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02, extend="both")
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=MUTED, length=0, labelsize=8)
    colorbar.set_label("CAR(0,+4) (%)", color=INK_SECONDARY, fontsize=9)

    fig.suptitle(f"{config['title']}: 5-Trading-Day Abnormal Returns", x=0.01, ha="left",
                 fontsize=13, color=INK)
    fig.text(0.01, 0.01, "CAR(0,+4): sum of daily abnormal returns (actual minus market-model prediction) "
             "over days 0 to +4.\nRed = sector underperformed what the market predicted, blue = outperformed. "
             "p-values: t-test of the average against zero.",
             ha="left", va="bottom", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path = OUTPUT / f"top_10_{name}_5_trading_day_abnormal_returns.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.relative_to(ROOT)}")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    returns = load_market()
    for name, config in DISASTERS.items():
        print(f"\n{name}")
        events = select_events(config["load"](), returns.index)
        events.drop(columns="t0").to_csv(OUTPUT / f"{name}_top10_events.csv", index=False)

        daily = abnormal_returns(events, returns)
        cars = event_cars(daily)
        summary = car_summary(cars)
        daily.to_csv(OUTPUT / f"{name}_daily_abnormal_returns.csv", index=False)
        (cars * 100).rename("CAR_0_4_pct").reset_index().to_csv(OUTPUT / f"{name}_event_CAR.csv", index=False)
        summary.to_csv(OUTPUT / f"{name}_CAR_summary.csv", index=False)

        plot_caar(daily, summary, name, config)
        plot_event_cars(cars, summary, events, name, config)
        print(summary[["sector", "n_events", "mean_CAR_pct", "p_value"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
