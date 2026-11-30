"""Build a hurricane x sector event-study dataset of cumulative abnormal returns (CAR).

Usage from the repository root:
    python code/data_gathering/build_landfall_car_dataset.py

Inputs: data/disaster_data/us_landfall_hurricanes_hurdat.csv
        (built by code/data_gathering/build_hurdat_us_landfall_dataset.py)
        data/stock_data/market_raw.csv
Outputs: data/regression_datasets/us_landfall_sector_car_dataset.csv  - one row per storm x sector
         data/regression_datasets/us_landfall_sector_daily_ar.csv     - daily abnormal returns, days -10..+9

Event day 0 is the first trading session that closes after the storm's strongest
US landfall (landfall times are UTC; a landfall after the 4pm ET close counts
toward the next session). Abnormal returns use a market model estimated on
sessions -250..-31, so no event-window data enters the expected-return model:
    AR_t = R_sector,t - (alpha + beta * R_SPY,t)
CAR windows: pre-landfall [-5, -1], post-landfall [0, +4] (5 days) and [0, +9] (10 days).

Controls are measured at the close of day -6, before every CAR window starts:
log VIX and SPY's 5-session return ending that day.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from build_sector_hurricane_datasets import SECTORS, _market_closes, _market_features


ROOT = Path(__file__).resolve().parents[2]
HURRICANES_PATH = ROOT / "data" / "disaster_data" / "us_landfall_hurricanes_hurdat.csv"
MARKET_PATH = ROOT / "data" / "stock_data" / "market_raw.csv"
OUTPUT_DIR = ROOT / "data" / "regression_datasets"
CAR_PATH = OUTPUT_DIR / "us_landfall_sector_car_dataset.csv"
DAILY_AR_PATH = OUTPUT_DIR / "us_landfall_sector_daily_ar.csv"

ESTIMATION_WINDOW = (-250, -31)
MIN_ESTIMATION_DAYS = 150
CAR_WINDOWS = {"car_pre": (-5, -1), "car_post5": (0, 4), "car_post10": (0, 9)}
PATH_DAYS = (-10, 9)
CONTROL_DAY = -6
# Storms whose day-0 sessions are this close share overlapping [-5, +9] windows.
OVERLAP_SESSIONS = 15
MARKET_CLOSE_HOUR_ET = 16


def landfall_region(lat, lon):
    """Gulf Coast (TX to the Florida Keys and Gulf side of Florida) or Atlantic Coast."""
    gulf = (lon < -82) | ((lon < -81) & (lat < 29))
    return np.where(gulf, "Gulf", "Atlantic")


def event_positions(landfall_times, trading_dates):
    """Index of the first trading session that closes after each landfall."""
    eastern = pd.to_datetime(landfall_times).dt.tz_localize("UTC").dt.tz_convert("America/New_York")
    session_day = eastern.dt.tz_localize(None).dt.normalize()
    session_day += pd.to_timedelta((eastern.dt.hour >= MARKET_CLOSE_HOUR_ET).astype(int), unit="D")
    return trading_dates.searchsorted(session_day)


def event_clusters(positions):
    """Label storms whose event windows overlap (chained in date order) with a shared id."""
    order = np.argsort(positions)
    labels = np.empty(len(positions), dtype=int)
    cluster, previous = 0, None
    for i in order:
        if previous is not None and positions[i] - previous >= OVERLAP_SESSIONS:
            cluster += 1
        labels[i] = cluster
        previous = positions[i]
    return labels


def market_model_ar(sector_returns, spy_returns, pos):
    """Alpha, beta and the abnormal returns on PATH_DAYS for one storm and sector."""
    est = slice(pos + ESTIMATION_WINDOW[0], pos + ESTIMATION_WINDOW[1] + 1)
    est_data = pd.DataFrame({"s": sector_returns[est], "m": spy_returns[est]}).dropna()
    if len(est_data) < MIN_ESTIMATION_DAYS:
        return np.nan, np.nan, None
    beta, alpha = np.polyfit(est_data["m"], est_data["s"], 1)
    days = np.arange(PATH_DAYS[0], PATH_DAYS[1] + 1)
    ar = sector_returns[pos + days] - (alpha + beta * spy_returns[pos + days])
    return alpha, beta, pd.Series(ar, index=days)


def build_car_dataset():
    hurricanes = pd.read_csv(HURRICANES_PATH)
    market = pd.read_csv(MARKET_PATH, low_memory=False)
    closes = _market_closes(market)
    features, _ = _market_features(market)
    returns = closes.pct_change(fill_method=None)
    trading_dates = closes.index

    storms = hurricanes.copy()
    storms["event_pos"] = event_positions(storms["landfall_time"], trading_dates)
    # Every storm needs a full estimation window and post-event window in the market data.
    in_range = (storms["event_pos"] + ESTIMATION_WINDOW[0] >= 0) & (storms["event_pos"] + PATH_DAYS[1] < len(trading_dates))
    if (~in_range).any():
        print(f"Dropping {(~in_range).sum()} storm(s) without enough market data.")
    storms = storms[in_range].reset_index(drop=True)

    pos = storms["event_pos"].to_numpy()
    storms["event_date"] = trading_dates[pos].strftime("%Y-%m-%d")
    storms["event_cluster"] = event_clusters(pos)
    storms["landfall_category_num"] = storms["landfall_category"].str[-1].astype(int)
    storms["major_hurricane"] = (storms["landfall_category_num"] >= 3).astype(int)
    storms["region"] = landfall_region(storms["landfall_lat"], storms["landfall_lon"])
    storms["gulf"] = (storms["region"] == "Gulf").astype(int)
    storms["vix"] = features["vix"].to_numpy()[pos + CONTROL_DAY]
    storms["log_vix"] = np.log(storms["vix"])
    storms["spy_prev_5d_return"] = features["spy_prev_5d_return"].to_numpy()[pos + CONTROL_DAY]

    storm_columns = [
        "storm_id", "hurricane_name", "season", "landfall_time", "event_date", "event_cluster",
        "landfall_category_num", "major_hurricane", "landfall_wind_kts", "landfall_pressure_mb",
        "landfall_lat", "landfall_lon", "region", "gulf", "vix", "log_vix", "spy_prev_5d_return",
    ]
    spy_returns = returns["SPY"].to_numpy()
    rows, daily = [], []
    for sector, ticker in SECTORS.items():
        sector_returns = returns[ticker].to_numpy()
        for storm, p in zip(storms[storm_columns].to_dict("records"), pos):
            alpha, beta, ar = market_model_ar(sector_returns, spy_returns, p)
            if ar is None:
                continue
            cars = {name: ar.loc[start:end].sum() for name, (start, end) in CAR_WINDOWS.items()}
            rows.append({**storm, "sector": sector, "ticker": ticker,
                         "alpha": alpha, "beta": beta, **cars})
            daily.extend({"storm_id": storm["storm_id"], "hurricane_name": storm["hurricane_name"],
                          "region": storm["region"], "sector": sector, "day": day, "ar": value}
                         for day, value in ar.items())

    car = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    car.to_csv(CAR_PATH, index=False)
    pd.DataFrame(daily).to_csv(DAILY_AR_PATH, index=False)
    print(f"Saved {len(car)} storm x sector rows ({car['storm_id'].nunique()} storms, "
          f"{car['event_cluster'].nunique()} non-overlapping event clusters) to {CAR_PATH}")
    print(f"Saved daily abnormal returns to {DAILY_AR_PATH}")
    return car


if __name__ == "__main__":
    build_car_dataset()
