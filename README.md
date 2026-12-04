# Evaluating Impacts of Natural Disasters on the U.S. Stock Market

Do hurricanes, tornadoes, wildfires and floods move U.S. sector stocks? We link
disaster records to daily prices for four sector ETFs (Energy XLE, Utilities
XLU, Financials XLF, Industrials XLI) against the S&P 500 (SPY) and test for
abnormal returns with event studies, classification, regression and
association rules.

## Team

- Jack Wilson: jawi2043@colorado.edu
- Chloe Circenis: chci7016@colorado.edu
- Arnav Karnik: arka5317@colorado.edu
- Joe Neglia: jone2220@colorado.edu

## Data

| Dataset | Source | Contents |
|---|---|---|
| `data/disaster_data/worldwide_hurricanes_noaa_*.csv` | NOAA IBTrACS | Global storms since 2000: intensity, duration, basin, landfall |
| `data/disaster_data/us_landfall_hurricanes_hurdat.csv` | NOAA HURDAT2 | 46 U.S. landfalling hurricanes with landfall time and strength |
| `data/disaster_data/emdat_*.csv` | EM-DAT (CRED) | Cyclone deaths and damage. Dropped from modeling because it is recorded after the storm and leaks the outcome |
| `data/disaster_data/major_{tornadoes,wildfires,floods}_2000_2026.csv` | NOAA Storm Events | U.S. events with location, damage, deaths and injuries |
| `data/stock_data/market_raw.csv` | yfinance | Daily OHLCV for SPY, sector ETFs and VIX, 1999 to 2025 |
| `data/sector_datasets/<sector>_noaa_landfall_dataset.csv` | Built from the above | One row per storm: hurricane features, market context, 5-day abnormal return |

Source details are in [documentation/natural_disaster_data_sources.md](documentation/natural_disaster_data_sources.md).

## Repository layout

```
code/
  data_gathering/     download and build disaster and sector datasets
  data_cleaning/      clean NOAA and EM-DAT data, merge with market data
  modeling/
    event_study/      market-model event studies for the top 10 disasters of each type
    classification/   decision tree, random forest and SVM direction classifiers
    regression/       OLS, SUR, lag and MLP regression notebooks
    association_rules/ apriori on hurricane, wildfire, flood and tornado outcomes
  visualization/      shared plot styling and classification figures
reports/              results CSVs and figures from each analysis
documentation/        data source notes
```

## Methods and findings

**Event studies** (`code/modeling/event_study/disaster_event_studies.py`)
- For the 10 strongest hurricanes and 10 most damaging tornadoes, wildfires and floods, we fit a market model (sector return regressed on SPY) on trading days −120 to −21.
- We then measure abnormal returns from day −5 to +10 and t-test the cumulative abnormal return over days 0 to +4.
- Output goes to `reports/event_study_results/`: a CAAR plot and an abnormal-return heatmap for each disaster type.
- Finding: no sector reaction is statistically significant. The largest is Energy +1.8% after hurricanes (p = 0.27), driven mostly by Ian and Helene.

**Classification** (`code/modeling/classification/`)
- Predicts whether each sector's 5-day abnormal return is positive after about 970 global landfalling storms, using a chronological 80/20 split.
- Compares market-only features with market plus hurricane features.
- Finding: balanced accuracy is about 0.47 to 0.61, near chance. Adding hurricane features does not help consistently.

**Regression** (`code/modeling/regression/`)
- OLS, seemingly unrelated regression and lag models of sector returns around U.S. hurricane landfalls and other U.S. disasters, plus an MLP.
- Finding: null results across models.

**Association rules** (`code/modeling/association_rules/`, `code/modeling/event_study/*_apriori.ipynb`)
- Apriori on discretized disaster characteristics and sector outcomes.

## Running

Install the dependencies:

```
pip install pandas numpy scipy scikit-learn statsmodels linearmodels matplotlib mlxtend yfinance torch requests beautifulsoup4
```

Run the scripts from the repository root, for example:

```
python code/modeling/event_study/disaster_event_studies.py
python code/modeling/classification/sector_random_forests.py
python code/visualization/plot_classification_results.py
```

Run the notebooks from their own folder, since they use relative data paths.
