# How US Hurricane Landfalls Relate to Sector Stock Returns

## Summary

We studied 46 hurricanes that made US landfall at Category 1 or stronger between 2002 and 2024. We found **no statistically defensible relationship** between hurricane characteristics and abnormal returns in the Energy, Utilities, Financials or Industrials sectors.

- **Intensity:** stronger landfalls did not reliably change sector returns.
- **Geography:** Gulf Coast and Atlantic Coast landfalls produced similar returns.
- **Sector comparison:** the four sectors did not respond significantly differently from each other.
- **Timing:** no sector showed an abnormal return before or after landfall that survives a correction for multiple testing.

A few patterns point in the expected economic direction but are not significant: energy gains and utilities losses after landfall, and a larger energy response to major hurricanes. They are worth testing on more data, not reporting as findings.

## Data and method

**Events.** The events come from NOAA's HURDAT2 best-track data (`us_landfall_hurricanes_hurdat.csv`): 46 storms, using each storm's strongest US landfall. 17 of them were major hurricanes (Category 3+). By location, 34 hit the Gulf Coast (Texas through the Florida Keys and Florida's Gulf side) and 12 hit the Atlantic Coast.

**Event day.** Day 0 is the first trading session that closes after landfall. Landfall times are converted from UTC to Eastern time, so a landfall after the 4 pm close counts toward the next session. For example, Ike's Saturday landfall maps to Monday, Sept 15, 2008.

**Abnormal returns.** We used a market model for each sector ETF (XLE, XLU, XLF, XLI) against SPY:

`AR = R_sector − (α + β · R_SPY)`

α and β are estimated over sessions −250 to −31. No data from the event window enters the expected-return model, which avoids leakage.

**Dependent variables.** We measure cumulative abnormal return (CAR) over three windows:
- pre-landfall: days [−5, −1]
- 5 days after landfall: [0, +4]
- 10 days after landfall: [0, +9]

**Controls.** We control for log VIX and SPY's prior 5-session return. Both are measured at day −6, before every window begins.

**Models.** All models are OLS, fit separately for each sector and window. The primary model is:

`CAR ~ wind (per 10 kt) + Gulf + log VIX + prior SPY return`

We also fit intensity-only and geography-only versions, and a version that uses a major-hurricane indicator in place of wind speed.

**Sector comparison.** We fit a pooled model with full sector interactions and used Wald F-tests to check whether the effects of wind and of Gulf landfall are equal across sectors.

**Inference.** Standard errors are clustered by event cluster:
- The four sector observations of the same storm always share a cluster.
- Storms whose event windows overlap (for example Katrina and Rita, or Helene and Milton) also share one.

That gives 33 independent clusters. We use t and F distributions with (clusters − 1) degrees of freedom. Benjamini–Hochberg q-values correct for the number of tests: 24 hurricane coefficients and 12 window means.

**Robustness.** We re-ran the models after removing Gustav and Ike (2008). Ike's event day coincided with the Lehman Brothers bankruptcy.

## Results

### 1. Event timing: mean CAR by window

| Sector | Pre [−5, −1] | Post [0, +4] | Post [0, +9] |
|---|---|---|---|
| Energy | −0.52% (p = 0.32) | +0.64% (p = 0.15) | +0.89% (p = 0.18) |
| Utilities | −0.43% (p = 0.22) | −0.51% (p = 0.21) | −0.97% (p = 0.08) |
| Financials | +0.46% (p = 0.38) | +0.37% (p = 0.44) | **+0.78% (p = 0.04, q = 0.38)** |
| Industrials | −0.20% (p = 0.11) | +0.17% (p = 0.38) | +0.33% (p = 0.29) |

Only financials over 10 days is nominally significant, and it does not survive the FDR correction. With the 2008 storms removed, it falls to +0.51% (p = 0.04). It stays positive but should still be treated as a possible chance result.

The change from before landfall to after is largest for energy: CAR over [0, +9] minus CAR over [−5, −1] is +1.4% (p = 0.07). Without 2008 it is +1.6% (p = 0.04). This is the strongest timing pattern in the data, but it is a single test among many.

![Mean CAR by window](figures/hurricane_event_windows.png)

### 2. Hurricane intensity

Wind speed at landfall has no significant effect in any sector or window. All p-values are above 0.2, and all q-values are above 0.6.

- **Energy:** the largest slope, +0.46% per 10 kt over 10 days (95% CI −0.49% to +1.41%, p = 0.33).
- **Major-hurricane indicator:** produces the same picture. Energy rises 3.0% more over 10 days after a Category 3+ landfall (p = 0.06), which is suggestive but not significant.
- **Without 2008:** the wind slopes barely change.

![CAR vs. landfall wind](figures/hurricane_intensity.png)

### 3. Geography: Gulf vs. Atlantic

No difference between Gulf and Atlantic landfalls is significant (all p ≥ 0.13). The direction is the most interesting part:
- **Utilities:** Gulf landfalls are followed by −1.3% abnormal returns over 10 days, against roughly 0% for Atlantic landfalls. The model estimate is −1.7% (p = 0.13).
- **Energy:** Gulf storms show *smaller* energy gains than Atlantic storms (−1.5% relative, p = 0.18). This is the opposite of the "Gulf refinery disruption raises energy prices" story. Gulf landfalls hit refining and production, which can both raise prices and hurt the companies directly, and these data cannot separate the two effects.

![CAR paths by region](figures/hurricane_car_paths.png)

### 4. Sector comparison

The pooled interaction model finds no significant differences between sectors:
- **Equal wind effects across sectors:** p = 0.71 before landfall, 0.43 over 5 days and 0.18 over 10 days.
- **Equal Gulf effects:** p = 0.10, 0.82 and 0.15.
- **All four sector effects jointly zero:** not rejected for either variable in any window (all p ≥ 0.17).

Energy and utilities do move in opposite directions after landfall, which fits a story where hurricanes raise energy prices while utilities bear repair costs and lost load. However, the confidence intervals overlap too much to call that a difference.

![Coefficients by sector and window](figures/hurricane_coefficients.png)

### Model fit

The models explain little of the variation in returns: R² is 0.02–0.17 and adjusted R² is −0.08 to 0.09. The only coefficients significant at p < 0.05 belong to a control variable: the prior SPY return for energy before landfall and for industrials over 10 days. No hurricane variable is significant.

## Interpretation

As measured here, hurricane landfalls are not a reliable source of abnormal sector returns. That is consistent with:
1. **Anticipation.** Forecasts give markets days of warning, so much of the information may be priced in before day −5.
2. **Diversification.** Sector ETFs are national, and a regional storm is small relative to their total earnings.
3. **Small effects relative to noise.** Storm-to-storm variation in returns is large, often 3–5%, compared with any average effect.

The results are an absence of evidence, not evidence of no effect. With standard errors of about 0.4–1.1 percentage points, the study could only detect effects of roughly 1–3% in a 10-day window. Effects of around 0.5%, which would still be economically meaningful, cannot be ruled out.

## Limitations

- **Small sample.** There are 46 storms in 33 independent clusters, and only 12 Atlantic landfalls. Clustered inference with about 33 clusters is approximate.
- **Confounding events.** Ike coincided with the Lehman collapse, and the 2020 storms happened during COVID-era volatility. Removing 2008 is a check, not a complete fix.
- **Overlapping events.** Clustering handles correlation between overlapping storms, but those storms' effects cannot be separated from each other.
- **Choice of event date.** Day 0 is the strongest US landfall. The first landfall, or the first NHC warning, may be when markets actually react. The pre-landfall window partly captures this.
- **Broad measurements.** Sector ETFs average over many companies' regional exposures, and landfall wind is a weak proxy for economic damage. Better measures would be insured losses, refinery outages, or company-level exposure (for example Gulf Coast insurers or Florida utilities).
- **Many tests.** With 36 primary tests, about two p-values below 0.05 are expected by chance alone. We observed one: the financials 10-day mean.

## Reproducing the results

```bash
python code/data_gathering/build_hurdat_us_landfall_dataset.py   # US landfall hurricanes (HURDAT2)
python code/data_gathering/build_landfall_car_dataset.py         # event-study CAR dataset
python code/modeling/hurricane_sector_regressions.py             # regressions -> reports/hurricane_regressions/
python code/visualization/plot_hurricane_regressions.py          # figures -> reports/figures/hurricane_*.png
```

Full outputs, in `reports/hurricane_regressions/`:
- `coefficients.csv`: every coefficient with its standard error, p-value, 95% confidence interval and q-value
- `model_fit.csv`: sample size, number of clusters, R² and adjusted R² for every model
- `sector_difference_tests.csv`: the cross-sector Wald tests
- `event_window_means.csv`: mean CAR by sector and window
- `model_summaries.txt`: full statsmodels output for the primary models
