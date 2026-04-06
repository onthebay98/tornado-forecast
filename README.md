# Tornado Forecasting & Trading System

> **Note:** This repository contains documentation only. Source code, data, and trading infrastructure have been removed as this system is actively deployed in production. This README serves as a reference for the model architecture, methodology, and performance characteristics.

Probabilistic forecasting of monthly US tornado counts for Kalshi prediction market trading, using a two-track Negative Binomial model with Bayesian rate updating, outbreak mixture distributions, and LLM-powered weather outlook analysis.

## Highlights

- **Negative Binomial GLM** trained on modern-era (2007+) NOAA SPC data with month and ENSO features
- **Two-track mid-month updating**: rate track (Bayesian shrinkage with empirical informativeness weighting) + outbreak track (historical outbreak probability × synoptic pattern conditioning)
- **Dynamic prior strength** — empirically derived from day-informativeness correlations; April day 6 carries almost no signal (r=0.29), day 20 is highly informative (r=0.89)
- **SPC outlook integration** — Day 1-3 categorical risk + Day 4-8 probabilistic outlooks from NWS MapServer API
- **LLM weather analysis** — Claude reads SPC Day 1-3 discussions and WPC extended forecast, returns structured tornado_score and synoptic pattern assessment (SUPPRESSED/NEUTRAL/ACTIVE/OUTBREAK)
- **Walk-forward backtesting** across 12 years (2012-2023) with calibration analysis
- **Full-chain backtest** shows -28% Brier score improvement from prior-only to outbreak-aware model
- **Live monitoring** with intraday SPC polling, tornado watch alerts, and Discord notifications

## The Contract

Kalshi's **KXTORNADO** market offers binary contracts on whether the monthly US preliminary tornado count exceeds thresholds from >25 to >275 (steps of 25). The contract settles on NOAA SPC's **preliminary** (filtered) count at 10:00 AM ET on the first day of the following month. Revisions made after expiration are not accounted for.

## Model Architecture

### Two-Track Forecasting

The system maintains two parallel forecasting tracks that are combined via a mixture distribution:

**Rate Track** — Estimates the baseline daily tornado rate:
1. NegBin GLM provides a prior monthly count (μ) based on calendar month and ENSO
2. Preliminary adjustment scales μ by a month-specific ratio (~1.1x) since the contract settles on preliminary counts, which run ~10% higher than final Storm Data due to duplicate report consolidation
3. Mid-month Bayesian update shrinks toward the observed daily pace, weighted by empirical day-informativeness:
   - Dynamic prior strength = `base_strength / correlation(partial_count, final_count)`
   - April day 6: informativeness r=0.29 → prior_strength=51 (barely trust observed pace)
   - April day 20: informativeness r=0.89 → prior_strength=17 (trust observed pace)
4. SPC outlook multipliers adjust the next 1-8 days based on categorical/probabilistic risk levels

**Outbreak Track** — Estimates the probability and contribution of outbreak events:
1. Historical outbreak frequency by month (April: 78%, May: 89% of years have ≥1 day with 30+ tornadoes)
2. P(outbreak in remaining days) computed from daily base rate × days remaining
3. Synoptic pattern modifier from LLM analysis of WPC extended discussion:
   - SUPPRESSED (ridging): 0.3× outbreak probability
   - NEUTRAL: 0.7×
   - ACTIVE (troughing): 1.3×
   - OUTBREAK: 2.0×
4. Mean outbreak contribution when occurs (~136 tornadoes for April)

**Mixture Distribution:**
```
P(total > threshold) = (1 - p_outbreak) × P_rate(above) + p_outbreak × P_rate+outbreak(above)
```

### NegBin GLM

| Property | Value |
|---|---|
| Family | Negative Binomial (NB2) |
| Formula | `count ~ C(month) + enso_lag1` |
| Training data | 2007-present (modern era only) |
| Parameters | 12 month dummies + ENSO coefficient + dispersion α |
| Dispersion | α = 0.39 (pooled across months) |
| ENSO effect | -0.03 per unit Niño 3.4 (La Niña → more tornadoes) |

Pre-2007 data excluded because the era variable didn't fully absorb variance contamination from detection technology changes (Doppler radar rollout 1990s, dual-pol 2010s). Restricting to modern era improved Brier scores by 14%.

### SPC Outlook Integration

Three data sources combined for near-term meteorological signal:

1. **MapServer API** — Day 1-3 categorical risk levels (MRGL through HIGH) and Day 4-8 probabilistic severe weather contours, queried programmatically from the NWS MapServer REST endpoint
2. **SPC text products** — Day 1-3 convective outlook discussions fetched from NWS forecast product server
3. **WPC Extended Discussion** — Days 3-7+ synoptic pattern outlook for medium-range context
4. **Claude Haiku analysis** — All text products sent to Claude for structured assessment:
   - `tornado_score` (0.0-3.0): severity based on tornado-specific language
   - `pattern_type`: SUPPRESSED / NEUTRAL / ACTIVE / OUTBREAK
   - Scoring consistency verified: 4/4 runs return identical scores for both outbreak and ambiguous test cases

Day 1-3 multipliers are modulated by Claude's tornado_score. Day 4-8 use probabilistic contour levels. Day 9+ reverts to the Bayesian posterior rate.

### Data Sources

| Source | What | Used For |
|---|---|---|
| SPC Rufsum JSON API | Monthly filtered preliminary tornado counts | Contract settlement value, model training |
| SPC daily tornado CSVs | Individual tornado reports | Intraday real-time monitoring |
| SPC MapServer | Categorical + probabilistic outlooks (Day 1-8) | Near-term rate adjustment |
| SPC/WPC text products | Forecast discussions | LLM synoptic pattern analysis |
| NWS Alerts API | Active tornado watches | Real-time outbreak monitoring |
| NOAA PSL | Niño 3.4 SST anomaly index | ENSO feature for GLM |
| SPC WCM bulk CSV | 1950-2024 individual tornado records | Historical daily analysis, outbreak statistics |

### Preliminary vs Final Counts

The contract settles on the **preliminary** (filtered) count, not the final Storm Data. Empirical analysis of 2004-2024 data from the SPC JSON API shows:

- Preliminary counts run ~10% higher than final in the modern era (mean ratio 1.098)
- Effect is month-specific: March 1.17×, July 1.02×, December 1.20×
- Driven by duplicate storm report consolidation during finalization
- The model trains on final data and applies a month-specific multiplicative adjustment

## Model Performance

### Walk-Forward Backtest (2012-2023)

**Prior-only NegBin GLM:**

| Metric | Value |
|---|---|
| Mean Brier Score | 0.075 |
| Worst calibration gap | +8.8% (50-60% bin) |
| ENSO regime: La Niña | 0.068 |
| ENSO regime: Neutral | 0.084 |
| ENSO regime: El Niño | 0.068 |

**Full-chain with Bayesian update + outbreak mixture:**

| Day of Month | Brier Score | vs Prior |
|:---:|---:|---:|
| 0 (prior only) | 0.0850 | baseline |
| 3 | 0.0841 | -1.0% |
| 5 | 0.0785 | -7.6% |
| 10 | 0.0660 | -22.3% |
| 15 | 0.0569 | -33.1% |
| 20 | 0.0390 | -54.2% |
| 25 | 0.0273 | -67.9% |

Day 3 at -1% confirms early April observations are nearly worthless. By day 15, the full chain cuts Brier by a third. By day 25, nearly 70% improvement.

### Calibration

| Predicted Range | Actual Frequency | Gap |
|---|---|---|
| 0-10% | 0.9% | +0.6% |
| 10-20% | 11.2% | +3.3% |
| 30-40% | 24.0% | +11.3% |
| 50-60% | 39.7% | +15.0% |
| 70-80% | 64.5% | +10.4% |
| 90-100% | 97.9% | +0.5% |

The model is well-calibrated at both tails (0-10%, 90-100%) and overconfident in the 40-60% range. The mid-range overconfidence is primarily from the outbreak track's historical base rate without synoptic conditioning — the `--pattern` flag (manual 500mb chart read) or Claude's automatic WPC assessment closes this gap in live trading.

### Hindcast Examples

**April 2020** (0 tornadoes through day 6, finished at 351 preliminary):
- Model median: 185, 90th percentile: 437
- Actual 351 falls between 75th and 90th — a genuine tail event, but assigned meaningful probability

**April 2021** (0 tornadoes through day 6, finished at 73 preliminary):
- Model median: 251 on day 6 (can't distinguish quiet from pre-outbreak)
- By day 20 with 37 observed: median drops to 122, actual 73 falls between 10th (60) and 25th (80)

The model correctly refuses to be confident early in April and progressively tightens as observations accumulate.

## Trading Integration

The system computes independent EV for YES and NO sides of each Kalshi bracket using actual bid/ask prices:

```
EV = P(win) × $1.00 - entry_price - fee
```

Fees use Kalshi's formula: `round_up(mult × contracts × price × (1-price))` with maker mult=1.75%, taker mult=7%.

Position sizing uses quarter-Kelly with a maximum of 2 correlated positions (all same-direction signals are flagged as correlated bets on the same outcome).

Minimum 6¢ EV per contract after fees to signal. The 40-70% model probability range is explicitly flagged as overconfident based on backtest calibration.

## Live Monitoring

The production system runs on a VPS with:
- **Intraday polling** (every 30 min, 11AM-midnight ET): SPC tornado reports via `today_torn.csv`
- **Watch monitoring** (every 15 min): NWS Alerts API for active tornado watches
- **Periodic forecasts** (every 2 hours): full model run with live Kalshi price comparison
- **Discord alerts**: outbreak threshold (≥30/day), new tornado watches, fair value shifts (≥10¢), +EV trade opportunities (deduped)
- **Streamlit dashboard**: real-time display of forecast, Kalshi contracts with EV, historical context, and scrolling monitor log

## Known Limitations

- **Backtest validates the prior only.** The Bayesian update and SPC/Claude adjustment require real-time data that can't be reconstructed historically. The full pipeline is unvalidated end-to-end.
- **SPC risk multipliers are educated guesses** (MRGL=1.5×, MDT=7×, HIGH=12×). Daily outlook archiving is building toward empirical calibration.
- **No NWP ensemble data.** The model doesn't ingest GFS/Euro ensemble output. The SPC Day 1-8 outlook serves as a proxy (SPC meteorologists synthesize NWP into their categorical assessments).
- **Best trading window is days 15-25** — enough observed data for the Bayesian update to carry real signal, with enough remaining days for market uncertainty. Days 1-10 the model is weakest and the market is most informed.

## Tech Stack

Python · statsmodels · scipy · NumPy · pandas · Anthropic Claude API · NOAA SPC API · NWS MapServer · Kalshi API · Streamlit · GitHub Actions · systemd
