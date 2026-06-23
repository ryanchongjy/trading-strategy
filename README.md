# ML Trading Strategy: Random Forest Signal Generation (AAPL)

A machine learning-driven trading strategy on Apple Inc. (AAPL) that predicts five-day-ahead price direction using a Random Forest classifier, converts predictions into discrete trade actions, and benchmarks the resulting strategy against buy-and-hold.

## Overview

- **Stock:** AAPL
- **Period:** Feb 2016 to Feb 2026 (daily data)
- **Model:** Random Forest Classifier (1,000 trees)
- **Target:** Binary — is the close 5 trading days ahead higher than today's close?

## Methodology

1. **Feature engineering** — 21 features per day: multi-horizon returns (1/3/5/10/21-day), lagged returns, five moving averages and price-to-MA ratios, three MA crossover ratios, rolling volatility (5/10/21-day), and full MACD (line, signal, histogram).
2. **Train/test split** — chronological 80/20 split (no shuffling, to preserve time ordering and avoid lookahead bias).
3. **Model training** — Random Forest Classifier on standardised features, trained on the training set only.
4. **Signal generation** — predicted probabilities converted to buy/sell signals via asymmetric thresholds (buy ≥ 0.52, sell < 0.46), then converted into realistic trade actions respecting a single-position constraint (only buy when not already holding, only sell when holding).
5. **Backtest and benchmark** — simulated trading on the test set with a $10,000 starting capital, compared against a buy-and-hold benchmark over the same period.

## Files

- `random_forest_trading_strategy.ipynb` — full notebook covering data preparation, feature engineering, model training, signal generation, trading simulation, and benchmark comparison.

## Results

The model achieved 58% test-set accuracy, with feature importance dominated by medium-term moving-average crossover ratios (20/50-day, 50/200-day) and 21-day rolling volatility. Precision was notably higher on UP predictions (0.72) than on DOWN/FLAT predictions (0.46), meaning the model is more reliable when forecasting a rise than a fall.

The resulting strategy was profitable in absolute terms but underperformed a buy-and-hold benchmark over the test period, which featured a sustained, low-volatility rally — a regime where trend-following strategies that sit out of the market between signals typically lag a fully invested benchmark.

## What I'd Improve With More Time

- Test threshold sensitivity with nested cross-validation rather than a single fixed 0.52/0.46 split
- Add position sizing rather than fully binary in/out allocation
- Evaluate across a basket of stocks rather than a single name to assess generalisation
- Compare the Random Forest against LSTM and Multiple Linear Regression baselines

## Setup

```bash
pip install -r requirements.txt
jupyter notebook random_forest_trading_strategy.ipynb
```

## AI Usage Declaration

Claude (Anthropic) was used to suggest feature engineering ideas, ways to improve prediction accuracy, and to help debug code errors.
