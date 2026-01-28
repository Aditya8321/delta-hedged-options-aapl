# Volatility-Targeted Delta-Hedged Options Strategy (AAPL)

## Overview
This project implements a **delta-hedged options trading strategy** on **AAPL**, designed to isolate and monetize **volatility exposure** while neutralizing directional risk. Since clean historical option-chain data is not freely available, the strategy **reconstructs option prices and Greeks using Black–Scholes**, with a **time-varying implied volatility proxy derived from realized volatility**.

The strategy dynamically sizes positions using **volatility targeting**, applies **systematic delta hedging**, and evaluates performance under realistic trading and financing assumptions.

---

## Key Idea
Rather than predicting price direction, the strategy trades **volatility as a risk factor**. By:
- Holding short-dated ATM options,
- Continuously delta-hedging with the underlying stock, and
- Scaling exposure to a target portfolio volatility,

the strategy aims to produce **market-neutral, volatility-driven returns** with controlled risk.

---

## Data
- **Underlying:** AAPL (daily adjusted close)
- **Period:** 2010–present
- **Source:** Yahoo Finance (underlying prices only)
- **Options:** Reconstructed synthetically using Black–Scholes

---

## Option Reconstruction & Greeks

### Volatility Estimation
- Daily realized volatility estimated from rolling historical returns
- Smoothed using EWMA to reduce noise
- Scaled by an IV multiplier to approximate implied volatility
- Lagged by one day to avoid look-ahead bias

### Option Model
- Black–Scholes pricing for ATM options
- Greeks computed daily:
  - **Delta (Δ)** for hedging
  - **Gamma (Γ)** for convexity exposure
  - **Vega** for volatility sensitivity

---

## Trading Strategy

### Option Position
- Long short-dated **ATM call options**
- Rolled monthly to maintain ~30 days to maturity

### Delta Hedging
- Delta-neutralized using AAPL shares
- Hedge frequency configurable (daily by default)
- Hedge PnL tracked explicitly

### Volatility-Targeted Position Sizing
Instead of a fixed number of contracts, the strategy sizes positions to target a fixed **annualized portfolio volatility**:

- Target annual volatility: **10%**
- Contracts scaled using estimated gamma-driven daily PnL volatility
- Ensures risk scales with equity over time

---

## Backtesting Assumptions
- **Initial Capital:** $100,000
- **Risk-Free Rate:** 3% annual (daily carry applied)
- **Transaction Costs:**
  - Stock trades: 1 bp
  - Option trades: 5 bps
  - Option rolls: additional roll friction
- **Hedging:** Self-financing, cost-aware
- **No look-ahead bias**

---

## Performance Summary

| Metric | Value |
|------|------|
| **CAGR** | **28.3%** |
| **Annualized Volatility** | **22.1%** |
| **Sharpe Ratio** | **1.10** |
| **Max Drawdown** | **−32.0%** |

---

## Interpretation

- The strategy delivers **high risk-adjusted returns** for a market-neutral derivatives strategy.
- Volatility targeting prevents under- or over-deployment of capital, producing realistic return and drawdown profiles.
- Maximum drawdown reflects exposure to **volatility regime shifts**, option roll dynamics, and residual vega risk—consistent with real-world delta-hedged trading.
- Performance is driven by **gamma scalping and volatility exposure**, not market direction.

---

## Outputs
The backtest produces:
- Daily NAV and returns
- Option Greeks (Δ, Γ, Vega) time series
- Hedge positions and trading costs
- Performance summary statistics

All outputs are saved under the `outputs/` directory.

---

## Key Takeaway
This project demonstrates how **Greeks-based risk management and volatility targeting** can be combined to build a realistic, market-neutral options trading strategy. By reconstructing option prices, dynamically hedging delta, and scaling risk appropriately, the strategy highlights how volatility itself can be traded systematically as an asset class.
