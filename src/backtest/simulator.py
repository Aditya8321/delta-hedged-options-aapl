# src/backtest/simulator.py
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.black_scholes import bs_price, bs_delta, bs_gamma, bs_vega


def _to_years(days: float) -> float:
    return float(days) / 365.0


def _resample_index(idx: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """
    freq examples: "D", "W-FRI", "ME"
    """
    return pd.DatetimeIndex(pd.Series(index=idx, data=1).resample(freq).last().index)


def run_delta_hedged_option_strategy(
    price: pd.Series,
    iv_annual: pd.Series,
    rf_annual: float,
    kind: str,
    maturity_days: int,
    contract_multiplier: int,
    position_contracts: int,
    hedge_frequency: str,
    delta_lag_days: int,  # kept for config compatibility (v1 unused)
    stock_cost_bps: float,
    option_cost_bps: float,
    option_roll_cost_bps: float,
    initial_capital: float,
    target_ann_vol: float,
) -> dict:
    """
    Long 1 option (ATM each roll), delta-hedge using underlying.
    Option prices/Greeks computed from Black–Scholes using reconstructed IV proxy.

    FIXED ACCOUNTING:
      - Track equity in dollars (initial_capital)
      - Compute daily return as PnL / previous equity
      - NAV is equity normalized by initial_capital

    PnL components each day (t -> t+1):
      - Option PnL: (C_{t+1} - C_t) * contracts * multiplier
      - Hedge PnL:  shares_t * (S_{t+1} - S_t)
      - Trading costs:
          * Stock cost on share turnover
          * Option cost on roll
          * Extra roll friction (optional)
    """
    price = price.dropna().sort_index()
    rets = price.pct_change().dropna()

    # Align IV to price dates; shift by 1 day to avoid lookahead in pricing
    iv = iv_annual.reindex(price.index).ffill().dropna()
    iv = iv.shift(1).dropna()

    # Align all series
    common = price.index.intersection(iv.index)
    price = price.loc[common]
    iv = iv.loc[common]
    rets = rets.reindex(common).dropna()

    dates = rets.index
    if len(dates) < 5:
        raise RuntimeError("Not enough data after alignment to run backtest.")

    # Hedge update dates and roll dates
    hedge_dates = set(_resample_index(dates, hedge_frequency))
    roll_dates = set(_resample_index(dates, "ME"))  # month-end rolls on available dates

    # Positions
    opt_pos = float(position_contracts)  # contracts (long)
    sh_pos = 0.0                         # hedge shares

    # Current option contract spec
    K: float | None = None
    dte_days: float | None = None

    # Equity accounting
    equity = float(initial_capital)
    equity_series: list[float] = []
    equity_index: list[pd.Timestamp] = []

    ret_series: list[float] = []
    ret_index: list[pd.Timestamp] = []

    # Greeks + state tracking
    delta_s: list[float] = []
    gamma_s: list[float] = []
    vega_s: list[float] = []
    opt_price_s: list[float] = []
    strike_s: list[float] = []
    dte_s: list[float] = []
    hedge_pos_s: list[float] = []
    costs_s: list[float] = []
    opt_notional_s: list[float] = []
    sh_trade_s: list[float] = []

    for i, t in enumerate(dates):
        S = float(price.loc[t])
        sig = float(iv.loc[t])
        r = float(rf_annual)

        # Roll into a new ~30D ATM option at month-end (or first day)
        roll_today = (t in roll_dates) or (K is None)
        if roll_today:
            K = S
            dte_days = float(maturity_days)

        assert K is not None and dte_days is not None

        # Decrease time to expiry by 1 day for today's valuation horizon
        dte_days = max(dte_days - 1.0, 0.0)
        T = _to_years(dte_days)

        # Price + Greeks today
        opt_px = bs_price(S, K, r, sig, T, kind)
        d = bs_delta(S, K, r, sig, T, kind)
        g = bs_gamma(S, K, r, sig, T)
        v = bs_vega(S, K, r, sig, T)
        # --- VOL TARGETING (position sizing) ---
        # Scale number of contracts so the strategy targets target_ann_vol per year.

        if roll_today:
            # Approx expected daily PnL volatility per 1 contract from gamma exposure:
            # For small moves: option PnL ≈ 0.5 * Gamma * (dS)^2
            # with dS ≈ S * rv_daily, so E[(dS)^2] ~ (S^2 * rv_daily^2)
            rv_daily = sig / np.sqrt(252.0)

            expected_daily_pnl_vol_per_contract = (
                0.5 * abs(g) * (S ** 2) * (rv_daily ** 2) * contract_multiplier
            )

            target_daily_vol_dollars = equity * float(target_ann_vol) / np.sqrt(252.0)

            contracts_target = target_daily_vol_dollars / (expected_daily_pnl_vol_per_contract + 1e-12)

            # Enforce at least 1 contract, and keep it an integer
            opt_pos = float(max(1, int(np.floor(contracts_target))))

        # Desired delta hedge (net delta ~0): shares = -delta * contracts * multiplier
        desired_sh = -d * opt_pos * contract_multiplier

        # Hedge update schedule
        update_hedge = (t in hedge_dates)
        sh_target = desired_sh if update_hedge else sh_pos

        # Stock trading cost on turnover
        sh_trade = sh_target - sh_pos
        stock_trade_notional = abs(sh_trade) * S
        stock_cost = (stock_cost_bps / 10000.0) * stock_trade_notional

        # Option costs on roll: approximate option notional as option price * multiplier * contracts
        option_notional = abs(opt_pos) * contract_multiplier * opt_px
        option_cost = (option_cost_bps / 10000.0) * option_notional if roll_today else 0.0
        roll_cost = (option_roll_cost_bps / 10000.0) * option_notional if roll_today else 0.0

        total_cost_today = stock_cost + option_cost + roll_cost

        # Apply hedge after incurring trading costs
        sh_pos = sh_target

        # Record today's state (end-of-day)
        equity_series.append(equity)
        equity_index.append(t)

        delta_s.append(d)
        gamma_s.append(g)
        vega_s.append(v)
        opt_price_s.append(opt_px)
        strike_s.append(float(K))
        dte_s.append(float(dte_days))
        hedge_pos_s.append(float(sh_pos))
        costs_s.append(float(total_cost_today))
        opt_notional_s.append(float(option_notional))
        sh_trade_s.append(float(sh_trade))

        # Stop if last day (no next-day PnL)
        if i == len(dates) - 1:
            break

        # Next day valuation inputs
        t_next = dates[i + 1]
        S_next = float(price.loc[t_next])
        sig_next = float(iv.loc[t_next])

        # Next day time to expiry
        dte_next = max(dte_days - 1.0, 0.0)
        T_next = _to_years(dte_next)

        # Reprice option next day
        opt_px_next = bs_price(S_next, float(K), r, sig_next, T_next, kind)

        # PnL decomposition (t -> t+1)
        option_pnl = (opt_px_next - opt_px) * opt_pos * contract_multiplier
        hedge_pnl = sh_pos * (S_next - S)
        daily_pnl = option_pnl + hedge_pnl - total_cost_today

        # Equity return
        if equity <= 0:
            # wiped out
            break

        rf_daily = rf_annual / 252.0
        daily_ret = float(daily_pnl / equity) + rf_daily
        equity = equity * (1.0 + daily_ret)


        ret_series.append(daily_ret)
        ret_index.append(t)

    equity_ser = pd.Series(equity_series, index=pd.DatetimeIndex(equity_index), name="Equity")
    returns = pd.Series(ret_series, index=pd.DatetimeIndex(ret_index), name="Return")

    nav = equity_ser / float(initial_capital)
    nav.name = "NAV"

    greeks = pd.DataFrame(
        {
            "delta": delta_s,
            "gamma": gamma_s,
            "vega": vega_s,
            "option_price": opt_price_s,
            "strike": strike_s,
            "dte_days": dte_s,
            "hedge_shares": hedge_pos_s,
            "option_notional_$": opt_notional_s,
            "stock_trade_shares": sh_trade_s,
            "costs_$": costs_s,
        },
        index=pd.DatetimeIndex(equity_index),
    )

    return {
        "nav": nav,
        "returns": returns,
        "equity": equity_ser,
        "greeks": greeks,
    }
