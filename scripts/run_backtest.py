from __future__ import annotations
import os
import yaml
import pandas as pd

from src.data.fetch import fetch_adj_close
from src.features.vol import simple_returns, reconstructed_iv
from src.backtest.simulator import run_delta_hedged_option_strategy
from src.backtest.metrics import annualized_return, annualized_vol, sharpe, max_drawdown
from src.reporting.plots import plot_nav, plot_greeks

def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_yaml("configs/run.yaml")

    # Data
    ticker = cfg["data"]["ticker"]
    price = fetch_adj_close(
        ticker=ticker,
        start=cfg["data"]["start"],
        end=cfg["data"]["end"],
        cache_path=cfg["data"]["cache_path"],
    )

    rets = simple_returns(price)

    # Reconstructed IV proxy (no lookahead handled in simulator with shift)
    iv = reconstructed_iv(
        returns=rets,
        lookback=int(cfg["option"]["iv_lookback"]),
        ewma_span=int(cfg["option"]["iv_ewma_span"]),
        iv_floor=float(cfg["option"]["iv_floor"]),
        iv_cap=float(cfg["option"]["iv_cap"]),
        iv_multiplier=float(cfg["option"]["iv_multiplier"]),
        ann=int(cfg["backtest"]["annualization"]),
    )

    res = run_delta_hedged_option_strategy(
        price=price,
        iv_annual=iv,
        rf_annual=float(cfg["rates"]["rf_annual"]),
        kind=str(cfg["option"]["kind"]),
        maturity_days=int(cfg["option"]["maturity_days"]),
        contract_multiplier=int(cfg["option"]["contract_multiplier"]),
        position_contracts=int(cfg["option"]["position_contracts"]),
        hedge_frequency=str(cfg["hedge"]["hedge_frequency"]),
        delta_lag_days=int(cfg["hedge"]["delta_lag_days"]),
        stock_cost_bps=float(cfg["costs"]["stock_cost_bps"]),
        option_cost_bps=float(cfg["costs"]["option_cost_bps"]),
        option_roll_cost_bps=float(cfg["costs"]["option_roll_cost_bps"]),
        initial_capital=float(cfg["backtest"]["initial_capital"]),
        target_ann_vol=float(cfg["option"]["target_ann_vol"]),

    )

    out_base = cfg["outputs"]["base_dir"]
    os.makedirs(out_base, exist_ok=True)
    os.makedirs(os.path.join(out_base, "reports"), exist_ok=True)
    os.makedirs(os.path.join(out_base, "figures"), exist_ok=True)

    nav = res["nav"]
    r = res["returns"]
    greeks = res["greeks"]

    nav.to_csv(os.path.join(out_base, "reports", "nav.csv"))
    r.to_csv(os.path.join(out_base, "reports", "returns.csv"))
    greeks.to_csv(os.path.join(out_base, "reports", "greeks.csv"))
    iv.to_csv(os.path.join(out_base, "reports", "reconstructed_iv.csv"))

    ann = int(cfg["backtest"]["annualization"])
    summary = pd.DataFrame(
        {
            "CAGR": {"DeltaHedged": annualized_return(r, ann)},
            "AnnVol": {"DeltaHedged": annualized_vol(r, ann)},
            "Sharpe": {"DeltaHedged": sharpe(r, ann, rf_annual=float(cfg["rates"]["rf_annual"]))},
            "MaxDD": {"DeltaHedged": max_drawdown(nav)},
        }
    )

    summary.to_csv(os.path.join(out_base, "reports", "summary.csv"))

    plot_nav(nav, os.path.join(out_base, "figures", "nav.png"))
    plot_greeks(greeks, os.path.join(out_base, "figures", "greeks"))

    print("\n=== Performance Summary (Delta-Hedged Reconstructed Options) ===")
    print(summary.round(6))
    print(f"\nSaved outputs to: {out_base}/")

if __name__ == "__main__":
    main()
