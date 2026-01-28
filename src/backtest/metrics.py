from __future__ import annotations
import numpy as np
import pandas as pd

def annualized_return(r: pd.Series, periods_per_year: int) -> float:
    compounded = (1.0 + r).prod()
    years = len(r) / periods_per_year
    return compounded ** (1.0 / years) - 1.0 if years > 0 else np.nan

def annualized_vol(r: pd.Series, periods_per_year: int) -> float:
    return r.std(ddof=1) * np.sqrt(periods_per_year)

def sharpe(r: pd.Series, periods_per_year: int, rf_annual: float = 0.0) -> float:
    rf_per = rf_annual / periods_per_year
    x = r - rf_per
    vol = x.std(ddof=1)
    if vol == 0 or np.isnan(vol):
        return np.nan
    return (x.mean() / vol) * np.sqrt(periods_per_year)

def max_drawdown(nav: pd.Series) -> float:
    peak = nav.cummax()
    dd = nav / peak - 1.0
    return float(dd.min())
