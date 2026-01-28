from __future__ import annotations
import numpy as np
import pandas as pd

def simple_returns(price: pd.Series) -> pd.Series:
    return price.pct_change().dropna()

def realized_vol_annual(returns: pd.Series, lookback: int, ann: int = 252) -> pd.Series:
    return returns.rolling(lookback).std(ddof=1) * np.sqrt(ann)

def reconstructed_iv(
    returns: pd.Series,
    lookback: int,
    ewma_span: int,
    iv_floor: float,
    iv_cap: float,
    iv_multiplier: float,
    ann: int = 252,
) -> pd.Series:
    """
    IV proxy = smoothed realized vol * multiplier, clipped to [floor, cap].
    This yields a reproducible implied-vol “surface proxy” without option-chain history.
    """
    rv = realized_vol_annual(returns, lookback=lookback, ann=ann)
    iv = rv.ewm(span=ewma_span, adjust=False).mean()
    iv = (iv * float(iv_multiplier)).clip(lower=float(iv_floor), upper=float(iv_cap))
    return iv.dropna()
