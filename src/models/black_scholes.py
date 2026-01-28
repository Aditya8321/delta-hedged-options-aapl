from __future__ import annotations
import numpy as np
from scipy.stats import norm

def _d1(S: float, K: float, r: float, sigma: float, T: float) -> float:
    return (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * np.sqrt(T))

def _d2(d1: float, sigma: float, T: float) -> float:
    return d1 - sigma * np.sqrt(T)

def bs_price(S: float, K: float, r: float, sigma: float, T: float, kind: str) -> float:
    if T <= 0:
        if kind == "call":
            return max(S - K, 0.0)
        return max(K - S, 0.0)

    d1 = _d1(S, K, r, sigma, T)
    d2 = _d2(d1, sigma, T)

    if kind == "call":
        return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    elif kind == "put":
        return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))
    else:
        raise ValueError("kind must be 'call' or 'put'")

def bs_delta(S: float, K: float, r: float, sigma: float, T: float, kind: str) -> float:
    if T <= 0:
        if kind == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0

    d1 = _d1(S, K, r, sigma, T)
    if kind == "call":
        return float(norm.cdf(d1))
    elif kind == "put":
        return float(norm.cdf(d1) - 1.0)
    else:
        raise ValueError("kind must be 'call' or 'put'")

def bs_gamma(S: float, K: float, r: float, sigma: float, T: float) -> float:
    if T <= 0:
        return 0.0
    d1 = _d1(S, K, r, sigma, T)
    return float(norm.pdf(d1) / (S * sigma * np.sqrt(T)))

def bs_vega(S: float, K: float, r: float, sigma: float, T: float) -> float:
    # vega per 1.00 vol (not per 1%)
    if T <= 0:
        return 0.0
    d1 = _d1(S, K, r, sigma, T)
    return float(S * norm.pdf(d1) * np.sqrt(T))
