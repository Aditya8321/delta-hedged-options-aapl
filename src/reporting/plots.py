from __future__ import annotations
import os
import pandas as pd
import matplotlib.pyplot as plt

def _ensure(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def plot_nav(nav: pd.Series, outpath: str):
    _ensure(outpath)
    plt.figure()
    plt.plot(nav.index, nav.values)
    plt.title("Delta-Hedged Option Strategy NAV")
    plt.xlabel("Date")
    plt.ylabel("NAV")
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()

def plot_greeks(greeks: pd.DataFrame, outpath_prefix: str):
    _ensure(outpath_prefix + "_delta.png")

    for col in ["delta", "gamma", "vega"]:
        plt.figure()
        plt.plot(greeks.index, greeks[col].values)
        plt.title(col.upper())
        plt.xlabel("Date")
        plt.tight_layout()
        plt.savefig(outpath_prefix + f"_{col}.png", dpi=150)
        plt.close()
