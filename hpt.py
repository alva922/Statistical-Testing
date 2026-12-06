#Haugh–Pierce Test
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import chi2

def haugh_pierce_test(x, y, lags=20):
    data = pd.concat(        [x.rename("x"), y.rename("y")], axis=1    ).dropna()

    x = data["x"].to_numpy()
    y = data["y"].to_numpy()

    n = len(data)

    if n <= lags:
        raise ValueError("Observations must exceed the number of lags.")

    x = x - x.mean()
    y = y - y.mean()

    # Cross-correlations at positive and negative lags
    cross_corr = []

    for k in range(1, lags + 1):
        r_xy = np.corrcoef(x[k:], y[:-k])[0, 1]
        r_yx = np.corrcoef(y[k:], x[:-k])[0, 1]

        cross_corr.extend([r_xy, r_yx])

    cross_corr = np.asarray(cross_corr)

    # Haugh-Pierce portmanteau statistic
    statistic = n * np.sum(cross_corr**2)

    df = 2 * lags
    p_value = chi2.sf(statistic, df)

    return {        "observations": n,        "lags": lags,        "statistic": statistic,        "df": df,        "p_value": p_value,        "reject": p_value < 0.05,        "cross_correlations": cross_corr    }

# Download market data
tickers = ["^GSPC", "^VIX"]

prices = yf.download(    tickers,    start="2015-01-01",    auto_adjust=True,    progress=False)["Close"]

# Calculate daily log returns
returns = np.log(prices / prices.shift(1)).dropna()

# Apply Haugh-Pierce test
result = haugh_pierce_test(    returns["^GSPC"],    returns["^VIX"],    lags=20)

print("Haugh-Pierce Test")
print("=" * 65)
print(f"Observations : {result['observations']}")
print(f"Lags         : {result['lags']}")
print(f"Q statistic  : {result['statistic']:.6f}")
print(f"Degrees of freedom: {result['df']}")
print(f"P-value      : {result['p_value']:.6f}")
print(f"Reject H0    : {result['reject']}")

print("\nCross-correlations")
print("-" * 65)

for k in range(1, result["lags"] + 1):
    r_xy = result["cross_correlations"][2 * (k - 1)]
    r_yx = result["cross_correlations"][2 * (k - 1) + 1]

    print(        f"Lag {k:2d} | "        f"GSPC(t) vs VIX(t-{k}): {r_xy:+.5f} | "        f"VIX(t) vs GSPC(t-{k}): {r_yx:+.5f}"    )

Haugh-Pierce Test
=================================================================
Observations : 2994
Lags         : 20
Q statistic  : 111.882887
Degrees of freedom: 40
P-value      : 0.000000
Reject H0    : True

Cross-correlations
-----------------------------------------------------------------
Lag  1 | GSPC(t) vs VIX(t-1): +0.03924 | VIX(t) vs GSPC(t-1): +0.09797
Lag  2 | GSPC(t) vs VIX(t-2): -0.03007 | VIX(t) vs GSPC(t-2): +0.03229
Lag  3 | GSPC(t) vs VIX(t-3): -0.01147 | VIX(t) vs GSPC(t-3): +0.03018
Lag  4 | GSPC(t) vs VIX(t-4): +0.02572 | VIX(t) vs GSPC(t-4): +0.02655
Lag  5 | GSPC(t) vs VIX(t-5): -0.01620 | VIX(t) vs GSPC(t-5): +0.01668
Lag  6 | GSPC(t) vs VIX(t-6): +0.03361 | VIX(t) vs GSPC(t-6): +0.03853
Lag  7 | GSPC(t) vs VIX(t-7): -0.04339 | VIX(t) vs GSPC(t-7): +0.00129
Lag  8 | GSPC(t) vs VIX(t-8): +0.06785 | VIX(t) vs GSPC(t-8): +0.04022
Lag  9 | GSPC(t) vs VIX(t-9): -0.04711 | VIX(t) vs GSPC(t-9): -0.00680
Lag 10 | GSPC(t) vs VIX(t-10): -0.00404 | VIX(t) vs GSPC(t-10): +0.02936
Lag 11 | GSPC(t) vs VIX(t-11): -0.01757 | VIX(t) vs GSPC(t-11): -0.02425
Lag 12 | GSPC(t) vs VIX(t-12): -0.01599 | VIX(t) vs GSPC(t-12): +0.01068
Lag 13 | GSPC(t) vs VIX(t-13): +0.02057 | VIX(t) vs GSPC(t-13): +0.01749
Lag 14 | GSPC(t) vs VIX(t-14): -0.01939 | VIX(t) vs GSPC(t-14): +0.02059
Lag 15 | GSPC(t) vs VIX(t-15): +0.03656 | VIX(t) vs GSPC(t-15): +0.03272
Lag 16 | GSPC(t) vs VIX(t-16): -0.03516 | VIX(t) vs GSPC(t-16): +0.01713
Lag 17 | GSPC(t) vs VIX(t-17): -0.00373 | VIX(t) vs GSPC(t-17): +0.00817
Lag 18 | GSPC(t) vs VIX(t-18): -0.01560 | VIX(t) vs GSPC(t-18): -0.00979
Lag 19 | GSPC(t) vs VIX(t-19): +0.00175 | VIX(t) vs GSPC(t-19): +0.01573
Lag 20 | GSPC(t) vs VIX(t-20): +0.00430 | VIX(t) vs GSPC(t-20): -0.00703
