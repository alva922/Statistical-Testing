#Peña–Rodríguez Portmanteau Test
import numpy as np
import pandas as pd
from scipy.stats import gamma

def get_close_prices(data, tickers=("^GSPC", "^VIX")):
    """Extract Close prices from standard or MultiIndex yfinance data."""

    if isinstance(data.columns, pd.MultiIndex):
        close = data.xs("Close", axis=1, level=0)

        if not all(ticker in close.columns for ticker in tickers):
            close = data.xs("Close", axis=1, level=1)

        return close[list(tickers)]

    if "Close" in data.columns:
        data = data["Close"]

    return data[list(tickers)]

def pena_rodriguez_test(x, lags=20, alpha=0.05):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    m = lags

    if n <= m + 1 or np.var(x) == 0:
        raise ValueError("Insufficient observations or zero variance.")

    x = x - np.mean(x)
    denominator = np.dot(x, x)

    acf = np.array([        np.dot(x[k:], x[:-k]) / denominator        for k in range(1, m + 1)    ])

    adjusted_acf = np.sqrt(        (n + 2) / (n - np.arange(1, m + 1))    ) * acf

    R = np.eye(m + 1)

    for i in range(m + 1):
        for j in range(m + 1):
            k = abs(i - j)
            if k:
                R[i, j] = adjusted_acf[k - 1]

    sign, logdet = np.linalg.slogdet(R)

    if sign <= 0:
        raise ValueError("Autocorrelation matrix is not positive definite.")

    statistic = n * (1 - np.exp(logdet / m))

    shape = 3 * m * (m + 1) ** 2 / (        2 * (m + 1) * (2 * m + 1)    )

    scale = 3 * m * (m + 1) / (        2 * (m + 1) * (2 * m + 1)    )

    p_value = gamma.sf(statistic, a=shape, scale=scale)

    critical = gamma.ppf(1 - alpha, a=shape, scale=scale)

    return {        "observations": n,        "lags": m,        "statistic": statistic,        "critical_value": critical,        "p_value": p_value,        "reject_h0": p_value < alpha,        "acf": acf    }

def print_result(result, name):
    print(f"\nPeña–Rodríguez Portmanteau Test: {name}")
    print("=" * 65)
    print(f"Observations       : {result['observations']}")
    print(f"Lags               : {result['lags']}")
    print(f"D statistic        : {result['statistic']:.6f}")
    print(f"Critical value     : {result['critical_value']:.6f}")
    print(f"P-value            : {result['p_value']:.6f}")
    print(f"Reject H0          : {result['reject_h0']}")

    print("\nAutocorrelations")
    print("-" * 40)

    for lag, value in enumerate(result["acf"], 1):
        print(f"Lag {lag:2d}              : {value:+.6f}")

# --------------------------------------------------
# Extract prices and calculate log returns
# --------------------------------------------------

close_prices = get_close_prices(prices)

returns = np.log(close_prices / close_prices.shift(1)).dropna()

# --------------------------------------------------
# Peña–Rodríguez tests
# --------------------------------------------------

for column in returns.columns:
    result = pena_rodriguez_test(
        returns[column],        lags=20    )

    print_result(result, column)

eña–Rodríguez Portmanteau Test: ^GSPC
=================================================================
Observations       : 2994
Lags               : 20
D statistic        : 130.451839
Critical value     : 16.339178
P-value            : 0.000000
Reject H0          : True

Autocorrelations
----------------------------------------
Lag  1              : -0.129551
Lag  2              : +0.071898
Lag  3              : -0.027868
Lag  4              : -0.058459
Lag  5              : +0.042176
Lag  6              : -0.092328
Lag  7              : +0.117533
Lag  8              : -0.105658
Lag  9              : +0.111487
Lag 10              : -0.034824
Lag 11              : +0.018945
Lag 12              : +0.008811
Lag 13              : -0.058388
Lag 14              : +0.041025
Lag 15              : -0.078402
Lag 16              : +0.051766
Lag 17              : -0.027380
Lag 18              : +0.032697
Lag 19              : -0.012957
Lag 20              : -0.005820

Peña–Rodríguez Portmanteau Test: ^VIX
=================================================================
Observations       : 2994
Lags               : 20
D statistic        : 49.591230
Critical value     : 16.339178
P-value            : 0.000000
Reject H0          : True

Autocorrelations
----------------------------------------
Lag  1              : -0.074455
Lag  2              : -0.044731
Lag  3              : -0.018547
Lag  4              : -0.040308
Lag  5              : -0.004553
Lag  6              : -0.046227
Lag  7              : -0.028371
Lag  8              : -0.032441
Lag  9              : -0.016447
Lag 10              : -0.002182
Lag 11              : +0.014884
Lag 12              : -0.014053
Lag 13              : -0.004381
Lag 14              : -0.003110
Lag 15              : -0.011900
Lag 16              : -0.015771
Lag 17              : +0.007618
Lag 18              : +0.007384
Lag 19              : -0.008975
Lag 20              : +0.011507
