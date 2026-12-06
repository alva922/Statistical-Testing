#Mahdi–McLeod Portmanteau Test
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import chi2

def mahdi_mcleod_test(data, lags=20, alpha=0.05):
    """
    Mahdi-McLeod multivariate portmanteau test.

    Parameters
    ----------
    data : pd.DataFrame
        Multivariate time series.
    lags : int
        Maximum lag.
    alpha : float
        Significance level.
    """
    data = pd.DataFrame(data).dropna()
    X = data.to_numpy(dtype=float)

    n, k = X.shape

    if n <= lags:
        raise ValueError("Observations must exceed lags.")

    if np.any(np.std(X, axis=0) == 0):
        raise ValueError("All variables must have nonzero variance.")

    # Standardize observations
    X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)

    # Lag-zero covariance matrix
    Gamma0 = X.T @ X / n
    Gamma0_inv = np.linalg.inv(Gamma0)

    # Calculate lagged covariance matrices
    Q = 0.0
    contributions = []

    for h in range(1, lags + 1):
        Gamma_h = X[h:].T @ X[:-h] / n

        # Standardized cross-correlation matrix
        R_h = (
            Gamma0_inv @ Gamma_h
        )

        contribution = (
            n * np.trace(
                R_h.T @ R_h
            )
        )

        Q += contribution
        contributions.append(contribution)

    # Conventional multivariate portmanteau reference
    df = k**2 * lags
    p_value = chi2.sf(Q, df)
    critical = chi2.ppf(1 - alpha, df)

    return {
        "observations": n,
        "variables": k,
        "lags": lags,
        "statistic": Q,
        "df": df,
        "critical_value": critical,
        "p_value": p_value,
        "reject_h0": p_value < alpha,
        "contributions": contributions
    }

# --------------------------------------------------
# 1. Download market data
# --------------------------------------------------

tickers = ["^GSPC", "^VIX"]

prices = yf.download(
    tickers,
    start="2015-01-01",
    end="2026-01-01",
    auto_adjust=True,
    progress=False
)["Close"]

prices = prices.dropna()

# --------------------------------------------------
# 2. Calculate daily log returns
# --------------------------------------------------

returns = np.log(prices / prices.shift(1)).dropna()

returns.columns = ["GSPC", "VIX"]

# --------------------------------------------------
# 3. Run Mahdi-McLeod test
# --------------------------------------------------

result = mahdi_mcleod_test(
    returns,
    lags=20,
    alpha=0.05
)

# --------------------------------------------------
# 4. Display results
# --------------------------------------------------

print("Mahdi-McLeod Portmanteau Test")
print("=" * 65)

print(f"Observations       : {result['observations']}")
print(f"Variables          : {result['variables']}")
print(f"Lags               : {result['lags']}")
print(f"Q statistic        : {result['statistic']:.6f}")
print(f"Degrees of freedom : {result['df']}")
print(f"Critical value     : {result['critical_value']:.6f}")
print(f"P-value            : {result['p_value']:.6f}")
print(f"Reject H0          : {result['reject_h0']}")

print("\nLag Contributions")
print("-" * 40)

for lag, contribution in enumerate(
    result["contributions"], start=1
):
    print(f"Lag {lag:2d} : {contribution:.6f}")

Mahdi-McLeod Portmanteau Test
=================================================================
Observations       : 2765
Variables          : 2
Lags               : 20
Q statistic        : 2022.156181
Degrees of freedom : 80
Critical value     : 101.879474
P-value            : 0.000000
Reject H0          : True

Lag Contributions
----------------------------------------
Lag  1 : 72.877411
Lag  2 : 330.071377
Lag  3 : 21.829448
Lag  4 : 37.359240
Lag  5 : 88.802105
Lag  6 : 88.711772
Lag  7 : 462.033351
Lag  8 : 135.814464
Lag  9 : 318.613120
Lag 10 : 6.181631
Lag 11 : 0.958460
Lag 12 : 33.893706
Lag 13 : 45.309237
Lag 14 : 100.755236
Lag 15 : 71.501827
Lag 16 : 172.832428
Lag 17 : 8.783897
Lag 18 : 13.223456
Lag 19 : 1.014594
Lag 20 : 11.589420
