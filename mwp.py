#Multivariate Weighted Portmanteau Test
#
import numpy as np
import pandas as pd
from scipy.stats import chi2
import yfinance as yf

def multivariate_weighted_portmanteau(
    data,
    max_lags=20,
    weighting="bartlett",
    significance=0.05
):
    """
    Multivariate Weighted Portmanteau Test.

    Parameters
    ----------
    data : pd.DataFrame or np.ndarray
        Multivariate time series.
    max_lags : int
        Maximum number of lags.
    weighting : str
        Weighting scheme: bartlett, uniform, parzen.
    significance : float
        Significance level.

    Returns
    -------
    dict
        Test statistics and lag contributions.
    """

    X = np.asarray(data, dtype=float)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    if not np.isfinite(X).all():
        raise ValueError("Input contains missing or infinite values.")

    T, n = X.shape

    if T <= max_lags + 1:
        raise ValueError("Insufficient observations.")

    if np.any(np.std(X, axis=0) == 0):
        raise ValueError("Constant series detected.")

    # Standardize each variable
    X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=0)

    # Lag-zero covariance matrix
    Gamma0 = X.T @ X / T

    Gamma0_inv_sqrt = np.linalg.inv(        np.linalg.cholesky(Gamma0)    ).T

    contributions = []
    weights = []

    for k in range(1, max_lags + 1):

        # Sample autocovariance matrix
        Gamma_k = X[k:].T @ X[:-k] / T

        # Standardized autocorrelation matrix
        R_k = (
            Gamma0_inv_sqrt
            @ Gamma_k
            @ Gamma0_inv_sqrt.T
        )

        # Weighting schemes
        if weighting == "bartlett":
            weight = 1 - k / (max_lags + 1)

        elif weighting == "uniform":
            weight = 1.0

        elif weighting == "parzen":
            x = k / (max_lags + 1)
            if x <= 0.5:
                weight = 1 - 6*x**2 + 6*x**3
            else:
                weight = 2 * (1 - x)**3

        else:
            raise ValueError("Unknown weighting scheme.")

        # Weighted lag contribution
        contribution = (            T * weight * np.trace(R_k.T @ R_k)        )

        contributions.append(contribution)
        weights.append(weight)

    # Overall test statistic
    Q = np.sum(contributions)

    # Asymptotic degrees of freedom
    df = n**2 * max_lags

    # Chi-square approximation
    critical_value = chi2.ppf(1 - significance, df)
    p_value = chi2.sf(Q, df)

    reject = p_value < significance

    results = {        "observations": T,        "variables": n,        "max_lags": max_lags,        "weighting": weighting,        "Q_statistic": Q,        "degrees_of_freedom": df,        "critical_value": critical_value,        "p_value": p_value,        "reject_H0": reject    }

    lag_results = pd.DataFrame({        "Lag": range(1, max_lags + 1),        "Weight": weights,        "Contribution": contributions    })

    return results, lag_results

# --------------------------------------------------
# Download S&P 500 and VIX data
# --------------------------------------------------

tickers = ["^GSPC", "^VIX"]

prices = yf.download(    tickers,    start="2015-01-01",    auto_adjust=True,    progress=False)["Close"]

prices.columns = ["GSPC", "VIX"]

# Calculate daily log returns
returns = np.log(prices / prices.shift(1)).dropna()

# --------------------------------------------------
# Run Multivariate Weighted Portmanteau Test
# --------------------------------------------------

results, lag_results = multivariate_weighted_portmanteau(
    returns,    max_lags=20,    weighting="bartlett",    significance=0.05)

# --------------------------------------------------
# Display results
# --------------------------------------------------

print("Multivariate Weighted Portmanteau Test")
print("=" * 65)

print(f"Observations       : {results['observations']}")
print(f"Variables          : {results['variables']}")
print(f"Maximum lags       : {results['max_lags']}")
print(f"Weighting scheme   : {results['weighting']}")
print(f"Significance level : 0.05")

print("-" * 65)

print(f"Q statistic        : {results['Q_statistic']:.6f}")
print(f"Degrees of freedom : {results['degrees_of_freedom']}")
print(f"Critical value     : {results['critical_value']:.6f}")
print(f"P-value            : {results['p_value']:.10f}")
print(f"Reject H0          : {results['reject_H0']}")

print("-" * 65)
print("\nLag Contributions")
print("-" * 65)

print(lag_results.to_string(    index=False,    formatters={        "Weight": "{:.4f}".format,        "Contribution": "{:.6f}".format    }))

print("=" * 65)

Multivariate Weighted Portmanteau Test
=================================================================
Observations       : 2994
Variables          : 2
Maximum lags       : 20
Weighting scheme   : bartlett
Significance level : 0.05
-----------------------------------------------------------------
Q statistic        : 366.209997
Degrees of freedom : 80
Critical value     : 101.879474
P-value            : 0.0000000000
Reject H0          : True
-----------------------------------------------------------------

Lag Contributions
-----------------------------------------------------------------
 Lag Weight Contribution
   1 0.9524   108.310846
   2 0.9048    69.626423
   3 0.8571    13.321438
   4 0.8095    30.477454
   5 0.7619     6.398036
   6 0.7143    35.816350
   7 0.6667    40.532852
   8 0.6190    15.371998
   9 0.5714    22.858688
  10 0.5238     2.853140
  11 0.4762     1.863466
  12 0.4286     4.569834
  13 0.3810     1.655022
  14 0.3333     3.324141
  15 0.2857     2.565318
  16 0.2381     5.381074
  17 0.1905     0.659675
  18 0.1429     0.237181
  19 0.0952     0.179697
  20 0.0476     0.207366
