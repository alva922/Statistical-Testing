#The Hosking Multivariate Portmanteau Test (Hosking, 1980)

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import chi2

def hosking_portmanteau_test(data, lags=20, significance=0.05):
    """
    Hosking multivariate portmanteau test.

    H0: No serial autocorrelation up to the specified lag.
    H1: Serial autocorrelation exists in at least one lag.
    """
    x = pd.DataFrame(data).dropna().to_numpy(dtype=float)

    n, p = x.shape

    if n <= lags:
        raise ValueError("Observations must exceed the number of lags.")

    if p < 1:
        raise ValueError("At least one time series is required.")

    if not np.isfinite(x).all():
        raise ValueError("Data must contain only finite values.")

    # Center the observations
    x = x - x.mean(axis=0)

    # Contemporaneous covariance matrix
    c0 = x.T @ x / n

    if np.linalg.matrix_rank(c0) < p:
        raise ValueError("Covariance matrix is singular.")

    # Calculate inverse covariance matrix
    c0_inv = np.linalg.inv(c0)

    q_stat = 0.0
    correlations = []

    for k in range(1, lags + 1):
        # Lag-k autocovariance matrix
        ck = x[k:].T @ x[:-k] / n

        # Hosking portmanteau contribution
        contribution = (            n**2 / (n - k)            * np.trace(ck.T @ c0_inv @ ck @ c0_inv)        )

        q_stat += contribution

        correlations.append({            "Lag": k,            "Contribution": contribution        })

    # Asymptotic chi-squared distribution
    df = p**2 * lags
    p_value = chi2.sf(q_stat, df)

    reject = p_value < significance

    return {        "observations": n,        "variables": p,        "lags": lags,        "statistic": q_stat,        "df": df,        "p_value": p_value,        "reject": reject,        "contributions": pd.DataFrame(correlations)    }

# Download market data
data = yf.download(    ["^GSPC", "^VIX"],    start="2015-01-01",    auto_adjust=True,    progress=False)

prices = data["Close"].dropna()

# S&P 500 log returns and VIX log changes
returns = np.log(prices / prices.shift(1)).dropna()

# Run the test
result = hosking_portmanteau_test(    returns,    lags=20)

print("Hosking Multivariate Portmanteau Test")
print("=" * 65)
print(f"Observations       : {result['observations']}")
print(f"Variables          : {result['variables']}")
print(f"Lags               : {result['lags']}")
print(f"Q statistic        : {result['statistic']:.6f}")
print(f"Degrees of freedom : {result['df']}")
print(f"P-value            : {result['p_value']:.6f}")
print(f"Reject H0          : {result['reject']}")

print("\nLag Contributions")
print("-" * 45)
print(result["contributions"].to_string(index=False))

Hosking Multivariate Portmanteau Test
=================================================================
Observations       : 2997
Variables          : 2
Lags               : 20
Q statistic        : 698.512048
Degrees of freedom : 80
P-value            : 0.000000
Reject H0          : True

Lag Contributions
---------------------------------------------
 Lag  Contribution
   1    102.282449
   2     68.808027
   3     15.660791
   4     32.643315
   5     28.016516
   6     70.551616
   7    112.569207
   8     46.833131
   9     86.131206
  10      9.545045
  11      1.676935
  12      5.630734
  13     19.154373
  14     28.997954
  15     25.792488
  16     27.631411
  17      6.913755
  18      6.049513
  19      1.940923
  20      1.682658
