#Li–McLeod Multivariate Portmanteau Test
import numpy as np
import pandas as pd
from scipy.stats import chi2

def li_mcleod_test(data, lags=20, model_df=0):
    """
    Li-McLeod multivariate portmanteau test.

    Parameters
    ----------
    data : array-like or DataFrame
        Multivariate time series, with observations in rows.
    lags : int
        Maximum lag to test.
    model_df : int
        Degrees-of-freedom adjustment for fitted model parameters.

    Returns
    -------
    dict
        Test statistic, degrees of freedom, p-value and decision.
    """
    x = np.asarray(data, dtype=float)

    if x.ndim == 1:
        x = x[:, None]

    x = x[np.all(np.isfinite(x), axis=1)]

    n, k = x.shape

    if n <= lags:
        raise ValueError("Observations must exceed the number of lags.")

    if lags < 1:
        raise ValueError("lags must be at least 1.")

    # Center the series
    x = x - x.mean(axis=0)

    # Contemporaneous covariance matrix
    c0 = x.T @ x / n

    if np.linalg.matrix_rank(c0) < k:
        raise ValueError("Covariance matrix is singular.")

    c0_inv = np.linalg.inv(c0)

    q_stat = 0.0
    contributions = []

    for lag in range(1, lags + 1):
        ck = x[lag:].T @ x[:-lag] / n

        term = np.trace(            ck.T @ c0_inv @ ck @ c0_inv        )

        contribution = n**2 / (n - lag) * term

        q_stat += contribution
        contributions.append({            "Lag": lag,            "Contribution": contribution        })

    df = k**2 * lags - model_df

    if df <= 0:
        raise ValueError("Degrees of freedom must be positive.")

    p_value = chi2.sf(q_stat, df)

    return {        "Observations": n,        "Variables": k,        "Lags": lags,        "Q statistic": q_stat,        "Degrees of freedom": df,        "P-value": p_value,        "Reject H0": p_value < 0.05,        "Contributions": pd.DataFrame(contributions)    }

def print_li_mcleod(result):
    print("Li-McLeod Multivariate Portmanteau Test")
    print("=" * 65)
    print(f"Observations       : {result['Observations']}")
    print(f"Variables          : {result['Variables']}")
    print(f"Lags               : {result['Lags']}")
    print(f"Q statistic        : {result['Q statistic']:.6f}")
    print(f"Degrees of freedom : {result['Degrees of freedom']}")
    print(f"P-value            : {result['P-value']:.6f}")
    print(f"Reject H0          : {result['Reject H0']}")

    print("\nLag Contributions")
    print("-" * 40)
    print(result["Contributions"].to_string(index=False))

import yfinance as yf
import numpy as np
import pandas as pd

tickers = ["^GSPC", "^VIX"]

prices = yf.download(    tickers,    start="2015-01-01",    auto_adjust=True,    progress=False)["Close"]

returns = np.log(prices / prices.shift(1)).dropna()

returns.columns = ["GSPC", "VIX"]

result = li_mcleod_test(    returns,    lags=20)

print_li_mcleod(result)

Li-McLeod Multivariate Portmanteau Test
=================================================================
Observations       : 2994
Variables          : 2
Lags               : 20
Q statistic        : 700.896644
Degrees of freedom : 80
P-value            : 0.000000
Reject H0          : True

Lag Contributions
----------------------------------------
 Lag  Contribution
   1    102.614892
   2     69.431982
   3     16.144836
   4     32.063893
   5     28.368323
   6     69.863178
   7    109.195791
   8     46.584278
   9     86.546996
  10      9.958260
  11      2.298084
  12      5.452172
  13     19.774096
  14     30.213492
  15     26.794663
  16     29.207081
  17      7.541392
  18      5.946342
  19      1.330572
  20      1.566319
