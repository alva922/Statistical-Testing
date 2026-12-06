#Box–Pierce Cross-Correlation Test
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import chi2

def box_pierce_cross_correlation_test(x, y, lags=20):
    data = pd.concat(        [pd.Series(x, name="X"), pd.Series(y, name="Y")],        axis=1    ).dropna()

    x = data["X"].to_numpy(dtype=float)
    y = data["Y"].to_numpy(dtype=float)
    n = len(data)

    if n <= 2 * lags:
        raise ValueError("Insufficient observations for the selected lags.")

    def cross_corr(x, y, lag):
        if lag > 0:
            return np.corrcoef(x[lag:], y[:-lag])[0, 1]
        elif lag < 0:
            h = -lag
            return np.corrcoef(x[:-h], y[h:])[0, 1]
        return np.corrcoef(x, y)[0, 1]

    lag_values = np.arange(-lags, lags + 1)

    correlations = np.array([
        cross_corr(x, y, lag)
        for lag in lag_values    ])

    q_stat = n * np.sum(correlations ** 2)
    df = 2 * lags + 1
    p_value = chi2.sf(q_stat, df)

    results = pd.DataFrame({        "Lag": lag_values,        "Cross-Correlation": correlations    })

    return {        "observations": n,        "lags": lags,        "q_stat": q_stat,        "df": df,        "p_value": p_value,        "reject": p_value < 0.05,        "correlations": results    }

# Download S&P 500 and VIX data
prices = yf.download(    ["^GSPC", "^VIX"],    start="2015-01-01",    auto_adjust=True,    progress=False)["Close"]

prices.columns = ["GSPC", "VIX"]

# Calculate daily log returns
returns = np.log(prices / prices.shift(1)).dropna()

# Box-Pierce cross-correlation test
result = box_pierce_cross_correlation_test(    returns["GSPC"],    returns["VIX"],    lags=20)

print("Box-Pierce Cross-Correlation Test")
print("=" * 65)
print(f"Observations       : {result['observations']}")
print(f"Lags               : {result['lags']}")
print(f"Q statistic        : {result['q_stat']:.6f}")
print(f"Degrees of freedom : {result['df']}")
print(f"P-value            : {result['p_value']:.6f}")
print(f"Reject H0          : {result['reject']}")

print("\nCross-Correlations")
print("-" * 65)
print(result["correlations"].to_string(index=False))

Box-Pierce Cross-Correlation Test
=================================================================
Observations       : 2994
Lags               : 20
Q statistic        : 1780.919981
Degrees of freedom : 41
P-value            : 0.000000
Reject H0          : True

Cross-Correlations
-----------------------------------------------------------------
 Lag  Cross-Correlation
 -20          -0.007034
 -19           0.015714
 -18          -0.009745
 -17           0.008172
 -16           0.017112
 -15           0.032720
 -14           0.020575
 -13           0.017489
 -12           0.010686
 -11          -0.024230
 -10           0.029371
  -9          -0.006794
  -8           0.040242
  -7           0.001326
  -6           0.038482
  -5           0.016690
  -4           0.026550
  -3           0.030178
  -2           0.032282
  -1           0.097973
   0          -0.746636
   1           0.039234
   2          -0.030073
   3          -0.011472
   4           0.025721
   5          -0.016202
   6           0.033604
   7          -0.043388
   8           0.067854
   9          -0.047113
  10          -0.004035
  11          -0.017561
  12          -0.015994
  13           0.020573
  14          -0.019389
  15           0.036563
  16          -0.035171
  17          -0.003732
  18          -0.015583
  19           0.001742
  20           0.004295
