#The Dalla–Giraitis–Phillips (DGP) robust tests
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

def robust_autocorrelation_test(y, lags=20):
    """
    HAC-style robust individual autocorrelation diagnostics.

    Note: This is not the exact Dalla-Giraitis-Phillips test.
    """
    x = pd.Series(y).dropna().to_numpy(dtype=float)
    x = x - x.mean()
    n = len(x)

    if n <= lags + 1:
        raise ValueError("Insufficient observations.")

    gamma0 = np.dot(x, x) / n

    if gamma0 <= 0:
        raise ValueError("Series has zero variance.")

    rho = np.array([
        np.dot(x[k:], x[:-k]) / (n * gamma0)
        for k in range(1, lags + 1)    ])

    results = []

    for k in range(1, lags + 1):
        products = x[k:] * x[:-k] / gamma0
        score = products - rho[k - 1]

        # Heteroskedasticity-robust variance estimate
        variance = np.mean(score**2)

        statistic = (
            np.sqrt(n) * rho[k - 1] / np.sqrt(variance)
            if variance > 0 else np.nan
        )

        pvalue = (
            2 * norm.sf(abs(statistic))
            if np.isfinite(statistic) else np.nan        )

        results.append({
            "Lag": k,          "Autocorrelation": rho[k - 1],            "Robust Statistic": statistic,            "P-value": pvalue,            "Reject H0": pvalue < 0.05        })

    return pd.DataFrame(results)

def print_results(name, results):
    print(f"\n{name} - Robust Autocorrelation Diagnostics")
    print("=" * 75)

    print(f"Number of lags       : {len(results)}")
    print(f"Significance level   : 0.05")
    print(f"Significant lags     : {results['Reject H0'].sum()}")

    print("\nLag-by-Lag Results")
    print("-" * 75)
    print(results.to_string(        index=False,        formatters={            "Autocorrelation": "{:+.6f}".format,            "Robust Statistic": "{:+.6f}".format,            "P-value": "{:.6g}".format        }    ))

# ============================================================
# 1. Download financial data
# ============================================================

data = yf.download(    ["^GSPC", "^VIX"],    start="2015-01-01",    auto_adjust=True,    progress=False)["Close"]

data = data.dropna()

# ============================================================
# 2. Calculate daily log returns
# ============================================================

returns = 100 * np.log(data / data.shift(1))
returns = returns.dropna()

gspc = returns["^GSPC"]
vix = returns["^VIX"]

# ============================================================
# 3. Run robust autocorrelation diagnostics
# ============================================================

lags = 20

gspc_results = robust_autocorrelation_test(    gspc,    lags=lags)

vix_results = robust_autocorrelation_test(    vix,    lags=lags)

# ============================================================
# 4. Display results
# ============================================================

print_results("S&P 500 (^GSPC)", gspc_results)
print_results("CBOE VIX (^VIX)", vix_results)

# ============================================================
# 5. Save results
# ============================================================

gspc_results.to_csv("gspc_robust_autocorrelation.csv", index=False)
vix_results.to_csv("vix_robust_autocorrelation.csv", index=False)

S&P 500 (^GSPC) - Robust Autocorrelation Diagnostics
===========================================================================
Number of lags       : 20
Significance level   : 0.05
Significant lags     : 6

Lag-by-Lag Results
---------------------------------------------------------------------------
 Lag Autocorrelation Robust Statistic    P-value  Reject H0
   1       -0.129128        -2.381240  0.0172544       True
   2       +0.072180        +1.304442   0.192083      False
   3       -0.026510        -0.558058   0.576805      False
   4       -0.060321        -1.295957    0.19499      False
   5       +0.043292        +0.964070   0.335011      False
   6       -0.092820        -1.966240  0.0492709       True
   7       +0.116842        +2.795392 0.00518368       True
   8       -0.106790        -2.382262  0.0172067       True
   9       +0.110103        +2.727210 0.00638723       True
  10       -0.034152        -0.856098   0.391943      False
  11       +0.017563        +0.467632   0.640048      False
  12       +0.010585        +0.301740   0.762851      False
  13       -0.058807        -1.737180  0.0823554      False
  14       +0.041416        +1.247441   0.212236      False
  15       -0.078623        -2.185591  0.0288456       True
  16       +0.052192        +1.677055  0.0935316      False
  17       -0.026495        -0.826865   0.408314      False
  18       +0.032897        +1.166412   0.243448      False
  19       -0.016615        -0.648048   0.516954      False
  20       -0.003370        -0.114366   0.908947      False

CBOE VIX (^VIX) - Robust Autocorrelation Diagnostics
===========================================================================
Number of lags       : 20
Significance level   : 0.05
Significant lags     : 2

Lag-by-Lag Results
---------------------------------------------------------------------------
 Lag Autocorrelation Robust Statistic   P-value  Reject H0
   1       -0.073755        -2.442880 0.0145706       True
   2       -0.043150        -1.671748  0.094574      False
   3       -0.017451        -0.688596  0.491078      False
   4       -0.042441        -1.785100 0.0742451      False
   5       -0.003421        -0.150145   0.88065      False
   6       -0.043796        -2.222794 0.0262297       True
   7       -0.032102        -1.425718   0.15395      False
   8       -0.033341        -1.695320 0.0900147      False
   9       -0.017083        -0.940235  0.347097      False
  10       -0.001610        -0.079984   0.93625      False
  11       +0.013507        +0.725881  0.467912      False
  12       -0.012197        -0.605255   0.54501      False
  13       -0.007444        -0.400543  0.688757      False
  14       +0.000480        +0.025523  0.979638      False
  15       -0.015694        -0.804383  0.421176      False
  16       -0.009238        -0.535419   0.59236      False
  17       +0.003320        +0.172535  0.863017      False
  18       +0.006285        +0.351895  0.724917      False
  19       -0.008008        -0.432895  0.665091      False
  20       +0.010229        +0.515465  0.606228      False
