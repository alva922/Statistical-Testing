#Generalized Cross-Correlation (GCC) Portmanteau Test
#
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import chi2

# --------------------------------------------------
# Download S&P 500 and VIX data
# --------------------------------------------------

tickers = ["^GSPC", "^VIX"]

prices = yf.download(    tickers,    start="2015-01-01",    auto_adjust=True,    progress=False)["Close"]

prices.columns = ["GSPC", "VIX"]

# Calculate daily log returns
returns = np.log(prices / prices.shift(1)).dropna()

# --------------------------------------------------
# Generalized Cross-Correlation Portmanteau Test
# --------------------------------------------------

def generalized_cross_correlation_portmanteau(
    x,
    y,
    max_lags=20,
    alpha=0.05
):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)

    if len(x) != len(y):
        raise ValueError("Both series must have equal observations.")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Series contain missing or infinite values.")

    n = len(x)

    if not 1 <= max_lags < n:
        raise ValueError("Invalid maximum lag.")

    if n <= 5 * max_lags:
        raise ValueError("Insufficient observations.")

    x = x - np.mean(x)
    y = y - np.mean(y)

    sx = np.std(x)
    sy = np.std(y)

    if sx == 0 or sy == 0:
        raise ValueError("Constant series are not supported.")

    x = x / sx
    y = y / sy

    contributions = []
    correlations = []

    for lag in range(1, max_lags + 1):

        # Cross-correlation at lag k
        r_xy = np.dot(x[lag:], y[:-lag]) / (n - lag)

        correlations.append(r_xy)

        # Lag contribution
        contribution = n * r_xy ** 2

        contributions.append(contribution)

    # Overall test statistic
    q_stat = np.sum(contributions)

    # Asymptotic chi-square distribution
    df = max_lags

    critical_value = chi2.ppf(1 - alpha, df)
    p_value = chi2.sf(q_stat, df)

    reject_h0 = p_value < alpha

    # Lag contributions
    lag_results = pd.DataFrame({        "Lag": range(1, max_lags + 1),        "Cross-Correlation": correlations,        "Contribution": contributions    })

    lag_results["Contribution (%)"] = (
        100 * lag_results["Contribution"] / q_stat
        if q_stat > 0 else 0.0
    )

    return {        "n_obs": n,        "max_lags": max_lags,        "q_statistic": q_stat,        "degrees_of_freedom": df,        "critical_value": critical_value,        "p_value": p_value,        "alpha": alpha,        "reject_h0": reject_h0,        "lag_results": lag_results    }

# --------------------------------------------------
# Run the test
# --------------------------------------------------

results = generalized_cross_correlation_portmanteau(    returns["GSPC"],    returns["VIX"],    max_lags=20,    alpha=0.05)

# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\nGeneralized Cross-Correlation Portmanteau Test")
print("=" * 65)

print(f"Observations       : {results['n_obs']}")
print(f"Variables          : 2")
print(f"Maximum lags       : {results['max_lags']}")
print(f"Significance level : {results['alpha']:.4f}")

print("-" * 65)

print(f"Q statistic        : {results['q_statistic']:.6f}")
print(f"Degrees of freedom : {results['degrees_of_freedom']}")
print(f"Critical value     : {results['critical_value']:.6f}")
print(f"P-value            : {results['p_value']:.10f}")

print("-" * 65)

print(f"Reject H0          : {results['reject_h0']}")

print("\nLag-by-Lag Results")
print("-" * 65)

print(
    results["lag_results"].to_string(
        index=False,
        formatters={            "Cross-Correlation": "{:+.6f}".format,            "Contribution": "{:.6f}".format,            "Contribution (%)": "{:.2f}".format        }    ))

Generalized Cross-Correlation Portmanteau Test
=================================================================
Observations       : 2994
Variables          : 2
Maximum lags       : 20
Significance level : 0.0500
-----------------------------------------------------------------
Q statistic        : 52.330581
Degrees of freedom : 20
Critical value     : 31.410433
P-value            : 0.0001018828
-----------------------------------------------------------------
Reject H0          : True

Lag-by-Lag Results
-----------------------------------------------------------------
 Lag Cross-Correlation Contribution Contribution (%)
   1         +0.039214     4.604026             8.80
   2         -0.030115     2.715246             5.19
   3         -0.011494     0.395566             0.76
   4         +0.025731     1.982283             3.79
   5         -0.016199     0.785669             1.50
   6         +0.033505     3.361101             6.42
   7         -0.043224     5.593670            10.69
   8         +0.067686    13.716675            26.21
   9         -0.046959     6.602215            12.62
  10         -0.003987     0.047603             0.09
  11         -0.017448     0.911444             1.74
  12         -0.015923     0.759101             1.45
  13         +0.020516     1.260193             2.41
  14         -0.019353     1.121344             2.14
  15         +0.036424     3.972256             7.59
  16         -0.035127     3.694327             7.06
  17         -0.003742     0.041929             0.08
  18         -0.015336     0.704166             1.35
  19         +0.001648     0.008130             0.02
  20         +0.004233     0.053639             0.10
