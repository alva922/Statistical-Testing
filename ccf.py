#The Cross-Correlation Function (CCF) measures the strength and direction of the linear relationship between two time series at different time lags.
#
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import acf

# ============================================================
# 1. Download financial data
# ============================================================

tickers = ["^GSPC", "^VIX"]

prices = yf.download(    tickers,    start="2015-01-01",    auto_adjust=True,    progress=False)["Close"]

prices = prices.dropna()

# Calculate daily log returns
returns = np.log(prices / prices.shift(1)).dropna()

x = returns["^GSPC"].to_numpy()
y = returns["^VIX"].to_numpy()

n = len(x)

print(f"Observations: {n}")

# ============================================================
# 2. Cross-correlation function
# ============================================================

def cross_correlation(x, y, max_lag=20):
    """
    CCF convention:
    Positive lag k = corr(X[t], Y[t-k])
    Negative lag k = corr(X[t], Y[t+|k|])
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) != len(y):
        raise ValueError("Series must have equal lengths.")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Series must not contain missing values.")

    if max_lag >= len(x):
        raise ValueError("max_lag must be smaller than sample size.")

    x = x - x.mean()
    y = y - y.mean()

    lags = np.arange(-max_lag, max_lag + 1)
    correlations = []

    for lag in lags:
        if lag > 0:
            a = x[lag:]
            b = y[:-lag]
        elif lag < 0:
            a = x[:lag]
            b = y[-lag:]
        else:
            a = x
            b = y

        correlations.append(np.corrcoef(a, b)[0, 1])

    return lags, np.asarray(correlations)

# ============================================================
# 3. Bartlett-style confidence intervals
# ============================================================

def bartlett_ccf_bounds(x, y, max_lag=20, alpha=0.05):
    """
    Approximate Bartlett standard errors under the
    null hypothesis of zero cross-correlation.

    Uses autocorrelation products of the two series.
    """

    n = len(x)

    ax = acf(x, nlags=max_lag, fft=True)
    ay = acf(y, nlags=max_lag, fft=True)

    se = []

    for lag in range(-max_lag, max_lag + 1):
        variance = 1.0

        for j in range(1, max_lag + 1):
            idx = abs(j - abs(lag))

            if idx <= max_lag:
                variance += 2 * ax[j] * ay[idx]

        se.append(np.sqrt(max(variance, 0) / n))

    z = 1.959964
    se = np.asarray(se)

    return -z * se, z * se

# ============================================================
# 4. Circular-shift permutation test
# ============================================================

def circular_shift_test(
    x,
    y,
    max_lag=20,
    n_permutations=5000,
    seed=42
):
    """
    Tests cross-correlation using circular shifts.

    Preserves the internal ordering and circular
    autocorrelation structure of each series.

    Returns:
        Raw empirical p-values
        Max-statistic adjusted p-values
    """

    rng = np.random.default_rng(seed)

    lags, observed = cross_correlation(x, y, max_lag)

    null = np.empty((n_permutations, len(lags)))

    for i in range(n_permutations):
        shift = rng.integers(1, len(y))
        shifted_y = np.roll(y, shift)

        _, null[i] = cross_correlation(            x, shifted_y, max_lag        )

    # Two-sided empirical p-values
    p_raw = (        1 + np.sum(            np.abs(null) >= np.abs(observed),            axis=0        )    ) / (n_permutations + 1)

    # Family-wise error correction using maximum statistic
    max_null = np.max(np.abs(null), axis=1)

    p_adjusted = np.array([        (1 + np.sum(max_null >= abs(value)))        / (n_permutations + 1)        for value in observed    ])

    return lags, observed, p_raw, p_adjusted

# ============================================================
# 5. Joint cross-correlation portmanteau test
# ============================================================

def cross_correlation_portmanteau(x, y, max_lag=20):
    """
    Joint test of zero cross-correlations across lags 1...m.

    Q = n * sum(r_xy(k)^2)

    Asymptotic chi-square approximation with m degrees
    of freedom, under suitable white-noise assumptions.
    """

    n = len(x)

    lags, ccf_values = cross_correlation(        x, y, max_lag    )

    positive = ccf_values[lags > 0]

    q_stat = n * np.sum(positive ** 2)

    df = max_lag
    p_value = chi2.sf(q_stat, df)

    critical = chi2.ppf(0.95, df)

    return {
        "Q statistic": q_stat,        "Degrees of freedom": df,        "Critical value": critical,        "P-value": p_value,        "Reject H0": p_value < 0.05    }

# ============================================================
# 6. Run the tests
# ============================================================

max_lag = 20

lags, ccf_values = cross_correlation(    x, y, max_lag)

lower, upper = bartlett_ccf_bounds(    x, y, max_lag)

lags, ccf_values, p_raw, p_adjusted = (
    circular_shift_test(        x,        y,        max_lag=max_lag,        n_permutations=5000    ))

# Apply Benjamini-Hochberg FDR correction
_, p_fdr, _, _ = multipletests(    p_raw,    alpha=0.05,    method="fdr_bh")

# ============================================================
# 7. Results table
# ============================================================

results = pd.DataFrame({
    "Lag": lags,    "CCF": ccf_values,    "Lower CI": lower,    "Upper CI": upper,    "Raw p-value": p_raw,    "FDR p-value": p_fdr,    "Max-stat p-value": p_adjusted})

results["Bartlett Significant"] = ( (results["CCF"] < results["Lower CI"]) |
    (results["CCF"] > results["Upper CI"]))

results["Permutation Significant"] = (    results["Raw p-value"] < 0.05)

results["Adjusted Significant"] = (    results["Max-stat p-value"] < 0.05)

print("\nCross-Correlation Function Significance Tests")
print("=" * 110)
print(results.to_string(    index=False,    float_format=lambda v: f"{v:.6f}"))

# ============================================================
# 8. Joint portmanteau test
# ============================================================

test = cross_correlation_portmanteau(    x, y, max_lag=max_lag)

print("\nCross-Correlation Portmanteau Test")
print("=" * 60)

for key, value in test.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:<25}: {value:.8f}")
    else:
        print(f"{key:<25}: {value}")

# ============================================================
# 9. Plot CCF with confidence intervals
# ============================================================

plt.figure(figsize=(13, 6))

plt.bar(    lags,    ccf_values,    width=0.65,    alpha=0.75,    label="Cross-correlation")

plt.plot(    lags,    upper,    linestyle="--",    label="Bartlett 95% bounds")

plt.plot(    lags,    lower,    linestyle="--")

plt.axhline(0, linewidth=0.8, color="black")

plt.xlabel("Lag")
plt.ylabel("Cross-correlation")
plt.title("Cross-Correlation Function: S&P 500 vs VIX Returns")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()

# ============================================================
# 10. Plot permutation-adjusted significance
# ============================================================

plt.figure(figsize=(13, 5))

plt.bar(    lags,    p_adjusted,    width=0.65,    alpha=0.75)

plt.axhline(    0.05,    linestyle="--",    label="5% significance level")

plt.xlabel("Lag")
plt.ylabel("Max-statistic adjusted p-value")
plt.title("Circular-Shift Permutation Test")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()

Observations: 2997

Cross-Correlation Function Significance Tests
==============================================================================================================
 Lag       CCF  Lower CI  Upper CI  Raw p-value  FDR p-value  Max-stat p-value  Bartlett Significant  Permutation Significant  Adjusted Significant
 -20 -0.012293 -0.035716  0.035716     0.498100     0.651513          1.000000                 False                    False                 False
 -19  0.020427 -0.035266  0.035266     0.261548     0.520223          1.000000                 False                    False                 False
 -18 -0.009443 -0.036994  0.036994     0.621276     0.771888          1.000000                 False                    False                 False
 -17  0.008269 -0.034716  0.034716     0.667866     0.782358          1.000000                 False                    False                 False
 -16  0.014469 -0.037921  0.037921     0.436113     0.596021          1.000000                 False                    False                 False
 -15  0.034756 -0.032523  0.032523     0.062787     0.230237          0.887423                  True                    False                 False
 -14  0.017771 -0.037617  0.037617     0.334533     0.554756          1.000000                 False                    False                 False
 -13  0.019460 -0.033480  0.033480     0.298740     0.532537          1.000000                 False                    False                 False
 -12  0.008140 -0.036415  0.036415     0.662867     0.782358          1.000000                 False                    False                 False
 -11 -0.020161 -0.036418  0.036418     0.279144     0.520223          1.000000                 False                    False                 False
 -10  0.026950 -0.034448  0.034448     0.148770     0.342965          1.000000                 False                    False                 False
  -9 -0.005272 -0.039935  0.039935     0.779044     0.874344          1.000000                 False                    False                 False
  -8  0.041900 -0.031352  0.031352     0.018596     0.152490          0.589682                  True                     True                 False
  -7  0.004458 -0.040380  0.040380     0.817037     0.881539          1.000000                 False                    False                 False
  -6  0.036954 -0.032044  0.032044     0.045391     0.186103          0.808038                  True                     True                 False
  -5  0.014878 -0.037662  0.037662     0.424115     0.596021          1.000000                 False                    False                 False
  -4  0.029440 -0.033738  0.033738     0.122176     0.333058          0.981204                 False                    False                 False
  -3  0.028334 -0.034700  0.034700     0.129974     0.333058          0.990602                 False                    False                 False
  -2  0.031498 -0.038902  0.038902     0.083583     0.263609          0.965007                 False                    False                 False
  -1  0.097322 -0.030437  0.030437     0.000200     0.004099          0.014197                  True                     True                  True
   0 -0.746770 -0.036260  0.036260     0.000200     0.004099          0.001200                  True                     True                  True
   1  0.038863 -0.030437  0.030437     0.033393     0.171141          0.719056                  True                     True                 False
   2 -0.030830 -0.038902  0.038902     0.090982     0.266447          0.968006                 False                    False                 False
   3 -0.012060 -0.034700  0.034700     0.508498     0.651513          1.000000                 False                    False                 False
   4  0.026855 -0.033738  0.033738     0.150570     0.342965          1.000000                 False                    False                 False
   5 -0.016915 -0.037662  0.037662     0.365327     0.554756          1.000000                 False                    False                 False
   6  0.033307 -0.032044  0.032044     0.067387     0.230237          0.932214                  True                    False                 False
   7 -0.042298 -0.040380  0.040380     0.024395     0.166700          0.572685                  True                     True                 False
   8  0.068738 -0.031352  0.031352     0.001800     0.024595          0.033793                  True                     True                  True
   9 -0.046245 -0.039935  0.039935     0.010398     0.106579          0.397920                  True                     True                 False
  10 -0.003835 -0.034448  0.034448     0.845431     0.888786          1.000000                 False                    False                 False
  11 -0.017289 -0.036418  0.036418     0.361728     0.554756          1.000000                 False                    False                 False
  12 -0.018098 -0.036415  0.036415     0.351530     0.554756          1.000000                 False                    False                 False
  13  0.022233 -0.033480  0.033480     0.247151     0.520223          1.000000                 False                    False                 False
  14 -0.020680 -0.037617  0.037617     0.276545     0.520223          1.000000                 False                    False                 False
  15  0.038838 -0.032523  0.032523     0.033193     0.171141          0.719456                  True                     True                 False
  16 -0.038337 -0.037921  0.037921     0.041192     0.186103          0.751050                  True                     True                 False
  17 -0.001917 -0.034716  0.034716     0.926815     0.926815          1.000000                 False                    False                 False
  18 -0.015402 -0.036994  0.036994     0.397321     0.581791          1.000000                 False                    False                 False
  19  0.002207 -0.035266  0.035266     0.911618     0.926815          1.000000                 False                    False                 False
  20  0.005275 -0.035716  0.035716     0.789042     0.874344          1.000000                 False                    False                 False
