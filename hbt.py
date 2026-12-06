#Hinich Bicorrelation Test
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import chi2
from statsmodels.tsa.ar_model import AutoReg

# Download S&P 500 historical data
data = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True)

prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

def hinich_bicorrelation_test(
    returns,
    window_size=250,
    exponent=0.4,
    significance=0.05,
    max_ar=10
):
    x = np.asarray(returns, dtype=float).ravel()
    x = x[np.isfinite(x)]

    if window_size <= 20:
        raise ValueError("Use a sufficiently large window.")

    n_windows = len(x) // window_size

    if n_windows == 0:
        raise ValueError("Not enough observations for one window.")

    L = int(np.floor(window_size ** exponent))

    if L < 2 or L >= window_size / 2:
        raise ValueError("Invalid lag length.")

    df_h = L * (L - 1) // 2
    results = []

    for k in range(n_windows):
        start = k * window_size
        end = start + window_size

        window = x[start:end]
        n = len(window)

        # Standardize within each window
        z = (window - window.mean()) / window.std(ddof=0)

        # Select AR order by the Hinich C test.
        # This removes linear serial dependence before H is tested.
        selected_ar = 0

        for p in range(max_ar + 1):
            if p == 0:
                residuals = z.copy()
            else:
                model = AutoReg(    z,      lags=p,      trend="n"  ).fit()

                residuals = model.resid

            residuals = (      residuals - residuals.mean()    ) / residuals.std(ddof=0)

            ne = len(residuals)

            c_stat = 0.0

            for lag in range(1, L + 1):
                corr_sum = np.sum(    residuals[:ne - lag]  * residuals[lag:]    ) / np.sqrt(ne - lag)

                c_stat += corr_sum ** 2

            c_pvalue = chi2.sf(c_stat, L)

            if c_pvalue >= significance:
                selected_ar = p
                break

        # Hinich H statistic on the prewhitened series
        z = residuals
        ne = len(z)

        H = 0.0

        for s in range(2, L + 1):
            for r in range(1, s):
                products = (
                    z[:ne - s]
                    * z[r:ne - s + r]
                    * z[s:]         )

                bicovariance = products.mean()

                G = np.sqrt(ne - s) * bicovariance

                H += G ** 2

        p_value = chi2.sf(H, df_h)

        results.append({            "window": k + 1,            "start": returns.index[start],            "end": returns.index[end - 1],            "observations": n,            "AR_order": selected_ar,            "C_pvalue": c_pvalue,            "H_statistic": H,            "H_df": df_h,            "H_pvalue": p_value,            "reject_H0": p_value < significance        })

    result = pd.DataFrame(results)

    # Adjust for testing multiple windows
    result["H_pvalue_bonferroni"] = np.minimum(
        result["H_pvalue"] * n_windows,        1.0    )

    result["reject_H0_adjusted"] = (        result["H_pvalue_bonferroni"] < significance    )

    return result

result = hinich_bicorrelation_test(
    returns,    window_size=250,    exponent=0.4,    significance=0.05,    max_ar=10)

print("Hinich Window-Based Bicorrelation Test")
print("=" * 72)
print(result.to_string(index=False))

print("\nSummary")
print("-" * 48)
print("Windows tested:", len(result))
print("Significant windows:",
      result["reject_H0"].sum())
print("Significant after Bonferroni:",
      result["reject_H0_adjusted"].sum())

Hinich Window-Based Bicorrelation Test
========================================================================
 window      start        end  observations  AR_order  C_pvalue  H_statistic  H_df      H_pvalue  reject_H0  H_pvalue_bonferroni  reject_H0_adjusted
      1 2020-01-03 2020-12-29           250         7  0.411026   433.386523    36  1.215947e-69       True         7.295681e-69                True
      2 2020-12-30 2021-12-27           250         0  0.730190    73.033013    36  2.559336e-04       True         1.535602e-03                True
      3 2021-12-28 2022-12-22           250         0  0.873757    53.636082    36  2.953169e-02       True         1.771902e-01               False
      4 2022-12-23 2023-12-21           250         0  0.982616    48.282995    36  8.284853e-02      False         4.970912e-01               False
      5 2023-12-22 2024-12-19           250         0  0.954043    76.802346    36  8.820011e-05       True         5.292007e-04                True
      6 2024-12-20 2025-12-19           250         1  0.079403   584.487473    36 2.969540e-100       True         1.781724e-99                True

Summary
------------------------------------------------
Windows tested: 6
Significant windows: 5
Significant after Bonferroni: 4
