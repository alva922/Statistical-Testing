#Hurst Exponent Test
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import linregress

def hurst_exponent_test(returns, min_window=10, max_window=None,
                        num_windows=20):
    """
    Hurst Exponent Estimation using the R/S method.

    H < 0.5: Anti-persistence
    H = 0.5: Random-walk-like behavior
    H > 0.5: Persistence
    """
    x = np.asarray(returns, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    n = len(x)

    if n < 100:
        raise ValueError("At least 100 observations are recommended.")

    if max_window is None:
        max_window = n // 4

    if min_window < 2 or max_window <= min_window:
        raise ValueError("Invalid window sizes.")

    windows = np.unique(        np.logspace(            np.log10(min_window),            np.log10(max_window),            num_windows        ).astype(int)    )

    rs_values = []

    for window in windows:
        n_blocks = n // window
        rs_block = []

        for i in range(n_blocks):
            block = x[i * window:(i + 1) * window]
            deviations = block - np.mean(block)
            cumulative = np.cumsum(deviations)

            R = np.max(cumulative) - np.min(cumulative)
            S = np.std(block, ddof=1)

            if S > 0:
                rs_block.append(R / S)

        if rs_block:
            rs_values.append(np.mean(rs_block))

    windows = windows[:len(rs_values)]

    if len(rs_values) < 3:
        raise ValueError("Insufficient valid window sizes.")

    # Log-log regression
    log_windows = np.log(windows)
    log_rs = np.log(rs_values)

    regression = linregress(log_windows, log_rs)

    hurst = regression.slope

    if hurst > 0.5:
        interpretation = "Persistent"
    elif hurst < 0.5:
        interpretation = "Anti-persistent"
    else:
        interpretation = "Random-walk-like"

    return {
        "observations": n,        "windows": len(windows),        "hurst_exponent": hurst,        "r_squared": regression.rvalue**2,        "slope_stderr": regression.stderr,        "interpretation": interpretation,        "log_windows": log_windows,        "log_rs": log_rs    }

# Download S&P 500 data
data = yf.download(    "^GSPC",    start="2021-01-01",    auto_adjust=True,    progress=False)

# Extract closing prices
close = data["Close"].squeeze()

# Calculate daily log returns
returns = np.log(close).diff().dropna()

# Run Hurst exponent estimation
result = hurst_exponent_test(returns)

# Display results
print("Hurst Exponent Test")
print("-" * 48)
print(f"Observations       : {result['observations']}")
print(f"Window sizes       : {result['windows']}")
print(f"Hurst exponent     : {result['hurst_exponent']:.6f}")
print(f"R-squared          : {result['r_squared']:.6f}")
print(f"Slope standard err.: {result['slope_stderr']:.6f}")
print(f"Interpretation     : {result['interpretation']}")

# Plot R/S regression
plt.figure(figsize=(9, 5))
plt.scatter(    result["log_windows"],    result["log_rs"],    label="Observed R/S values")

slope = result["hurst_exponent"]
intercept = np.mean(    result["log_rs"] - slope * result["log_windows"])

plt.plot(    result["log_windows"],    intercept + slope * result["log_windows"],    label=f"Hurst exponent = {slope:.4f}")

plt.xlabel("Log(Window Size)")
plt.ylabel("Log(Rescaled Range)")
plt.title("Hurst Exponent Estimation - GSPC Daily Log Returns")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

Hurst Exponent Test
------------------------------------------------
Observations       : 1485
Window sizes       : 20
Hurst exponent     : 0.546245
R-squared          : 0.996855
Slope standard err.: 0.007232
Interpretation     : Persistent
