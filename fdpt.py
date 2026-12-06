#Frequency-Domain Portmanteau Test

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

def frequency_domain_portmanteau_test(returns, bandwidth=None):
    """
    Hong-style Portmanteau Test (1996).

    H0: No serial correlation.
    H1: Serial correlation is present.
    """
    x = np.asarray(returns, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    x = x - np.mean(x)
    n = len(x)

    if n < 3:
        raise ValueError("At least three observations are required.")

    if np.dot(x, x) == 0:
        raise ValueError("Returns have zero variance.")

    if bandwidth is None:
        bandwidth = max(1, int(np.sqrt(n)))

    if not 1 <= bandwidth < n:
        raise ValueError("Bandwidth must be between 1 and n-1.")

    # Sample autocorrelations
    rho = np.array([        np.dot(x[k:], x[:-k]) / np.dot(x, x)        for k in range(1, bandwidth + 1)    ])

    # Bartlett kernel weights
    weights = 1 - np.arange(1, bandwidth + 1) / (bandwidth + 1)

    # Portmanteau statistic
    q_statistic = n * np.sum(weights * rho**2)

    # Standardized Hong statistic
    mean_q = np.sum(weights)
    variance_q = 2 * np.sum(weights**2)

    hong_statistic = (        q_statistic - mean_q    ) / np.sqrt(variance_q)
    p_value = norm.sf(hong_statistic)

    return {        "observations": n,        "bandwidth": bandwidth,        "Q_statistic": q_statistic,        "Hong_statistic": hong_statistic,        "p_value": p_value,        "reject_H0": p_value < 0.05    }

# Download S&P 500 data
data = yf.download(    "^GSPC",    start="2021-01-01",    auto_adjust=True,    progress=False)

# Extract closing prices (handles MultiIndex columns)
close = data["Close"].squeeze()

# Calculate daily log returns
returns = np.log(close).diff().dropna()

# Run test
result = frequency_domain_portmanteau_test(returns)

# Display results
print("Frequency-Domain Portmanteau Test")
print("-" * 48)
print(f"Observations       : {result['observations']}")
print(f"Bandwidth          : {result['bandwidth']}")
print(f"Q statistic        : {result['Q_statistic']:.6f}")
print(f"Hong statistic     : {result['Hong_statistic']:.6f}")
print(f"P-value            : {result['p_value']:.8f}")
print(f"Significance level : 0.05")
print(f"Reject H0          : {result['reject_H0']}")
print(f"Serial correlation : {result['reject_H0']}")

Frequency-Domain Portmanteau Test
------------------------------------------------
Observations       : 1485
Bandwidth          : 38
Q statistic        : 22.207562
Hong statistic     : 0.641403
P-value            : 0.26063054
Significance level : 0.05
Reject H0          : False
Serial correlation : False
