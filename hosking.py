#Hosking Test
#
import yfinance as yf
import numpy as np
from scipy.stats import chi2

tickers = ["SPY", "QQQ", "IWM", "GLD"]

data = yf.download(    tickers,    start="2020-01-01",    end="2026-01-01",    auto_adjust=True)["Close"]

returns = data.pct_change().dropna()

# Convert to a centered multivariate return matrix
Y = returns.to_numpy(dtype=float)
Y = Y - Y.mean(axis=0)

n, k = Y.shape
lags = 5

# Lag-zero covariance matrix
C0 = Y.T @ Y / n

# Check that the covariance matrix is positive definite
np.linalg.cholesky(C0)
C0_inv = np.linalg.inv(C0)

# Hosking modified multivariate portmanteau statistic
hosking_stat = 0.0

for h in range(1, lags + 1):
    Ch = Y[h:].T @ Y[:-h] / n

    term = np.trace(        Ch.T @ C0_inv @ Ch @ C0_inv    )

    hosking_stat += (n**2 / (n - h)) * term

# Raw multivariate series: no fitted VARMA parameters
df = k**2 * lags
p_value = chi2.sf(hosking_stat, df)

print(f"Hosking statistic: {hosking_stat:.4f}")
print(f"Degrees of freedom: {df}")
print(f"Hosking p-value:   {p_value:.6e}")
