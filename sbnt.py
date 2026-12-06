#A subsampling-based nonlinearity test
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.fft import fft, fft2

# ---------------------------------------------------------
# 1. Kernel-based second- and third-order spectral estimates
# ---------------------------------------------------------

def estimate_polyspectra(x, bandwidth, grid_size=256):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    n = len(x)

    m = int(bandwidth)
    lags = np.arange(-m, m + 1)

    if grid_size <= 2 * m + 1:
        raise ValueError("grid_size must exceed 2 * bandwidth + 1")

    # Sample second- and third-order cumulants
    c2 = np.empty(2 * m + 1)
    c3 = np.empty((2 * m + 1, 2 * m + 1))

    for i, h in enumerate(lags):
        start = max(0, -h)
        end = min(n, n - h)

        c2[i] = np.mean(            x[start:end] * x[start + h:end + h]        )

    for i, h in enumerate(lags):
        for j, k in enumerate(lags):
            start = max(0, -h, -k)
            end = min(n, n - h, n - k)

            c3[i, j] = np.mean(                x[start:end]                * x[start + h:end + h]                * x[start + k:end + k]            )

    # Bartlett lag window
    window = 1 - np.abs(lags) / (m + 1)

    c2 *= window
    c3 *= np.outer(window, window)

    # Embed centered lag arrays in zero-padded FFT arrays
    idx = np.mod(lags, grid_size)

    c2_grid = np.zeros(grid_size)
    c3_grid = np.zeros((grid_size, grid_size))

    c2_grid[idx] = c2
    c3_grid[np.ix_(idx, idx)] = c3

    # Spectral estimates
    f2 = np.real(fft(c2_grid)) / (2 * np.pi)
    f3 = fft2(c3_grid) / (2 * np.pi) ** 2

    return f2, f3

# ---------------------------------------------------------
# 2. Hinich normalized-bispectrum IQR statistic
# ---------------------------------------------------------

def hinich_bispectral_statistic(    x,    delta=0.20,    grid_size=256):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    n = len(x)
    bandwidth = max(2, int(n ** delta))

    f2, f3 = estimate_polyspectra(        x,        bandwidth,        grid_size    )

    # Principal frequency domain:
    # 0 < w1 < pi
    # 0 < w2 < min(w1, 2(pi - w1))

    i, j = np.meshgrid(        np.arange(1, grid_size // 2),        np.arange(1, grid_size // 2),        indexing="ij"    )

    mask = (        (j < i) &        (i + j < grid_size / 2)    )

    i = i[mask]
    j = j[mask]
    k = (i + j) % grid_size

    denominator = f2[i] * f2[j] * f2[k]

    # Exclude nonpositive or numerically negligible estimates
    tolerance = 1e-10 * max(np.max(np.abs(f2)), 1e-30)

    valid = denominator > tolerance ** 3

    if np.sum(valid) < 20:
        raise ValueError(
            f"Only {np.sum(valid)} valid frequency pairs. "
            "Increase grid_size or inspect the spectral estimates."        )

    i = i[valid]
    j = j[valid]
    k = k[valid]
    denominator = denominator[valid]

    normalized_bispectrum = (        np.abs(f3[i, j]) ** 2 / denominator    )

    statistic = (        np.percentile(normalized_bispectrum, 75)        - np.percentile(normalized_bispectrum, 25)    )

    return {        "statistic": float(statistic),        "bandwidth": bandwidth,        "frequency_pairs": len(normalized_bispectrum)    }

# ---------------------------------------------------------
# 3. Subsampling calibration
# ---------------------------------------------------------

def subsampling_bispectral_linearity_test(
    x,    alpha=0.05,    delta=0.20,    block_exponent=0.70,    grid_size=256):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    n = len(x)

    if n < 200:
        raise ValueError("At least 200 observations are recommended.")

    # Full-sample statistic
    full = hinich_bispectral_statistic(        x, delta, grid_size    )

    t_n = full["statistic"]
    m_n = full["bandwidth"]

    # Subsample size
    b = int(n ** block_exponent)
    b = max(50, min(b, n - 1))

    # Scaling prescribed by Berg et al. (2012)
    m_b = max(2, int(b ** delta))

    tau_n = n / m_n ** 2
    tau_b = b / m_b ** 2

    if tau_b / tau_n >= 1:
        raise ValueError(
            "Subsampling block is too large relative to the "
            "full sample. Adjust block_exponent and delta."        )

    # Overlapping contiguous subsamples
    subsample_stats = []

    for start in range(n - b + 1):
        block = x[start:start + b]

        result = hinich_bispectral_statistic(            block,            delta,            grid_size        )

        subsample_stats.append(result["statistic"])

    subsample_stats = np.asarray(subsample_stats)

    # Centered subsampling distribution
    centered_distribution = (        tau_b * (subsample_stats - t_n)    )

    # Full-sample scaled statistic
    observed = tau_n * t_n

    # Upper-tail critical value
    critical_value = np.quantile(        centered_distribution,        1 - alpha,        method="higher"    )

    # Empirical upper-tail p-value
    p_value = (        1 + np.sum(centered_distribution >= observed)    ) / (len(centered_distribution) + 1)
    reject = p_value <= alpha

    return {        "observations": n,        "block_size": b,        "subsamples": len(subsample_stats),        "bandwidth_full": m_n,        "bandwidth_block": m_b,        "frequency_pairs": full["frequency_pairs"],        "hinich_statistic": t_n,        "scaled_statistic": observed,        "critical_value": critical_value,        "p_value": p_value,        "significance_level": alpha,        "reject_H0": reject,        "linearity_rejected": reject,        "subsampling_ratio": tau_b / tau_n    }

# ---------------------------------------------------------
# 4. Download S&P 500 data
# ---------------------------------------------------------

df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True,    progress=False)

prices = df["Close"].squeeze().dropna()

returns = (    np.log(prices / prices.shift(1))    .dropna()    .to_numpy())

print("GSPC observations:", len(returns))

# ---------------------------------------------------------
# 5. Run test
# ---------------------------------------------------------

result = subsampling_bispectral_linearity_test(    returns,    alpha=0.05,    delta=0.20,    block_exponent=0.70,    grid_size=256)

print("\nHinich Bispectral Linearity Test")
print("=" * 55)

for key, value in result.items():
    print(f"{key:30s}: {value}")

GSPC observations: 1507

Hinich Bispectral Linearity Test
=======================================================
observations                  : 1507
block_size                    : 167
subsamples                    : 1341
bandwidth_full                : 4
bandwidth_block               : 2
frequency_pairs               : 3969
hinich_statistic              : 0.31556346622558196
scaled_statistic              : 29.722133975122002
critical_value                : -5.451113752354456
p_value                       : 0.0007451564828614009
significance_level            : 0.05
reject_H0                     : True
linearity_rejected            : True
subsampling_ratio             : 0.4432647644326476
