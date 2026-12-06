#Spectral Density-Based Tests for Serial Independence
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

from scipy.signal import periodogram
from scipy.stats import kstwobign

def bartlett_cumulative_periodogram_test(returns, significance=0.05):
    """
    Bartlett cumulative periodogram test for spectral flatness.

    H0: The series is serially uncorrelated (flat spectrum).
    H1: The series exhibits serial correlation (non-flat spectrum).
    """
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    x = x - np.mean(x)

    n = len(x)

    if n < 20:
        raise ValueError("At least 20 observations are required.")

    if np.var(x) == 0:
        raise ValueError("The series has zero variance.")

    # Periodogram at positive Fourier frequencies
    frequencies, spectrum = periodogram(        x,        detrend=False,        scaling="spectrum",        window="boxcar"    )

    # Exclude zero frequency and Nyquist frequency
    if n % 2 == 0:
        spectrum = spectrum[1:-1]
        frequencies = frequencies[1:-1]
    else:
        spectrum = spectrum[1:]
        frequencies = frequencies[1:]

    # Normalize periodogram ordinates
    cumulative = np.cumsum(spectrum) / np.sum(spectrum)

    m = len(cumulative)
    theoretical = np.arange(1, m + 1) / m

    # Kolmogorov-Smirnov distance
    statistic = np.max(np.abs(cumulative - theoretical))

    # Asymptotic Kolmogorov distribution
    scaled_statistic = np.sqrt(m) * statistic
    p_value = kstwobign.sf(scaled_statistic)

    critical_value = kstwobign.ppf(1 - significance) / np.sqrt(m)

    reject = p_value < significance

    print("Bartlett Cumulative Periodogram Test")
    print("-" * 50)
    print(f"Observations       : {n}")
    print(f"Fourier frequencies: {m}")
    print(f"Test statistic     : {statistic:.6f}")
    print(f"Scaled statistic   : {scaled_statistic:.6f}")
    print(f"Critical value     : {critical_value:.6f}")
    print(f"P-value            : {p_value:.8f}")
    print(f"Significance level : {significance}")
    print(f"Reject H0          : {reject}")
    print(f"Serial correlation : {reject}")

    # Cumulative periodogram plot
    plt.figure(figsize=(10, 5))

    plt.plot(        frequencies,        cumulative,        label="Observed cumulative periodogram"    )

    plt.plot(        frequencies,        theoretical,        "--",        label="Theoretical cumulative spectrum"    )

    plt.fill_between(        frequencies,        theoretical - critical_value,        theoretical + critical_value,        alpha=0.15,        label="Approximate KS acceptance bands"    )

    plt.xlabel("Frequency (cycles per observation)")
    plt.ylabel("Cumulative proportion of spectral power")
    plt.title("Bartlett Cumulative Periodogram Test - GSPC")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return {        "observations": n,        "frequencies": m,        "test_statistic": statistic,        "scaled_statistic": scaled_statistic,        "critical_value": critical_value,        "p_value": p_value,        "reject_h0": reject    }

# Download S&P 500 data
data = yf.download(    "^GSPC",    start="2021-01-01",    auto_adjust=True,    progress=False)

# Calculate daily log returns
close = data["Close"].squeeze().dropna()
returns = np.log(close / close.shift(1)).dropna()

# Run test
results = bartlett_cumulative_periodogram_test(returns)

Bartlett Cumulative Periodogram Test
--------------------------------------------------
Observations       : 1485
Fourier frequencies: 742
Test statistic     : 0.032911
Scaled statistic   : 0.896485
Critical value     : 0.049857
P-value            : 0.39760182
Significance level : 0.05
Reject H0          : False
Serial correlation : False
