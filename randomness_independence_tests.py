#Tests for Randomness and Independence

#Wald–Wolfowitz Runs Test

from scipy.stats import norm

def wald_wolfowitz_runs_test(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    # Remove zero observations
    x = x[x != 0]

    n = len(x)

    if n < 2:
        raise ValueError("At least 2 nonzero observations are required.")

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    # Classify observations by sign
    signs = np.sign(x)

    n_positive = np.sum(signs > 0)
    n_negative = np.sum(signs < 0)

    if n_positive == 0 or n_negative == 0:
        raise ValueError("Both positive and negative observations are required.")

    # Count observed runs
    runs = 1 + np.sum(signs[1:] != signs[:-1])

    # Expected number of runs
    expected_runs = (        1 + (2 * n_positive * n_negative) / n    )

    # Variance of the number of runs
    variance_runs = (
        2 * n_positive * nnegative        * (2 * n_positive * n_negative - n)        / (n**2 * (n - 1))    )

    std_runs = np.sqrt(variance_runs)

    # Standardized test statistic
    z_stat = (runs - expected_runs) / std_runs

    # Two-sided p-value
    p_value = 2 * norm.sf(abs(z_stat))

    # 95% confidence interval for expected runs
    z_critical = norm.ppf(1 - alpha / 2)

    lower = expected_runs - z_critical * std_runs
    upper = expected_runs + z_critical * std_runs

    return {
        "observations": n,        "positive_returns": n_positive,        "negative_returns": n_negative,        "observed_runs": runs,        "expected_runs": expected_runs,        "variance": variance_runs,        "std_runs": std_runs,        "test_statistic": z_stat,        "p_value": p_value,        "confidence_level": 1 - alpha,        "lower_limit": lower,        "upper_limit": upper,        "reject_null": p_value < alpha    }

# Download S&P 500 historical prices
df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True)

# Calculate daily log returns
returns = np.log(df["Close"]).diff().dropna()

# Run Wald-Wolfowitz test
result = wald_wolfowitz_runs_test(returns)

print("Wald-Wolfowitz Runs Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:25s}: {value:.6f}")
    else:
        print(f"{key:25s}: {value}")

Wald-Wolfowitz Runs Test
---------------------------------------------
observations             : 1507
positive_returns         : 819
negative_returns         : 688
observed_runs            : 781
expected_runs            : 748.806238
variance                 : 370.827598
std_runs                 : 19.256884
test_statistic           : 1.671805
p_value                  : 0.094563
confidence_level         : 0.950000
lower_limit              : 711.063438
upper_limit              : 786.549038
reject_null              : False

#Bartels Rank Test

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm, rankdata

def bartels_rank_test(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    if n < 3:
        raise ValueError("At least 3 observations are required.")

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    # Calculate average ranks
    ranks = rankdata(x, method="average")

    # Bartels rank von Neumann ratio
    numerator = np.sum(np.diff(ranks)**2)
    denominator = np.sum((ranks - np.mean(ranks))**2)

    rvn = numerator / denominator

    # Null distribution: asymptotic mean and variance
    expected_rvn = 2.0

    variance_rvn = (        4 * (n - 2) * (5 * n**2 - 2 * n - 9)        / (5 * n * (n + 1) * (n - 1)**2)    )

    std_rvn = np.sqrt(variance_rvn)

    # Standardized test statistic
    z_stat = (rvn - expected_rvn) / std_rvn

    # Two-sided p-value
    p_value = 2 * norm.sf(abs(z_stat))

    # Null reference interval
    z_critical = norm.ppf(1 - alpha / 2)
    lower = expected_rvn - z_critical * std_rvn
    upper = expected_rvn + z_critical * std_rvn

    return {        "observations": n,        "rank_von_neumann_ratio": rvn,        "expected_rvn": expected_rvn,        "variance": variance_rvn,        "std_rvn": std_rvn,        "test_statistic": z_stat,        "p_value": p_value,        "confidence_level": 1 - alpha,        "lower_limit": lower,        "upper_limit": upper,        "reject_null": p_value < alpha    }

# Download S&P 500 historical prices
df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True)
# Calculate daily log returns
returns = np.log(df["Close"]).diff().dropna()

# Run Bartels Rank Test
result = bartels_rank_test(returns)

print("Bartels Rank Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:25s}: {value:.6f}")
    else:
        print(f"{key:25s}: {value}")

Bartels Rank Test
---------------------------------------------
observations             : 1507
rank_von_neumann_ratio   : 2.078271
expected_rvn             : 2.000000
variance                 : 0.002652
std_rvn                  : 0.051496
test_statistic           : 1.519953
p_value                  : 0.128523
confidence_level         : 0.950000
lower_limit              : 1.899070
upper_limit              : 2.100930
reject_null              : False

# Turning Point Test

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

# Download S&P 500 data
df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True,    progress=False)

# Calculate log returns
prices = df["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna().to_numpy()

# Turning Point Test
def turning_point_test(x, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    if n < 3:
        raise ValueError("At least 3 observations are required.")

    # Identify local maxima and minima
    turning_points = (
        ((x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])) |
        ((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:]))    )

    observed = int(turning_points.sum())

    # Expected number and variance under randomness
    expected = (2 * n - 4) / 3
    variance = (16 * n - 29) / 90
    std = np.sqrt(variance)

    # Standardized test statistic
    statistic = (observed - expected) / std

    # Two-sided p-value
    p_value = 2 * norm.sf(abs(statistic))

    critical = norm.ppf(1 - (1 - confidence_level) / 2)

    return {        "observations": n,        "observed_turning_points": observed,        "expected_turning_points": expected,        "variance": variance,        "std_turning_points": std,        "test_statistic": statistic,        "p_value": p_value,        "confidence_level": confidence_level,        "lower_limit": expected - critical * std,        "upper_limit": expected + critical * std,        "randomness_rejected": p_value < 1 - confidence_level    }

result = turning_point_test(returns)

print("Turning Point Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Turning Point Test
---------------------------------------------
observations                  : 1507
observed_turning_points       : 1015
expected_turning_points       : 1003.333333
variance                      : 267.588889
std_turning_points            : 16.358144
test_statistic                : 0.713202
p_value                       : 0.475721
confidence_level              : 0.950000
lower_limit                   : 971.271959
upper_limit                   : 1035.394707
randomness_rejected           : False

#Difference-Sign Test

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm

# Download S&P 500 data
df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True,    progress=False)

# Calculate log returns
prices = df["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna().to_numpy()

# Difference-Sign Test
def difference_sign_test(x, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    # Calculate consecutive differences
    differences = np.diff(x)

    # Remove zero differences
    differences = differences[differences != 0]

    n = len(differences)

    if n < 1:
        raise ValueError("Insufficient non-zero differences.")

    # Count positive differences
    positive = np.sum(differences > 0)

    # Expected count and variance under randomness
    expected = n / 2
    variance = n / 4
    std = np.sqrt(variance)

    # Standardized test statistic
    statistic = (positive - expected) / std

    # Two-sided p-value
    p_value = 2 * norm.sf(abs(statistic))

    critical = norm.ppf(1 - (1 - confidence_level) / 2)

    return {        "observations": n,        "positive_differences": int(positive),        "negative_differences": int(n - positive),        "expected_positive": expected,        "variance": variance,        "std_positive": std,        "test_statistic": statistic,        "p_value": p_value,        "confidence_level": confidence_level,        "lower_limit": expected - critical * std,        "upper_limit": expected + critical * std,        "randomness_rejected": p_value < 1 - confidence_level    }

result = difference_sign_test(returns)

print("Difference-Sign Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Difference-Sign Test
---------------------------------------------
observations                  : 1506
positive_differences          : 727
negative_differences          : 779
expected_positive             : 753.000000
variance                      : 376.500000
std_positive                  : 19.403608
test_statistic                : -1.339957
p_value                       : 0.180259
confidence_level              : 0.950000
lower_limit                   : 714.969627
upper_limit                   : 791.030373
randomness_rejected           : False

# Cox–Stuart Test

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import binomtest

# Download S&P 500 data
df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True,    progress=False)

# Calculate log returns
prices = df["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna().to_numpy()

# Cox-Stuart Test
def cox_stuart_test(x, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    n = len(x)
    half = n // 2

    # Compare corresponding observations
    first = x[:half]
    second = x[-half:]

    differences = second - first

    # Remove ties
    differences = differences[differences != 0]

    m = len(differences)

    if m == 0:
        raise ValueError("No non-zero paired differences.")

    positive = int(np.sum(differences > 0))
    negative = int(np.sum(differences < 0))

    # Exact two-sided binomial test
    test = binomtest(        positive,        n=m,        p=0.5,        alternative="two-sided"    )

    # Normal approximation for descriptive statistic
    expected = m / 2
    variance = m / 4
    std = np.sqrt(variance)

    statistic = (positive - expected) / std

    critical = 1.959963984540054  # 95% normal critical value

    return {        "observations": n,        "paired_differences": m,        "positive_differences": positive,        "negative_differences": negative,        "expected_positive": expected,        "variance": variance,        "std_positive": std,        "test_statistic": statistic,        "p_value": test.pvalue,        "confidence_level": confidence_level,        "lower_limit": expected - critical * std,        "upper_limit": expected + critical * std,        "trend_detected": test.pvalue < 1 - confidence_level    }

result = cox_stuart_test(returns)

print("Cox-Stuart Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Cox-Stuart Test
---------------------------------------------
observations                  : 1507
paired_differences            : 753
positive_differences          : 383
negative_differences          : 370
expected_positive             : 376.500000
variance                      : 188.250000
std_positive                  : 13.720423
test_statistic                : 0.473746
p_value                       : 0.661919
confidence_level              : 0.950000
lower_limit                   : 349.608466
upper_limit                   : 403.391534
trend_detected                : False

# Mann–Kendall Test

from scipy.stats import kendalltau, norm

# Mann-Kendall Test
def mann_kendall_test(x, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    n = len(x)

    if n < 2:
        raise ValueError("At least 2 observations are required.")

    # Calculate Mann-Kendall S statistic
    s = 0

    for i in range(n - 1):
        s += np.sign(x[i + 1:] - x[i]).sum()

    # Account for ties in variance
    _, counts = np.unique(x, return_counts=True)
    tie_term = np.sum(counts * (counts - 1) * (2 * counts + 5))

    variance = (
        n * (n - 1) * (2 * n + 5) - tie_term    ) / 18

    std = np.sqrt(variance)

    # Continuity-corrected Z statistic
    if s > 0:
        z = (s - 1) / std
    elif s < 0:
        z = (s + 1) / std
    else:
        z = 0.0

    # Two-sided p-value
    p_value = 2 * norm.sf(abs(z))

    # Kendall's tau
    tau = s / (n * (n - 1) / 2)

    # Trend classification
    if p_value < 1 - confidence_level:
        trend = "Increasing" if z > 0 else "Decreasing"
    else:
        trend = "No significant trend"

    return {        "observations": n,        "S_statistic": s,        "variance": variance,        "std_statistic": std,        "test_statistic": z,        "p_value": p_value,        "kendall_tau": tau,        "confidence_level": confidence_level,        "trend": trend,        "trend_detected": p_value < 1 - confidence_level    }

result = mann_kendall_test(returns)

print("Mann-Kendall Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Mann-Kendall Test
---------------------------------------------
observations                  : 1507
S_statistic                   : -6493.000000
variance                      : 380652627.666667
std_statistic                 : 19510.321055
test_statistic                : -0.332747
p_value                       : 0.739325
kendall_tau                   : -0.005722
confidence_level              : 0.950000
trend                         : No significant trend
trend_detected                : False

#Spearman Rank Independence Test

# Create consecutive return pairs
x = returns.iloc[:-1].to_numpy()
y = returns.iloc[1:].to_numpy()

# Spearman Rank Independence Test
def spearman_rank_test(x, y, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Remove invalid observations
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    n = len(x)

    if n < 3:
        raise ValueError("At least 3 paired observations are required.")

    # Spearman rank correlation
    correlation, p_value = spearmanr(        x, y,        alternative="two-sided"    )

    # Approximate test statistic
    if abs(correlation) < 1:
        statistic = correlation * np.sqrt(            (n - 2) / (1 - correlation**2)        )
    else:
        statistic = np.sign(correlation) * np.inf

    # Normal approximation for descriptive confidence limits
    critical = norm.ppf(        1 - (1 - confidence_level) / 2    )

    # Fisher transformation
    if abs(correlation) < 1:
        z_r = np.arctanh(correlation)
        se = 1 / np.sqrt(n - 3)

        lower = np.tanh(z_r - critical * se)
        upper = np.tanh(z_r + critical * se)
    else:
        lower = correlation
        upper = correlation

    return {        "observations": n,        "spearman_correlation": correlation,        "test_statistic": statistic,        "p_value": p_value,        "confidence_level": confidence_level,        "lower_limit": lower,        "upper_limit": upper,      "independence_rejected": p_value < 1 - confidence_level    }

result = spearman_rank_test(x, y)

print("Spearman Rank Independence Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Spearman Rank Independence Test
---------------------------------------------
observations                  : 1506
spearman_correlation          : -0.039994
test_statistic                : -1.552249
p_value                       : 0.120813
confidence_level              : 0.950000
lower_limit                   : -0.090324
upper_limit                   : 0.010540
independence_rejected         : False

#Kendall's Tau Independence Test
from scipy.stats import kendalltau, norm
# Create consecutive return pairs
x = returns.iloc[:-1].to_numpy()
y = returns.iloc[1:].to_numpy()

# Kendall's Tau Independence Test
def kendall_tau_test(x, y, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # Remove invalid observations
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    n = len(x)

    if n < 3:
        raise ValueError("At least 3 paired observations are required.")

    # Kendall's Tau-b correlation
    tau, p_value = kendalltau(        x, y,        variant="b",        method="auto",        alternative="two-sided"    )

    # Approximate variance under the independence null
    _, counts_x = np.unique(x, return_counts=True)
    _, counts_y = np.unique(y, return_counts=True)

    tie_x = np.sum(counts_x * (counts_x - 1) * (2 * counts_x + 5))
    tie_y = np.sum(counts_y * (counts_y - 1) * (2 * counts_y + 5))

    variance = (        2 * (2 * n + 5) / (9 * n * (n - 1))    )

    # Standardized test statistic
    if variance > 0:
        statistic = tau / np.sqrt(variance)
    else:
        statistic = 0.0

    # Normal approximation for descriptive confidence limits
    critical = norm.ppf(        1 - (1 - confidence_level) / 2    )

    # Fisher-style approximation for tau
    se = np.sqrt(variance)
    lower = max(-1, tau - critical * se)
    upper = min(1, tau + critical * se)

    return {        "observations": n,        "kendall_tau": tau,        "variance": variance,        "std_tau": se,        "test_statistic": statistic,        "p_value": p_value,        "confidence_level": confidence_level,        "lower_limit": lower,        "upper_limit": upper,        "independence_rejected": p_value < 1 - confidence_level    }

result = kendall_tau_test(x, y)

print("Kendall's Tau Independence Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Kendall's Tau Independence Test
---------------------------------------------
observations                  : 1506
kendall_tau                   : -0.027756
variance                      : 0.000296
std_tau                       : 0.017199
test_statistic                : -1.613829
p_value                       : 0.106564
confidence_level              : 0.950000
lower_limit                   : -0.061465
upper_limit                   : 0.005953
independence_rejected         : False

#Hoeffding's D Test

# Create consecutive return pairs
x = returns.iloc[:-1].to_numpy()
y = returns.iloc[1:].to_numpy()

# Hoeffding's D Test
def hoeffding_d_test(x, y, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]

    n = len(x)

    if n < 5:
        raise ValueError("At least 5 paired observations are required.")

    # Compute ranks, using average ranks for ties
    r = rankdata(x, method="average")
    s = rankdata(y, method="average")

    # Joint ranks
    q = np.array([
        np.sum((x <= xi) & (y <= yi))
        for xi, yi in zip(x, y)    ])

    # Hoeffding's D statistic
    d1 = np.sum((q - 1) * (q - 2))
    d2 = np.sum((r - 1) * (r - 2) * (s - 1) * (s - 2))
    d3 = np.sum((r - 2) * (s - 2) * (q - 1))

    D = (        30 * (            (n - 2) * (n - 3) * d1            + d2            - 2 * (n - 2) * d3        )        / (n * (n - 1) * (n - 2) * (n - 3) * (n - 4))    )

    # Approximate null variance
    variance = 1 / (45 * n)

    # Standardized statistic
    statistic = D / np.sqrt(variance)

    # Approximate two-sided p-value
    p_value = 2 * norm.sf(abs(statistic))

    critical = norm.ppf(        1 - (1 - confidence_level) / 2    )

    return {        "observations": n,        "hoeffding_D": D,        "variance": variance,        "std_D": np.sqrt(variance),        "test_statistic": statistic,        "p_value": p_value,        "confidence_level": confidence_level,        "lower_limit": D - critical * np.sqrt(variance),        "upper_limit": D + critical * np.sqrt(variance),        "independence_rejected": p_value < 1 - confidence_level    }

result = hoeffding_d_test(x, y)

print("Hoeffding's D Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Hoeffding's D Test
---------------------------------------------
observations                  : 1506
hoeffding_D                   : 0.001773
variance                      : 0.000015
std_D                         : 0.003841
test_statistic                : 0.461584
p_value                       : 0.644380
confidence_level              : 0.950000
lower_limit                   : -0.005756
upper_limit                   : 0.009302
independence_rejected         : False

#Blum–Kiefer–Rosenblatt Test

# Create consecutive return pairs
x = returns.iloc[:-1].to_numpy()
y = returns.iloc[1:].to_numpy()

# Blum-Kiefer-Rosenblatt Test
def bkr_test(x, y, permutations=1999, seed=42):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]

    n = len(x)

    if n < 5:
        raise ValueError("At least 5 paired observations are required.")

    if permutations < 1:
        raise ValueError("At least 1 permutation is required.")

    # Empirical joint distribution
    def bkr_statistic(a, b):
        # Pairwise empirical marginal and joint distributions
        a_le = a[:, None] <= a[None, :]
        b_le = b[:, None] <= b[None, :]

        f = a_le.mean(axis=0)
        g = b_le.mean(axis=0)
        h = (a_le & b_le).mean(axis=0)

        # Blum-Kiefer-Rosenblatt statistic
        return n * np.mean((h - f * g) ** 2)

    observed = bkr_statistic(x, y)

    # Permutation test
    rng = np.random.default_rng(seed)
    exceedances = 0

    for _ in range(permutations):
        y_perm = rng.permutation(y)
        perm_stat = bkr_statistic(x, y_perm)

        if perm_stat >= observed:
            exceedances += 1

    p_value = (exceedances + 1) / (permutations + 1)

    return {        "observations": n,        "bkr_statistic": observed,        "permutations": permutations,        "p_value": p_value,        "independence_rejected": p_value < 0.05    }

result = bkr_test(x, y)

print("Blum-Kiefer-Rosenblatt Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Blum-Kiefer-Rosenblatt Test
---------------------------------------------
observations                  : 1506
bkr_statistic                 : 0.118986
permutations                  : 1999
p_value                       : 0.003500
independence_rejected         : True

#Distance Covariance Independence Test
!pip install dcor

# Create consecutive return pairs
x = returns.iloc[:-1].to_numpy()
y = returns.iloc[1:].to_numpy()

# Distance Covariance Independence Test
def distance_covariance_test(    x, y, num_resamples=1999, seed=42):
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)

    valid = np.isfinite(x[:, 0]) & np.isfinite(y[:, 0])
    x = x[valid]
    y = y[valid]

    n = len(x)

    if n < 5:
        raise ValueError("At least 5 paired observations are required.")

    # Distance covariance and correlation
    d_cov = dcor.distance_covariance(x, y)
    d_corr = dcor.distance_correlation(x, y)

    # Permutation-based independence test
    test = dcor.independence.distance_covariance_test(        x,        y,        num_resamples=num_resamples,        random_state=seed    )

    return {        "observations": n,        "distance_covariance": d_cov,        "distance_correlation": d_corr,        "test_statistic": test.statistic,        "p_value": test.p_value,        "permutations": num_resamples,        "independence_rejected": test.p_value < 0.05    }

result = distance_covariance_test(x, y)

print("Distance Covariance Independence Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Distance Covariance Independence Test
---------------------------------------------
observations                  : 1506
distance_covariance           : 0.000837
distance_correlation          : 0.132601
test_statistic                : 0.001056
p_value                       : 0.000500
permutations                  : 1999
independence_rejected         : True

#Hilbert–Schmidt Independence Criterion (HSIC)

x = returns.iloc[:-1].to_numpy()
y = returns.iloc[1:].to_numpy()
n = len(x)

# Gaussian RBF kernel
def rbf_kernel(x):
    x = x.reshape(-1, 1)
    d2 = cdist(x, x, metric="sqeuclidean")
    sigma2 = np.median(d2[d2 > 0]) / 2
    return np.exp(-d2 / (2 * sigma2))

# Precompute kernels
K = rbf_kernel(x)
L = rbf_kernel(y)

# Center kernels
Kc = K - K.mean(axis=0) - K.mean(axis=1)[:, None] + K.mean()
Lc = L - L.mean(axis=0) - L.mean(axis=1)[:, None] + L.mean()

# HSIC statistic
denom = (n - 1)**2
observed = np.sum(Kc * Lc) / denom

# Permutation test
rng = np.random.default_rng(42)
permutations = 1999
exceedances = 0

for _ in range(permutations):
    idx = rng.permutation(n)
    perm_stat = np.sum(Kc * Lc[np.ix_(idx, idx)]) / denom
    exceedances += perm_stat >= observed

p_value = (exceedances + 1) / (permutations + 1)

# Results
print("Hilbert-Schmidt Independence Criterion (HSIC) Test")
print("-" * 49)
print(f"Observations          : {n}")
print(f"HSIC statistic        : {observed:.8f}")
print(f"Permutations          : {permutations}")
print(f"P-value               : {p_value:.6f}")
print(f"Independence rejected : {p_value < 0.05}")

Hilbert-Schmidt Independence Criterion (HSIC) Test
-------------------------------------------------
Observations          : 1506
HSIC statistic        : 0.00141492
Permutations          : 1999
P-value               : 0.000500
Independence rejected : True

#Brock–Dechert–Scheinkman (BDS) Test

from statsmodels.tsa.stattools import bds

# Calculate log returns
prices = df["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

# BDS Test
def bds_test(x, max_dim=5, epsilon=None):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < 20:
        raise ValueError("At least 20 observations are required.")

    if epsilon is None:
        epsilon = 1.5 * np.std(x, ddof=1)

    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")

    # Apply BDS test
    statistic, p_value = bds(        x,        max_dim=max_dim,        epsilon=epsilon,        distance=2    )

    results = pd.DataFrame({        "dimension": np.arange(2, max_dim + 1),        "test_statistic": statistic,        "p_value": p_value    })

    results["iid_rejected"] = results["p_value"] < 0.05

    return results

results = bds_test(returns, max_dim=5)

print("Brock-Dechert-Scheinkman (BDS) Test")
print("-" * 55)
print(results.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

Brock-Dechert-Scheinkman (BDS) Test
-------------------------------------------------------
 dimension  test_statistic  p_value  iid_rejected
         2       10.939623 0.000000          True
         3       14.255698 0.000000          True
         4       16.075955 0.000000          True
         5       17.368964 0.000000          True
