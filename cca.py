#Canonical Correlation Analysis (CCA)
#
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from scipy.stats import chi2

# ============================================================
# 1. Download financial data
# ============================================================

tickers = ["^GSPC", "^VIX"]

prices = yf.download(    tickers,    start="2015-01-01",    auto_adjust=True,    progress=False)["Close"]

prices = prices.dropna()

returns = np.log(prices / prices.shift(1)).dropna()

x = returns["^GSPC"].to_numpy()
y = returns["^VIX"].to_numpy()

print(f"Observations: {len(x)}")

# ============================================================
# 2. Construct lagged time-series blocks
# ============================================================

def create_lagged_blocks(x, y, n_lags=5):
    """
    Construct two aligned blocks of current and past observations.

    X_t = [x_t, x_(t-1), ..., x_(t-p+1)]
    Y_t = [y_t, y_(t-1), ..., y_(t-p+1)]
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) != len(y):
        raise ValueError("Series must have equal lengths.")

    if n_lags < 1 or n_lags >= len(x):
        raise ValueError("Invalid number of lags.")

    X = np.column_stack([
        x[n_lags - 1 - lag:len(x) - lag]
        for lag in range(n_lags)
    ])

    Y = np.column_stack([
        y[n_lags - 1 - lag:len(y) - lag]
        for lag in range(n_lags)
    ])

    return X, Y

# ============================================================
# 3. Calculate canonical correlations
# ============================================================

def canonical_correlations(X, Y, ridge=1e-10):
    """
    Calculate canonical correlations using covariance whitening
    and singular value decomposition.
    """

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)

    n = len(X)

    Sxx = X.T @ X / (n - 1)
    Syy = Y.T @ Y / (n - 1)
    Sxy = X.T @ Y / (n - 1)

    def inverse_sqrt(matrix):
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)

        eigenvalues = np.maximum(eigenvalues, ridge)

        return (
            eigenvectors
            @ np.diag(1 / np.sqrt(eigenvalues))
            @ eigenvectors.T        )

    Wx = inverse_sqrt(Sxx)
    Wy = inverse_sqrt(Syy)

    matrix = Wx @ Sxy @ Wy

    correlations = np.linalg.svd(        matrix,        compute_uv=False    )

    return np.clip(correlations, 0, 1 - 1e-12)

# ============================================================
# 4. Calculate canonical correlation test statistics
# ============================================================

def cca_test_statistics(X, Y):
    """
    Calculate four classical canonical correlation statistics.
    """

    correlations = canonical_correlations(X, Y)

    squared = correlations ** 2

    wilks = np.prod(1 - squared)

    pillai = np.sum(squared)

    hotelling = np.sum(        squared / (1 - squared)    )

    roy = np.max(squared)

    return {        "Canonical correlations": correlations,        "Wilks Lambda": wilks,        "Pillai Trace": pillai,        "Hotelling-Lawley Trace": hotelling,        "Roy Largest Root": roy    }

# ============================================================
# 5. Bartlett's approximate Wilks test
# ============================================================

def bartlett_wilks_test(X, Y):
    """
    Classical Bartlett chi-square approximation.

    This assumes independent observational rows and is
    reported as a conventional reference, not valid
    time-series inference for overlapping lag blocks.
    """

    n, p = X.shape
    q = Y.shape[1]

    result = cca_test_statistics(X, Y)

    wilks = result["Wilks Lambda"]

    factor = n - 1 - (p + q + 1) / 2

    statistic = -factor * np.log(max(wilks, 1e-300))

    df = p * q

    p_value = chi2.sf(statistic, df)

    return {        "Chi-square": statistic,        "Degrees of freedom": df,        "P-value": p_value,        "Wilks Lambda": wilks,        "Reject H0": p_value < 0.05    }

# ============================================================
# 6. Circular-shift permutation tests
# ============================================================

def cca_circular_shift_test(
    x,
    y,
    n_lags=5,
    n_permutations=1999,
    seed=42
):
    """
    Test canonical dependence using circular shifts of Y.

    The individual time-series ordering is retained.
    Shifts near zero are excluded to reduce overlap
    with the original alignment.

    Empirical p-values are calculated for all four
    canonical correlation statistics.
    """

    rng = np.random.default_rng(seed)

    X, Y = create_lagged_blocks(x, y, n_lags)

    observed = cca_test_statistics(X, Y)

    names = [        "Wilks Lambda",        "Pillai Trace",      "Hotelling-Lawley Trace",        "Roy Largest Root"    ]

    null = {
        name: np.empty(n_permutations)
        for name in names
    }

    n = len(y)

    valid_shifts = np.arange(        n_lags,        n - n_lags    )

    for i in range(n_permutations):

        shift = rng.choice(valid_shifts)

        shifted_y = np.roll(y, shift)

        _, Y_perm = create_lagged_blocks(            x, shifted_y, n_lags        )

        permuted = cca_test_statistics(            X, Y_perm        )

        for name in names:
            null[name][i] = permuted[name]

    # Wilks: smaller values indicate stronger association.
    # Other statistics: larger values indicate stronger association.

    p_values = {}

    for name in names:

        if name == "Wilks Lambda":
            extreme = null[name] <= observed[name]
        else:
            extreme = null[name] >= observed[name]

        p_values[name] = (            1 + np.sum(extreme)        ) / (n_permutations + 1)
    return observed, p_values, null

# ============================================================
# 7. Run canonical correlation analysis
# ============================================================

n_lags = 5

X, Y = create_lagged_blocks(
    x, y, n_lags=n_lags
)

observed, p_values, null = cca_circular_shift_test(    x,    y,    n_lags=n_lags,    n_permutations=1999)

# ============================================================
# 8. Display canonical correlations
# ============================================================

print("\nCanonical Correlations")
print("=" * 60)

for i, value in enumerate(
    observed["Canonical correlations"], 1
):
    print(f"Canonical correlation {i}: {value:.6f}")

# ============================================================
# 9. Display four CCA test statistics
# ============================================================

print("\nCanonical Correlation-Based Tests")
print("=" * 75)

for name in [
    "Wilks Lambda",
    "Pillai Trace",
    "Hotelling-Lawley Trace",
    "Roy Largest Root"
]:
    print(f"{name:<30}: {observed[name]:.8f}")

    print(        f"{'Circular-shift p-value':<30}: "        f"{p_values[name]:.8f}"    )

    print(        f"{'Reject H0':<30}: "        f"{p_values[name] < 0.05}"    )

    print("-" * 75)

# ============================================================
# 10. Bartlett Wilks chi-square reference test
# ============================================================

bartlett = bartlett_wilks_test(X, Y)

print("\nBartlett's Wilks Chi-square Test")
print("=" * 60)

for key, value in bartlett.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:<25}: {value:.8f}")
    else:
        print(f"{key:<25}: {value}")

# ============================================================
# 11. Canonical correlations visualization
# ============================================================

correlations = observed["Canonical correlations"]

plt.figure(figsize=(10, 5))

plt.bar(    np.arange(1, len(correlations) + 1),    correlations,    width=0.6,    alpha=0.8)

plt.xlabel("Canonical Component")
plt.ylabel("Canonical Correlation")
plt.title("Canonical Correlations: S&P 500 vs VIX")

plt.xticks(    np.arange(1, len(correlations) + 1))

plt.grid(axis="y", alpha=0.25)
plt.tight_layout()
plt.show()

# ============================================================
# 12. Permutation null distributions
# ============================================================

fig, axes = plt.subplots(    2, 2,    figsize=(13, 9))

names = [    "Wilks Lambda",    "Pillai Trace",    "Hotelling-Lawley Trace",    "Roy Largest Root"]

for ax, name in zip(axes.flat, names):

    values = null[name]
    observed_value = observed[name]

    ax.hist(        values,        bins=40,        alpha=0.75    )

    ax.axvline(        observed_value,        linestyle="--",        linewidth=2,        label="Observed statistic"    )

    ax.set_title(        f"{name}\nPermutation p-value: "        f"{p_values[name]:.4f}"    )

    ax.set_xlabel("Test statistic")
    ax.set_ylabel("Frequency")
    ax.legend()

plt.suptitle(    "Circular-Shift Permutation Tests",    fontsize=14)

plt.tight_layout()
plt.show()
