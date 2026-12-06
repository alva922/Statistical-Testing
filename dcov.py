#dCov: Distance Covariance Statistic
# ============================================================
# Distance Covariance Tests for Multivariate Independence
# S&P 500 Returns vs VIX Changes
# ============================================================
#
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from scipy.spatial.distance import cdist

# ============================================================
# 1. Configuration
# ============================================================

TICKERS = ["^GSPC", "^VIX"]
START_DATE = "2015-01-01"
END_DATE = None

PERMUTATIONS = 1999
ALPHA = 0.05
RANDOM_STATE = 42

MAX_LAGS = 20

# ============================================================
# 2. Download financial data
# ============================================================

def download_data():

    print("\nDownloading financial data...")

    data = yf.download(        TICKERS,        start=START_DATE,        end=END_DATE,        auto_adjust=True,        progress=False    )

    if data.empty:
        raise ValueError("No data downloaded.")

    prices = data["Close"].copy()

    prices.columns = TICKERS
    prices = prices.dropna()

    print(f"Observations: {len(prices)}")
    print(f"Start: {prices.index.min().date()}")
    print(f"End:   {prices.index.max().date()}")

    return prices

# ============================================================
# 3. Calculate returns and transformations
# ============================================================

def prepare_data(prices):

    df = pd.DataFrame(index=prices.index)

    df["SP500_Return"] = np.log(        prices["^GSPC"]    ).diff()

    df["VIX_Change"] = np.log(        prices["^VIX"]    ).diff()

    df = df.replace(        [np.inf, -np.inf],        np.nan    ).dropna()

    return df

# ============================================================
# 4. Construct lagged multivariate observations
# ============================================================

def create_lagged_matrix(data, lags=5):

    data = np.asarray(data, dtype=float)

    if data.ndim == 1:
        data = data.reshape(-1, 1)

    n, p = data.shape

    if lags < 1 or lags >= n:
        raise ValueError("Invalid number of lags.")

    return np.column_stack([
        data[lags - lag - 1:n - lag - 1]
        for lag in range(lags)    ])

# ============================================================
# 5. Pairwise Euclidean distance matrix
# ============================================================

def distance_matrix(x):

    x = np.asarray(x, dtype=float)

    if x.ndim == 1:
        x = x.reshape(-1, 1)

    return cdist(
        x,        x,        metric="euclidean"    )

# ============================================================
# 6. Double-center distance matrix
# ============================================================

def double_center(d):

    return (
        d        - d.mean(axis=0, keepdims=True)        - d.mean(axis=1, keepdims=True)        + d.mean()    )

# ============================================================
# 7. Distance covariance
# ============================================================

def distance_covariance_squared(x, y, centered_x=None):

    n = len(x)

    if centered_x is None:
        centered_x = double_center(            distance_matrix(x)        )

    centered_y = double_center(        distance_matrix(y)    )

    return max(
        float(np.sum(centered_x * centered_y) / n**2),
        0.0    )

# ============================================================
# 8. Distance correlation
# ============================================================

def calculate_distance_correlation(x, y):

    a = double_center(distance_matrix(x))
    b = double_center(distance_matrix(y))

    dcov2 = np.sum(a * b) / len(x)**2
    dvar_x = np.sum(a * a) / len(x)**2
    dvar_y = np.sum(b * b) / len(x)**2

    denominator = np.sqrt(dvar_x * dvar_y)

    if denominator <= 1e-15:
        return np.nan

    return np.sqrt(        max(dcov2, 0.0) / denominator    )

# ============================================================
# 9. Distance covariance independence test
# ============================================================

def distance_covariance_test(
    x,
    y,
    permutations=1999,
    alpha=0.05,
    method="permutation",
    random_state=42
):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim == 1:
        x = x.reshape(-1, 1)

    if y.ndim == 1:
        y = y.reshape(-1, 1)

    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("Inputs must be vectors or matrices.")

    if len(x) != len(y):
        raise ValueError("X and Y must have equal observations.")

    if len(x) < 4:
        raise ValueError("At least four observations are required.")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Inputs contain missing or infinite values.")

    if permutations < 1:
        raise ValueError("Permutations must be positive.")

    if method not in ["permutation", "circular"]:
        raise ValueError("Invalid testing method.")

    n = len(x)
    rng = np.random.default_rng(random_state)

    # Distance matrices
    a = double_center(distance_matrix(x))
    dy = distance_matrix(y)

    # Observed statistic
    b = double_center(dy)

    observed = np.sum(a * b) / n**2

    # Null distribution
    null = np.empty(permutations)

    for i in range(permutations):

        if method == "permutation":
            idx = rng.permutation(n)

        else:
            # Include zero shift for the full circular orbit
            shift = rng.integers(0, n)
            idx = np.roll(np.arange(n), shift)

        bp = double_center(            dy[np.ix_(idx, idx)]        )

        null[i] = np.sum(a * bp) / n**2

    # Monte Carlo p-value
    p_value = (        1 + np.sum(null >= observed)    ) / (permutations + 1)

    critical_value = np.quantile(        null,        1 - alpha    )

    # Distance correlation
    dvar_x = np.sum(a * a) / n**2
    dvar_y = np.sum(b * b) / n**2

    denominator = np.sqrt(dvar_x * dvar_y)

    dcor = (
        np.sqrt(max(observed, 0) / denominator)
        if denominator > 1e-15 else np.nan    )

    return {        "observations": n,        "method": method,        "distance_covariance_squared": observed,        "distance_correlation": dcor,        "permutations": permutations,        "alpha": alpha,        "critical_value": critical_value,        "p_value": p_value,        "reject_h0": p_value < alpha,        "null_distribution": null    }

# ============================================================
# 10. Run tests for different multivariate dimensions
# ============================================================

def run_analysis(df):

    results = []

    for lags in [1, 5, 10, 20]:

        print(f"\nTesting lag dimension: {lags}")

        x = create_lagged_matrix(            df["SP500_Return"].values,            lags=lags        )

        y = create_lagged_matrix(            df["VIX_Change"].values,            lags=lags        )

        # Align the observations
        n = min(len(x), len(y))
        x = x[:n]
        y = y[:n]

        for method in ["permutation", "circular"]:

            result = distance_covariance_test(
                x,                y,                permutations=PERMUTATIONS,                alpha=ALPHA,                method=method,                random_state=RANDOM_STATE            )

            print(
                f"{method:12s} | "
                f"dCor={result['distance_correlation']:.6f} | "
                f"p={result['p_value']:.6f} | "                f"Reject H0={result['reject_h0']}"            )

            results.append({
                "Lags": lags,                "Method": method,                "Observations": n,                "Distance Covariance": result[                    "distance_covariance_squared"                ],
                "Distance Correlation": result[
                    "distance_correlation"
                ],                "Critical Value": result["critical_value"],                "P-value": result["p_value"],                "Reject H0": result["reject_h0"]            })

    return pd.DataFrame(results)

# ============================================================
# 11. Plot null distribution
# ============================================================

def plot_null_distribution(result):

    null = result["null_distribution"]
    observed = result["distance_covariance_squared"]

    plt.figure(figsize=(10, 5))

    plt.hist(        null,        bins=50,        density=True,        alpha=0.75    )

    plt.axvline(        observed,        linestyle="--",        linewidth=2,        label="Observed statistic"    )

    plt.axvline(        result["critical_value"],        linestyle=":",        linewidth=2,        label="Critical value"    )

    plt.xlabel("Distance Covariance Squared")
    plt.ylabel("Density")
    plt.title(        f"Distance Covariance Test ({result['method']})"    )

    plt.legend()
    plt.tight_layout()
    plt.show()

# ============================================================
# 12. Plot distance correlations
# ============================================================

def plot_results(results):

    pivot = results.pivot(        index="Lags",        columns="Method",        values="Distance Correlation"    )

    ax = pivot.plot(        kind="bar",        figsize=(10, 5),        width=0.8    )

    ax.set_xlabel("Number of Lags")
    ax.set_ylabel("Distance Correlation")
    ax.set_title(        "Distance Correlation Across Lag Dimensions"    )

    ax.legend(title="Test Method")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

# ============================================================
# 13. Main execution
# ============================================================

if __name__ == "__main__":

    # Download
    prices = download_data()

    # Preprocess
    df = prepare_data(prices)

    print("\nPrepared Data")
    print("=" * 65)
    print(df.describe())

    # Run multivariate tests
    results = run_analysis(df)

    # Display summary
    print("\nDistance Covariance Test Summary")
    print("=" * 100)
    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.8f}"
        )
    )

    # Plot results
    plot_results(results)

    # Detailed example: 5-dimensional lagged vectors
    x = create_lagged_matrix(        df["SP500_Return"].values,
        lags=5
    )

    y = create_lagged_matrix(
        df["VIX_Change"].values,        lags=5    )

    detailed_result = distance_covariance_test(        x,        y,        permutations=PERMUTATIONS,        alpha=ALPHA,        method="permutation",        random_state=RANDOM_STATE    )

    plot_null_distribution(detailed_result)

    # Save results
    results.to_csv(        "distance_covariance_results.csv",        index=False    )

    print("\nAnalysis completed.")
    print("Results saved to distance_covariance_results.csv")
