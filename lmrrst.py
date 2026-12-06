#Lo's Modified Rescaled Range (R/S) Test

prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

def lo_modified_rs(series, bandwidths=None, alpha=0.05):
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    if n < 30:
        raise ValueError("At least 30 observations are required.")

    if bandwidths is None:
        bandwidths = [0, 5, 10, 20, int(np.sqrt(n))]

    x = x - np.mean(x)
    cumulative = np.cumsum(x)

    R = np.max(cumulative) - np.min(cumulative)

    # Sample autocovariances, using denominator n
    gamma = np.array([
        np.dot(x[:n - lag], x[lag:]) / n
        for lag in range(max(bandwidths) + 1)
    ])

    results = []

    for q in bandwidths:
        if q < 0 or q >= n:
            continue

        # Bartlett-weighted long-run variance
        weights = 1 - np.arange(1, q + 1) / (q + 1)

        variance = gamma[0] + 2 * np.sum(
            weights * gamma[1:q + 1]
        )

        if variance <= 0:
            continue

        sigma = np.sqrt(variance)

        modified_rs = R / sigma
        statistic = modified_rs / np.sqrt(n)

        # Lo (1991), 5% equal-tail asymptotic interval
        lower = 0.809
        upper = 1.862

        reject = statistic < lower or statistic > upper

        results.append({
            "Bandwidth": q,
            "Long-run SD": sigma,
            "Modified R/S": modified_rs,
            "Test statistic": statistic,
            "Lower critical": lower,
            "Upper critical": upper,
            "Reject H0": reject,
            "Interpretation": (
                "Evidence of long memory"
                if statistic > upper
                else "Below lower critical bound"
                if statistic < lower
                else "Consistent with short memory"
            )
        })

    result = pd.DataFrame(results)

    print("\nLo's Modified Rescaled Range Test")
    print("=" * 90)
    print(f"Observations       : {n}")
    print(f"Significance level : {alpha:.2f}")
    print("H0                 : Short-range dependence")
    print("H1                 : Long-range dependence")
    print(result.to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    ))

    return result

# Run test on GSPC daily log returns
results = lo_modified_rs(returns)

# Plot test statistic against bandwidth
plt.figure(figsize=(10, 5))

plt.plot(
    results["Bandwidth"],
    results["Test statistic"],
    marker="o",
    label="Lo modified R/S"
)

plt.axhline(1.862, linestyle="--", label="Upper 5% critical value")
plt.axhline(0.809, linestyle="--", label="Lower 5% critical value")

plt.xlabel("Bandwidth (q)")
plt.ylabel("Modified R/S test statistic")
plt.title("Lo's Modified R/S Test - GSPC Log Returns")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

Lo's Modified Rescaled Range Test
==========================================================================================
Observations       : 1507
Significance level : 0.05
H0                 : Short-range dependence
H1                 : Long-range dependence
 Bandwidth  Long-run SD  Modified R/S  Test statistic  Lower critical  Upper critical  Reject H0               Interpretation
         0     0.013217     41.023412        1.056757        0.809000        1.862000      False Consistent with short memory
         5     0.011958     45.343122        1.168032        0.809000        1.862000      False Consistent with short memory
        10     0.011783     46.014736        1.185333        0.809000        1.862000      False Consistent with short memory
        20     0.011776     46.041484        1.186022        0.809000        1.862000      False Consistent with short memory
        38     0.011045     49.090606        1.264567        0.809000        1.862000      False Consistent with short memory
