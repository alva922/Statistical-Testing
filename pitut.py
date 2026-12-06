#Probability Integral Transform (PIT) Uniformity Test
prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

# --------------------------------------------------
# 2. Fit GARCH(1,1) with normal innovations
# --------------------------------------------------
model = arch_model(    returns * 100,    mean="Constant",    vol="GARCH",    p=1,    q=1,    dist="normal")

fit = model.fit(disp="off")

# --------------------------------------------------
# 3. Calculate Probability Integral Transforms
# --------------------------------------------------
z = (
    fit.resid / fit.conditional_volatility
).dropna()

pit = norm.cdf(z)
pit = np.clip(pit, 1e-8, 1 - 1e-8)

pit = np.asarray(pit)
n = len(pit)

# --------------------------------------------------
# 4. Kolmogorov-Smirnov test
# --------------------------------------------------
ks = kstest(pit, "uniform")

# --------------------------------------------------
# 5. Cramer-von Mises test
# --------------------------------------------------
cvm = cramervonmises(pit, "uniform")

# --------------------------------------------------
# 6. Anderson-Darling test for uniformity
# --------------------------------------------------
def anderson_darling_uniform(x):
    x = np.sort(np.asarray(x))
    n = len(x)

    i = np.arange(1, n + 1)

    a2 = -n - np.sum(        (2 * i - 1) / n        * (            np.log(x)            + np.log(1 - x[::-1])        )    )

    return a2

ad_stat = anderson_darling_uniform(pit)

# --------------------------------------------------
# 7. Monte Carlo calibration for AD statistic
# --------------------------------------------------
rng = np.random.default_rng(42)
simulations = 4999

ad_null = np.empty(simulations)

for b in range(simulations):
    simulated = rng.uniform(0, 1, n)
    ad_null[b] = anderson_darling_uniform(simulated)

ad_critical = np.quantile(ad_null, 0.95)

ad_pvalue = (    1 + np.sum(ad_null >= ad_stat)) / (simulations + 1)

# --------------------------------------------------
# 8. Display results
# --------------------------------------------------
results = pd.DataFrame({
    "Test": [        "Kolmogorov-Smirnov",        "Cramer-von Mises",        "Anderson-Darling"    ],
    "Statistic": [        ks.statistic,        cvm.statistic,        ad_stat    ],
    "P-value": [        ks.pvalue,        cvm.pvalue,        ad_pvalue    ],
    "Reject H0": [        ks.pvalue < 0.05,        cvm.pvalue < 0.05,        ad_pvalue < 0.05    ]})

print("Probability Integral Transform (PIT) Uniformity Test")
print("=" * 65)
print(f"Observations: {n}")
print(f"GARCH model: GARCH(1,1)")
print(f"Innovation distribution: Normal")
print(f"Significance level: 0.05")

print("\nTest Results")
print("-" * 65)
print(results.to_string(index=False, float_format="%.6f"))

print("\nAnderson-Darling Monte Carlo Critical Value (5%):")
print(f"{ad_critical:.6f}")

# --------------------------------------------------
# 9. PIT histogram
# --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].hist(    pit,    bins=20,    range=(0, 1),    density=True,    alpha=0.7,    edgecolor="black")

axes[0].axhline(    1,    linestyle="--",    linewidth=1.5,    label="Uniform density")

axes[0].set_title("PIT Histogram")
axes[0].set_xlabel("PIT")
axes[0].set_ylabel("Density")
axes[0].legend()
axes[0].grid(alpha=0.2)

# --------------------------------------------------
# 10. Empirical CDF against Uniform CDF
# --------------------------------------------------
pit_sorted = np.sort(pit)
empirical_cdf = np.arange(1, n + 1) / n

axes[1].plot(    pit_sorted,    empirical_cdf,    label="Empirical CDF")

axes[1].plot(    [0, 1],    [0, 1],    linestyle="--",    label="Uniform CDF")

axes[1].set_title("PIT Empirical CDF")
axes[1].set_xlabel("PIT")
axes[1].set_ylabel("Cumulative probability")
axes[1].legend()
axes[1].grid(alpha=0.2)

plt.tight_layout()
plt.show()

Probability Integral Transform (PIT) Uniformity Test
=================================================================
Observations: 1507
GARCH model: GARCH(1,1)
Innovation distribution: Normal
Significance level: 0.05

Test Results
-----------------------------------------------------------------
              Test  Statistic  P-value  Reject H0
Kolmogorov-Smirnov   0.038843 0.020629       True
  Cramer-von Mises   0.733796 0.010541       True
  Anderson-Darling   5.725207 0.001000       True

Anderson-Darling Monte Carlo Critical Value (5%):
2.469910
