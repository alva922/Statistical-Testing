#Hong–Li Test
prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

# --------------------------------------------------
# 2. Fit GARCH(1,1) and calculate PITs
# --------------------------------------------------
model = arch_model(    returns * 100,    mean="Constant",    vol="GARCH",    p=1,    q=1,    dist="normal")

fit = model.fit(disp="off")

z = (fit.resid / fit.conditional_volatility).dropna()
pit = norm.cdf(z)
pit = np.clip(pit, 1e-8, 1 - 1e-8)

# --------------------------------------------------
# 3. Quartic kernel and boundary correction
# --------------------------------------------------
def quartic_cdf(x):
    x = np.clip(x, -1, 1)
    return 0.5 + (15 / 16) * (        x - (2 / 3) * x**3 + (1 / 5) * x**5    )

def boundary_kernel(grid, sample, h):
    u = (grid[:, None] - sample[None, :]) / h
    kernel = (15 / 16) * np.maximum(1 - u**2, 0)**2
    kernel[np.abs(u) > 1] = 0

    lower = grid < h
    upper = grid > 1 - h

    denominator = np.ones(len(grid))
    denominator[lower] = 1 - quartic_cdf(-grid[lower] / h)
    denominator[upper] = quartic_cdf(        (1 - grid[upper]) / h    )

    return kernel / (h * denominator[:, None])

# --------------------------------------------------
# 4. Hong-Li-style kernel portmanteau statistic
# --------------------------------------------------
def hong_li_statistic(x, lags=10, grid_size=60):
    x = np.asarray(x, dtype=float)
    n = len(x)

    h = np.std(x, ddof=1) * n**(-1 / 6)
    grid = np.linspace(0, 1, grid_size)

    K = boundary_kernel(grid, x, h)

    lag_results = []
    total = 0.0

    for j in range(1, lags + 1):
        left = K[:, j:]
        right = K[:, :-j]

        g = left @ right.T / (n - j)
        M = np.trapezoid(            np.trapezoid((g - 1)**2, grid, axis=1),            grid        )

        contribution = (n - j) * h * M
        total += contribution

        lag_results.append({            "Lag": j,            "M_statistic": M,            "Contribution": contribution        })

    return total / np.sqrt(lags), pd.DataFrame(lag_results)

# --------------------------------------------------
# 5. Monte Carlo calibration under H0
# --------------------------------------------------
def hong_li_test(x, lags=10, simulations=199,
                 grid_size=60, seed=42):
    x = np.asarray(x, dtype=float)
    n = len(x)

    observed, lag_table = hong_li_statistic(        x, lags=lags, grid_size=grid_size    )

    rng = np.random.default_rng(seed)
    simulated = np.empty(simulations)

    for b in range(simulations):
        null_sample = rng.uniform(0, 1, n)
        simulated[b], _ = hong_li_statistic(            null_sample,            lags=lags,            grid_size=grid_size        )

    p_value = (        1 + np.sum(simulated >= observed)    ) / (simulations + 1)

    critical = np.quantile(simulated, 0.95)

    summary = {        "Observations": n,        "Lags": lags,        "Bandwidth": np.std(x, ddof=1) * n**(-1 / 6),        "Test statistic": observed,        "Critical value (5%)": critical,        "P-value": p_value,        "Reject H0": p_value < 0.05    }

    return summary, lag_table

# --------------------------------------------------
# 6. Run test
# --------------------------------------------------
summary, lag_results = hong_li_test(    pit,    lags=10,    simulations=199,    grid_size=60)

print("Hong-Li Nonparametric Density Test")
print("=" * 52)

for key, value in summary.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:<25}: {value:.6f}")
    else:
        print(f"{key:<25}: {value}")

print("\nLag-Specific Contributions")
print("-" * 52)
print(lag_results.to_string(index=False))

Hong-Li Nonparametric Density Test
====================================================
Observations             : 1507
Lags                     : 10
Bandwidth                : 0.080983
Test statistic           : 40.892956
Critical value (5%)      : 23.785416
P-value                  : 0.005000
Reject H0                : True

Lag-Specific Contributions
----------------------------------------------------
 Lag  M_statistic  Contribution
   1     0.116428     14.199595
   2     0.122772     14.963362
   3     0.098275     11.969773
   4     0.117206     14.265930
   5     0.112277     13.656931
   6     0.095730     11.636451
   7     0.099158     12.045141
   8     0.097074     11.784124
   9     0.099961     12.126458
  10     0.104487     12.667117
