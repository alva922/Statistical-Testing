#Conditional Calibration Tests

prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()
y = (returns * 100).to_numpy()

# Expanding-window one-step-ahead GARCH forecasts
initial_train = 1000
pit = []

for t in range(initial_train, len(y)):
    model = arch_model(        y[:t],        mean="Constant",        vol="GARCH",        p=1,        q=1,        dist="normal"    )
    fitted = model.fit(disp="off")
    forecast = fitted.forecast(horizon=1, reindex=False)

    mu = forecast.mean.iloc[-1, 0]
    variance = forecast.variance.iloc[-1, 0]
    sigma = np.sqrt(variance)

    pit.append(norm.cdf((y[t] - mu) / sigma))

pit = np.asarray(pit)
actual = y[initial_train:]

# Construct instruments using information available at t-1
lagged_return = actual * 0
lagged_return[1:] = y[initial_train:-1]

lagged_pit = np.full(len(pit), 0.5)
lagged_pit[1:] = pit[:-1]

instruments = pd.DataFrame({    "Constant": 1.0,    "Lagged return": lagged_return,    "Lagged absolute return": np.abs(lagged_return),    "Lagged squared return": lagged_return ** 2,    "Lagged PIT": lagged_pit,    "Lagged return sign": np.sign(lagged_return)})

# Standardize non-constant instruments
for col in instruments.columns[1:]:
    sd = instruments[col].std()
    if sd > 0:
        instruments[col] = (            instruments[col] - instruments[col].mean()        ) / sd

Z = instruments.to_numpy()
thresholds = [0.10, 0.25, 0.50, 0.75, 0.90]

def hac_wald_test(moment_matrix, lags=5):
    """HAC Wald test of zero unconditional mean moments."""
    n, k = moment_matrix.shape
    moments = moment_matrix - moment_matrix.mean(axis=0)

    # Newey-West long-run covariance
    omega = moments.T @ moments / n

    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        gamma = moments[lag:].T @ moments[:-lag] / n
        omega += weight * (gamma + gamma.T)

    mean_moments = moment_matrix.mean(axis=0)
    statistic = n * mean_moments @ pinv(omega) @ mean_moments
    p_value = chi2.sf(statistic, k)

    return statistic, k, p_value

# Conditional calibration tests
results = []
all_moments = []

for q in thresholds:
    hit_error = (pit <= q).astype(float) - q
    moments = hit_error[:, None] * Z
    all_moments.append(moments)

    statistic, df, p_value = hac_wald_test(moments, lags=5)

    results.append({        "Threshold": q,        "Wald statistic": statistic,        "Degrees of freedom": df,        "p-value": p_value,        "Reject H0": p_value < 0.05    })

# Joint test across all thresholds and instruments
joint_moments = np.column_stack(all_moments)
joint_stat, joint_df, joint_p = hac_wald_test(    joint_moments,    lags=5)

print("Conditional Calibration Tests")
print("=" * 75)
print(f"Observations       : {len(pit)}")
print("Forecast model     : GARCH(1,1) Normal")
print("Forecast horizon   : 1 day")
print(f"Initial training   : {initial_train}")
print("HAC lags           : 5")
print("Significance level : 0.05")
print()
print("H0: Conditional calibration")
print("H1: Conditional calibration restrictions are violated")
print()

print(pd.DataFrame(results).to_string(index=False))

print("\nJoint Conditional Calibration Test")
print("-" * 75)
print(f"Wald statistic : {joint_stat:.6f}")
print(f"Degrees of freedom: {joint_df}")
print(f"p-value        : {joint_p:.8f}")
print(f"Reject H0      : {joint_p < 0.05}")

Conditional Calibration Tests
===========================================================================
Observations       : 507
Forecast model     : GARCH(1,1) Normal
Forecast horizon   : 1 day
Initial training   : 1000
HAC lags           : 5
Significance level : 0.05

H0: Conditional calibration
H1: Conditional calibration restrictions are violated

 Threshold  Wald statistic  Degrees of freedom      p-value  Reject H0
      0.10        7.062846                   6 3.150744e-01      False
      0.25       28.182256                   6 8.681945e-05       True
      0.50        8.161221                   6 2.265283e-01      False
      0.75       26.289767                   6 1.966001e-04       True
      0.90       64.000861                   6 6.899179e-12       True

Joint Conditional Calibration Test
---------------------------------------------------------------------------
Wald statistic : 213.156733
Degrees of freedom: 30
p-value        : 0.00000000
Reject H0      : True
