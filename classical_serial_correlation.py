#Classical Serial Correlation and Portmanteau Tests

#Durbin–Watson Test

import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson

# Download S&P 500 historical data
data = yf.download("^GSPC", start="2020-01-01",   end="2026-01-01", auto_adjust=True)

# Calculate daily returns
returns = data["Close"].pct_change().dropna()

# Regress today's returns on yesterday's returns
X = sm.add_constant(returns.shift(1).dropna())
y = returns.loc[X.index]

model = sm.OLS(y, X).fit()

# Durbin-Watson test
dw = durbin_watson(model.resid)

print(f"Durbin-Watson statistic: {dw:.4f}")

Durbin-Watson statistic: 1.9658


#Breusch–Godfrey LM Test

from statsmodels.stats.diagnostic import acorr_breusch_godfrey
# Breusch-Godfrey LM test (up to 5 lags)
lm_stat, lm_pvalue, f_stat, f_pvalue = (    acorr_breusch_godfrey(model, nlags=5))

print(f"LM statistic: {lm_stat:.4f}")
print(f"LM p-value:   {lm_pvalue:.4f}")
print(f"F-statistic:  {f_stat:.4f}")
print(f"F p-value:    {f_pvalue:.4f}")

LM statistic: 31.0529
LM p-value:   0.0000
F-statistic:  6.3119
F p-value:    0.0000

#Durbin's h-Test

from scipy.stats import norm

# Durbin's h-test
n = len(model.resid)
rho = 1 - durbin_watson(model.resid) / 2
var_beta = model.cov_params().iloc[1, 1]

h = rho * np.sqrt(n / (1 - n * var_beta))
p_value = 2 * (1 - norm.cdf(abs(h)))

print(f"Durbin's h statistic: {h:.4f}")
print(f"P-value:             {p_value:.4f}")

Durbin's h statistic: 3.9360
P-value:             0.0001

#Box–Pierce Test

from statsmodels.stats.diagnostic import acorr_ljungbox

# Box-Pierce test (up to 5 lags)
result = acorr_ljungbox(    model.resid,    lags=[5],    boxpierce=True,    model_df=1,    return_df=True)

# Extract Box-Pierce results
bp_stat = result["bp_stat"].iloc[0]
bp_pvalue = result["bp_pvalue"].iloc[0]

print(f"Box-Pierce statistic: {bp_stat:.4f}")
print(f"Box-Pierce p-value:   {bp_pvalue:.6f}")

Box-Pierce statistic: 27.4344
Box-Pierce p-value:   0.000016

#Ljung–Box Test

# Ljung-Box test (up to 5 lags)
result = acorr_ljungbox(
    model.resid,
    lags=[5],
    model_df=1,
    return_df=True
)

# Extract Ljung-Box results
lb_stat = result["lb_stat"].iloc[0]
lb_pvalue = result["lb_pvalue"].iloc[0]

print(f"Ljung-Box statistic: {lb_stat:.4f}")
print(f"Ljung-Box p-value:   {lb_pvalue:.6f}")

Ljung-Box statistic: 27.5247
Ljung-Box p-value:   0.000016

#Monti Test

# Monti test (up to 5 lags)
n = len(residuals)
lags = 5

pacf_values = pacf(residuals, nlags=lags, method="ywm")

monti_stat = n * (n + 2) * sum(
    pacf_values[k] ** 2 / (n - k)
    for k in range(1, lags + 1)
)

# Adjust degrees of freedom for one lagged regressor
df = lags - 1
p_value = chi2.sf(monti_stat, df)

print(f"Monti statistic: {monti_stat:.4f}")
print(f"Monti p-value:   {p_value:.6f}")

Monti statistic: 31.3588
Monti p-value:   0.000003

# Godfrey Portmanteau Test

from statsmodels.stats.diagnostic import acorr_breusch_godfrey

lm_stat, lm_pvalue, f_stat, f_pvalue = acorr_breusch_godfrey(
    model, nlags=5
)

print(f"Godfrey LM statistic: {lm_stat:.4f}")
print(f"Godfrey LM p-value:   {lm_pvalue:.6f}")
print(f"F-statistic:          {f_stat:.4f}")
print(f"F-test p-value:       {f_pvalue:.6f}")

Godfrey LM statistic: 31.0529
Godfrey LM p-value:   0.000009
F-statistic:          6.3119
F-test p-value:       0.000008

#Von Neumann Ratio Test

import yfinance as yf
import numpy as np
from scipy.stats import norm

data = yf.download(    "^GSPC", start="2020-01-01",    end="2026-01-01", auto_adjust=True)

returns = data["Close"].squeeze().pct_change().dropna()

n = len(returns)

# Von Neumann ratio
numerator = np.sum(np.diff(returns) ** 2)
denominator = np.sum((returns - returns.mean()) ** 2)

vn_stat = numerator / denominator

# Approximate normal test under the null
expected = 2
variance = 4 * (n - 2) / ((n - 1) * (n + 1))

z_stat = (vn_stat - expected) / np.sqrt(variance)
p_value = 2 * norm.sf(abs(z_stat))

print(f"Von Neumann ratio: {vn_stat:.4f}")
print(f"Z-statistic:       {z_stat:.4f}")
print(f"p-value:           {p_value:.6f}")

Von Neumann ratio: 2.3444
Z-statistic:       6.6887
p-value:           0.000000

#Modified Von Neumann Ratio Test

import yfinance as yf
import numpy as np
from scipy.stats import rankdata, norm

data = yf.download(    "^GSPC", start="2020-01-01",    end="2026-01-01", auto_adjust=True)

returns = data["Close"].squeeze().pct_change().dropna()

# Rank the observations
ranks = rankdata(returns)
n = len(ranks)

# Bartels rank von Neumann ratio
numerator = np.sum(np.diff(ranks) ** 2)
denominator = np.sum((ranks - ranks.mean()) ** 2)

rvn = numerator / denominator

# Asymptotic variance
variance = (    4 * (n - 2) * (5 * n**2 - 2 * n - 9)    / (5 * n * (n + 1) * (n - 1)**2))

# Standardized test statistic
z_stat = (rvn - 2) / np.sqrt(variance)
p_value = 2 * norm.sf(abs(z_stat))

print(f"Modified Von Neumann ratio: {rvn:.4f}")
print(f"Z-statistic:                {z_stat:.4f}")
print(f"p-value:                    {p_value:.6e}")

Modified Von Neumann ratio: 2.0783
Z-statistic:                1.5200
p-value:                    1.285228e-01

#Weighted Ljung–Box Test

import yfinance as yf
import numpy as np
from scipy.stats import gamma
from statsmodels.tsa.stattools import acf

data = yf.download(    "^GSPC", start="2020-01-01",    end="2026-01-01", auto_adjust=True)

returns = data["Close"].squeeze().pct_change().dropna()
x = returns.to_numpy()

n = len(x)
m = 5
pq = 0  # No ARMA parameters estimated

# Sample autocorrelations
rho = acf(x, nlags=m, fft=False, adjusted=False)

# Weighted Ljung-Box statistic
weights = np.array([(m - k + 1) / m for k in range(1, m + 1)])

weighted_stat = n * (n + 2) * np.sum(    weights * rho[1:m + 1] ** 2    / (n - np.arange(1, m + 1)))

# Gamma approximation parameters
shape = (    0.75 * m * (m + 1) ** 2    / (2 * m**2 + 3 * m + 1 - 6 * m * pq))

scale = (    (2 / 3) * (2 * m**2 + 3 * m + 1 - 6 * m * pq)    / (m * (m + 1)))

p_value = gamma.sf(weighted_stat, a=shape, scale=scale)

print(f"Weighted Ljung-Box statistic: {weighted_stat:.4f}")
print(f"Gamma shape:                 {shape:.4f}")
print(f"Gamma scale:                 {scale:.4f}")
print(f"p-value:                     {p_value:.6e}")

Weighted Ljung-Box statistic: 71.0757
Gamma shape:                 2.0455
Gamma scale:                 1.4667
p-value:                     5.204911e-20

#Mahdi–McLeod Generalized Variance Portmanteau Test

import yfinance as yf
import numpy as np

tickers = ["SPY", "QQQ", "IWM", "GLD"]

data = yf.download(
    tickers,
    start="2020-01-01",
    end="2026-01-01",
    auto_adjust=True
)["Close"]

returns = data.pct_change().dropna()
Y = returns.to_numpy(dtype=float)

def mahdi_mcleod_stat(Y, m):
    Y = Y - Y.mean(axis=0)
    n, k = Y.shape

    gamma0 = Y.T @ Y / n
    L = np.linalg.cholesky(np.linalg.inv(gamma0))

    # Standardized multivariate autocorrelation matrices
    R = [np.eye(k)]

    for h in range(1, m + 1):
        gamma_h = Y[h:].T @ Y[:-h] / n
        R.append(L.T @ gamma_h @ L)

    # Construct block Toeplitz matrix
    T = np.empty(((m + 1) * k, (m + 1) * k))

    for i in range(m + 1):
        for j in range(m + 1):
            block = R[i - j] if i >= j else R[j - i].T
            T[i*k:(i+1)*k, j*k:(j+1)*k] = block

    sign, logdet = np.linalg.slogdet(T)

    if sign <= 0:
        raise ValueError("Block Toeplitz matrix is not positive definite.")

    return -n * logdet

# Observed statistic
n, k = Y.shape
lags = 5
observed = mahdi_mcleod_stat(Y, lags)

# Monte Carlo significance test
B = 1999
rng = np.random.default_rng(42)
simulated = np.empty(B)

for b in range(B):
    indices = rng.integers(0, n, size=n)
    Y_boot = Y[indices]
    simulated[b] = mahdi_mcleod_stat(Y_boot, lags)

p_value = (1 + np.sum(simulated >= observed)) / (B + 1)

print(f"Mahdi-McLeod statistic: {observed:.4f}")
print(f"Number of lags:        {lags}")
print(f"Monte Carlo samples:   {B}")
print(f"Monte Carlo p-value:   {p_value:.6f}")

Mahdi-McLeod statistic: 553.9554
Number of lags:        5
Monte Carlo samples:   1999
Monte Carlo p-value:   0.000500

# Automatic Portmanteau Test

import yfinance as yf
import numpy as np
from scipy.stats import chi2

data = yf.download(    "^GSPC", start="2020-01-01",    end="2026-01-01", auto_adjust=True)

returns = data["Close"].squeeze().pct_change().dropna()
x = returns.to_numpy(dtype=float)

# Center returns
x = x - x.mean()
n = len(x)

# Maximum candidate lag
d = round(np.sqrt(n))
q = 2.4

gamma0 = np.mean(x**2)
rho = np.empty(d)
tau = np.empty(d)

# Generalized autocorrelations
for j in range(1, d + 1):
    x1 = x[j:]
    x0 = x[:-j]

    gamma_j = np.mean(x1 * x0)
    rho[j - 1] = gamma_j / gamma0

    # Heteroskedasticity-robust variance estimate
    tau[j - 1] = np.mean(x1**2 * x0**2) / gamma0**2

if np.any(tau <= 0):
    raise ValueError("Non-positive autocorrelation variance estimate.")

rho_generalized = rho / np.sqrt(tau)

# Select penalty: BIC-type or AIC-type
threshold = np.sqrt(q * np.log(n))
max_corr = np.sqrt(n) * np.max(np.abs(rho_generalized))

if max_corr <= threshold:
    penalty_type = "BIC"
    penalty = np.arange(1, d + 1) * np.log(n)
else:
    penalty_type = "AIC"
    penalty = 2 * np.arange(1, d + 1)

# Penalized cumulative portmanteau statistics
q_star = n * np.cumsum(rho_generalized**2)
criterion = q_star - penalty

# Automatically selected lag
selected_lag = np.argmax(criterion) + 1
aq_stat = q_star[selected_lag - 1]

# Asymptotic chi-square distribution with one degree of freedom
p_value = chi2.sf(aq_stat, df=1)

print(f"Automatic Portmanteau statistic: {aq_stat:.4f}")
print(f"Selected lag:                   {selected_lag}")
print(f"Maximum candidate lag:           {d}")
print(f"Penalty criterion:               {penalty_type}")
print(f"p-value:                         {p_value:.6e}")

Automatic Portmanteau statistic: 5.3522
Selected lag:                   1
Maximum candidate lag:           39
Penalty criterion:               BIC
p-value:                         2.069671e-02

# Seasonal Portmanteau Test

import yfinance as yf
import numpy as np
from scipy.stats import chi2
from statsmodels.tsa.stattools import acf

# Download S&P 500 data
data = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True)

returns = data["Close"].squeeze().pct_change().dropna()
x = returns.to_numpy(dtype=float)

# Seasonal Portmanteau Test
n = len(x)
s = 5  # Seasonal period: 5 trading days
m = 5  # Number of seasonal lags

# Seasonal lags: 5, 10, 15, 20, 25
seasonal_lags = s * np.arange(1, m + 1)

# Calculate autocorrelations
rho = acf(x, nlags=int(seasonal_lags[-1]), fft=False)

# Seasonal Ljung-Box statistic
Q = n * (n + 2) * np.sum(
    rho[seasonal_lags] ** 2 / (n - seasonal_lags)
)

# Asymptotic chi-square distribution
df = m
p_value = chi2.sf(Q, df)

print("Seasonal Portmanteau Test")
print(f"Seasonal period: {s}")
print(f"Seasonal lags: {seasonal_lags.tolist()}")
print(f"Test statistic: {Q:.4f}")
print(f"Degrees of freedom: {df}")
print(f"P-value: {p_value:.8f}")

Seasonal Portmanteau Test
Seasonal period: 5
Seasonal lags: [5, 10, 15, 20, 25]
Test statistic: 26.8160
Degrees of freedom: 5
P-value: 0.00006195

# Robust Portmanteau Test

import yfinance as yf
import numpy as np
from scipy.stats import chi2

# Download S&P 500 data
data = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True)

returns = data["Close"].squeeze().pct_change().dropna()
x = returns.to_numpy(dtype=float)
x = x - x.mean()

n = len(x)
d = round(np.sqrt(n))
q = 2.4

# Robustified autocorrelations
gamma0 = np.mean(x**2)
rho = np.empty(d)
tau = np.empty(d)

for j in range(1, d + 1):
    x1 = x[j:]
    x0 = x[:-j]

    gamma_j = np.mean(x1 * x0)
    rho[j - 1] = gamma_j / gamma0

    tau[j - 1] = np.mean(x1**2 * x0**2) / gamma0**2

if np.any(tau <= 0):
    raise ValueError("Non-positive variance estimate.")

rho_robust = rho / np.sqrt(tau)

# Automatic lag selection
threshold = np.sqrt(q * np.log(n))
max_corr = np.sqrt(n) * np.max(np.abs(rho_robust))

if max_corr <= threshold:
    penalty_name = "BIC"
    penalty = np.arange(1, d + 1) * np.log(n)
else:
    penalty_name = "AIC"
    penalty = 2 * np.arange(1, d + 1)

# Portmanteau statistic
q_values = n * np.cumsum(rho_robust**2)
criterion = q_values - penalty

selected_lag = np.argmax(criterion) + 1
statistic = q_values[selected_lag - 1]

# Asymptotic chi-square distribution
p_value = chi2.sf(statistic, df=1)

print("Robust Automatic Portmanteau Test")
print(f"Test statistic: {statistic:.4f}")
print(f"Selected lag:   {selected_lag}")
print(f"Maximum lag:    {d}")
print(f"Penalty:        {penalty_name}")
print(f"P-value:        {p_value:.8f}")

Robust Automatic Portmanteau Test
Test statistic: 5.3522
Selected lag:   1
Maximum lag:    39
Penalty:        BIC
P-value:        0.02069671

#Mixed Portmanteau Test

import yfinance as yf
import numpy as np
import statsmodels.api as sm

# Download S&P 500 data
data = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True)

returns = data["Close"].squeeze().pct_change().dropna()

# Fit an AR(1) model
model = sm.tsa.ARIMA(returns, order=(1, 0, 0)).fit()
resid = np.asarray(model.resid, dtype=float)
resid = resid - resid.mean()

# Mixed portmanteau statistic
def mixed_portmanteau(x, m=5):
    n = len(x)

    # Center residuals and squared residuals
    z = np.column_stack([
        x - np.mean(x),
        x**2 - np.mean(x**2)    ])

    # Standardize both series
    z = z / np.sqrt(np.mean(z**2, axis=0))

    def cross_corr(a, b, lag):
        if lag >= 0:
            u, v = a[:n-lag], b[lag:]
        else:
            u, v = a[-lag:], b[:n+lag]

        return np.mean(u * v)

    # Construct the block correlation matrix
    R11 = np.eye(m + 1)
    R22 = np.eye(m + 1)
    R12 = np.zeros((m + 1, m + 1))

    for i in range(m + 1):
        for j in range(m + 1):
            lag = j - i

            if i != j:
                R11[i, j] = cross_corr(z[:, 0], z[:, 0], lag)
                R22[i, j] = cross_corr(z[:, 1], z[:, 1], lag)

            if i != j:
                R12[i, j] = cross_corr(                    z[:, 0], z[:, 1], lag                )

    R = np.block([        [R11, R12],        [R12.T, R22]    ])

    sign, logdet = np.linalg.slogdet(R)

    if sign <= 0:
        raise ValueError(   "Correlation matrix is not positive definite."        )

    return -(n / m) * logdet

# Observed statistic
m = 5
observed = mixed_portmanteau(resid, m)

# Permutation calibration
B = 1999
rng = np.random.default_rng(42)
bootstrap_stats = np.empty(B)

for b in range(B):
    shuffled = rng.permutation(resid)
    bootstrap_stats[b] = mixed_portmanteau(shuffled, m)

p_value = (
    1 + np.sum(bootstrap_stats >= observed)) / (B + 1)

print("Mixed Portmanteau Test")
print(f"Test statistic: {observed:.4f}")
print(f"Maximum lag:    {m}")
print(f"Bootstrap samples: {B}")
print(f"P-value:        {p_value:.6f}")

Mixed Portmanteau Test
Test statistic: 472.9170
Maximum lag:    5
Bootstrap samples: 1999
P-value:        0.000500

#Anderson Test for Serial Correlation

from scipy.stats import norm

def anderson_serial_test(x, alpha=0.05):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    if n < 3:
        raise ValueError("At least 3 observations are required.")

    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")

    x = x - np.mean(x)

    # Anderson circular lag-1 serial correlation
    rho = np.sum(x * np.roll(x, -1)) / np.sum(x**2)

    # Anderson normal approximation under independence
    mean_null = -1 / (n - 1)
    variance_null = (n - 2) / (n - 1)**2
    std_null = np.sqrt(variance_null)

    z_stat = (rho - mean_null) / std_null
    p_value = 2 * norm.sf(abs(z_stat))

    # Two-sided confidence limits
    z_critical = norm.ppf(1 - alpha / 2)
    lower = mean_null - z_critical * std_null
    upper = mean_null + z_critical * std_null

    return {        "observations": n,        "circular_autocorrelation": rho,        "null_mean": mean_null,        "null_std": std_null,        "test_statistic": z_stat,        "p_value": p_value,        "confidence_level": 1 - alpha,        "lower_limit": lower,        "upper_limit": upper,        "reject_null": p_value < alpha    }

# Download S&P 500 historical prices
df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True)
# Calculate daily log returns
returns = np.log(df["Close"]).diff().dropna()

# Run Anderson test
result = anderson_serial_test(returns)

print("Anderson Test for Serial Correlation")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:25s}: {value:.6f}")
    else:
        print(f"{key:25s}: {value}")

Anderson Test for Serial Correlation
---------------------------------------------
observations             : 1507
circular_autocorrelation : -0.169327
null_mean                : -0.000664
null_std                 : 0.025760
test_statistic           : -6.547516
p_value                  : 0.000000
confidence_level         : 0.950000
lower_limit              : -0.051152
upper_limit              : 0.049824
reject_null              : True



