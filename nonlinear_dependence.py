#Nonlinear Serial Dependence Tests

#Hong Spectral Test
returns = np.log(df["Close"]).diff().dropna().squeeze().to_numpy()
x = returns - returns.mean()
n = len(x)

# Bandwidth
p = int(np.sqrt(n))

# Sample autocorrelations
autocov = np.array([
    np.dot(x[lag:], x[:n - lag]) / n
    for lag in range(n)])
rho = autocov[1:] / autocov[0]

# Daniell kernel: sin(pi*z) / (pi*z)
lags = np.arange(1, n)
kernel = np.sinc(lags / p)

# Hong spectral test statistic
cn = np.sum((1 - lags / n) * kernel**2)

j = np.arange(1, n - 1)
dn = np.sum(    (1 - j / n)    * (1 - (j + 1) / n)    * np.sinc(j / p)**4)

q = n * np.sum(kernel**2 * rho**2)
statistic = (q - cn) / np.sqrt(2 * dn)

# One-sided p-value
p_value = norm.sf(statistic)
reject = p_value < 0.05

print(f"Observations: {n}")
print(f"Bandwidth:    {p}")
print(f"Q statistic:  {q:.4f}")
print(f"Hong statistic: {statistic:.4f}")
print(f"P-value:      {p_value:.6g}")
print(f"Reject H0:    {reject}")

Observations: 1507
Bandwidth:    38
Q statistic:  240.0223
Hong statistic: 45.2417
P-value:      0
Reject H0:    True

#Tsay Nonlinearity Test

# Calculate log returns
prices = df["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna().to_numpy()

# Tsay Nonlinearity Test
def tsay_nonlinearity_test(x, lags=5, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    n = len(x)

    if n <= 3 * lags + 5:
        raise ValueError("Insufficient observations for selected lags.")

    if lags < 1:
        raise ValueError("Lags must be at least 1.")

    # Construct lagged observations
    Y = x[lags:]
    X = np.column_stack([
        x[lags - j - 1:n - j - 1]
        for j in range(lags)    ])

    # Linear autoregressive model
    X_linear = sm.add_constant(X)
    linear_model = sm.OLS(Y, X_linear).fit()

    # Quadratic and cross-product terms
    quadratic_terms = []

    for i in range(lags):
        for j in range(i, lags):
            quadratic_terms.append(X[:, i] * X[:, j])

    X_quad = np.column_stack(quadratic_terms)

    # Expanded nonlinear model
    X_full = sm.add_constant(        np.column_stack([X, X_quad])    )

    nonlinear_model = sm.OLS(Y, X_full).fit()

    # Joint F-test of quadratic terms
    q = X_quad.shape[1]

    f_stat = (        (linear_model.ssr - nonlinear_model.ssr) / q) / (        nonlinear_model.ssr / nonlinear_model.df_resid    )

    p_value = f.sf(        f_stat,q,        nonlinear_model.df_resid    )

    return {        "observations": n,        "lags": lags,        "quadratic_terms": q,        "F_statistic": f_stat,        "p_value": p_value,        "confidence_level": confidence_level,        "linear_r_squared": linear_model.rsquared,        "nonlinear_r_squared": nonlinear_model.rsquared,        "nonlinearity_detected": p_value < 1 - confidence_level    }

result = tsay_nonlinearity_test(returns, lags=5)

print("Tsay Nonlinearity Test")
print("-" * 45)

for key, value in result.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key:30s}: {value:.6f}")
    else:
        print(f"{key:30s}: {value}")

Tsay Nonlinearity Test
---------------------------------------------
observations                  : 1507
lags                          : 5
quadratic_terms               : 15
F_statistic                   : 9.610300
p_value                       : 0.000000
confidence_level              : 0.950000
linear_r_squared              : 0.051269
nonlinear_r_squared           : 0.135423
nonlinearity_detected         : True

#McLeod–Li Test

prices = df["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

def mcleod_li_test(x, lags=20, confidence_level=0.95):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) <= lags:
        raise ValueError("The number of observations must exceed lags.")

    # McLeod–Li test: Ljung–Box test applied to squared observations
    result = acorr_ljungbox(        x**2,        lags=[lags],
        model_df=0,      return_df=True    )

    statistic = float(result["lb_stat"].iloc[0])
    p_value = float(result["lb_pvalue"].iloc[0])

    return {        "observations": len(x),        "lags": lags,        "test_statistic": statistic,        "degrees_of_freedom": lags,        "p_value": p_value,        "confidence_level": confidence_level,        "volatility_clustering_detected": p_value < 1 - confidence_level    }

results = mcleod_li_test(returns, lags=20)

print("McLeod–Li Test")
print("-" * 45)
for key, value in results.items():
    if isinstance(value, float):
        print(f"{key:32}: {value:.6f}")
    else:
        print(f"{key:32}: {value}")

McLeod–Li Test
---------------------------------------------
observations                    : 1507
lags                            : 20
test_statistic                  : 1876.865315
degrees_of_freedom              : 20
p_value                         : 0.000000
confidence_level                : 0.950000
volatility_clustering_detected  : True

#Engle ARCH-LM Test

from statsmodels.stats.diagnostic import het_arch

# Download S&P 500 data
df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True,    progress=False)

# Calculate daily log returns
close = df["Close"].squeeze().dropna()
returns = np.log(close / close.shift(1)).dropna() * 100

# Engle ARCH-LM test
lags = 20

lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(    returns,    nlags=lags,    ddof=0)

print("Engle ARCH-LM Test")
print("-" * 45)
print(f"Observations       : {len(returns)}")
print(f"Lags               : {lags}")
print(f"LM statistic       : {lm_stat:.6f}")
print(f"LM p-value         : {lm_pvalue:.6f}")
print(f"F statistic        : {f_stat:.6f}")
print(f"F p-value          : {f_pvalue:.6f}")

alpha = 0.05

print(f"Significance level : {alpha:.2f}")
print("Reject H0          :", lm_pvalue < alpha)
print(    "ARCH effects      :",    "Detected" if lm_pvalue < alpha else "Not detected")

Engle ARCH-LM Test
---------------------------------------------
Observations       : 1507
Lags               : 20
LM statistic       : 503.665080
LM p-value         : 0.000000
F statistic        : 37.544330
F p-value          : 0.000000
Significance level : 0.05
Reject H0          : True
ARCH effects      : Detected

#Engle–Ng Sign Bias Test

from arch import arch_model
from scipy.stats import chi2

# Download S&P 500 data
df = yf.download(    "^GSPC",    start="2020-01-01",    end="2026-01-01",    auto_adjust=True,    progress=False)

# Calculate daily log returns
close = df["Close"].squeeze().dropna()
returns = (np.log(close / close.shift(1)).dropna() * 100)

# Estimate GARCH(1,1)
model = arch_model(    returns,    mean="Constant",    vol="GARCH",    p=1,    q=1,    dist="normal")

fit = model.fit(disp="off")

# Standardized residuals
z = pd.Series(fit.std_resid).dropna().to_numpy()

# Engle-Ng Sign Bias Test
z2 = z ** 2
lagged_z = z[:-1]
current_z2 = z2[1:]

# Negative shock indicator
negative = (lagged_z < 0).astype(float)

# Auxiliary regression
X = np.column_stack([    np.ones(len(negative)),    negative])

beta = np.linalg.lstsq(X, current_z2, rcond=None)[0]
resid = current_z2 - X @ beta

n = len(current_z2)
k = X.shape[1]

# LM statistic
r2 = 1 - np.sum(resid ** 2) / np.sum(    (current_z2 - current_z2.mean()) ** 2)

lm_stat = n * r2
lm_pvalue = chi2.sf(lm_stat, df=1)

print("Engle-Ng Sign Bias Test")
print("-" * 45)
print(f"Observations       : {n}")
print(f"LM statistic       : {lm_stat:.6f}")
print(f"LM p-value         : {lm_pvalue:.6f}")
print(f"Significance level : {0.05:.2f}")
print(f"Reject H0          : {lm_pvalue < 0.05}")
print(
    "Sign bias detected:",
    lm_pvalue < 0.05
)

Engle-Ng Sign Bias Test
---------------------------------------------
Observations       : 1506
LM statistic       : 11.224477
LM p-value         : 0.000807
Significance level : 0.05
Reject H0          : True
Sign bias detected: True

#Engle–Ng Joint Sign and Size Bias Test
from arch import arch_model
from scipy.stats import chi2

# Download S&P 500 data, see above

# Calculate daily log returns, see above

# Estimate GARCH(1,1)
model = arch_model(    returns,    mean="Constant",    vol="GARCH",    p=1,    q=1,    dist="normal")

fit = model.fit(disp="off")

# Standardized residuals
z = pd.Series(fit.std_resid).dropna().to_numpy()

# Engle-Ng Sign Bias Test
z2 = z ** 2
lagged_z = z[:-1]
current_z2 = z2[1:]

# Negative shock indicator
negative = (lagged_z < 0).astype(float)

# Auxiliary regression
X = np.column_stack([    np.ones(len(negative)),    negative])

beta = np.linalg.lstsq(X, current_z2, rcond=None)[0]
resid = current_z2 - X @ beta

n = len(current_z2)
k = X.shape[1]

# LM statistic
r2 = 1 - np.sum(resid ** 2) / np.sum(    (current_z2 - current_z2.mean()) ** 2)

lm_stat = n * r2
lm_pvalue = chi2.sf(lm_stat, df=1)

print("Engle-Ng Sign Bias Test")
print("-" * 45)
print(f"Observations       : {n}")
print(f"LM statistic       : {lm_stat:.6f}")
print(f"LM p-value         : {lm_pvalue:.6f}")
print(f"Significance level : {0.05:.2f}")
print(f"Reject H0          : {lm_pvalue < 0.05}")
print(
    "Sign bias detected:",
    lm_pvalue < 0.05
)

Engle-Ng Sign Bias Test
---------------------------------------------
Observations       : 1506
LM statistic       : 11.224477
LM p-value         : 0.000807
Significance level : 0.05
Reject H0          : True
Sign bias detected: True

#
