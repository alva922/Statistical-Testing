#Robinson's Gaussian Semiparametric (GSP) Test
prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

def robinson_gsp_test(series, bandwidths=None, alpha=0.05):
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    x = x - np.mean(x)
    n = len(x)

    if n < 50:
        raise ValueError("At least 50 observations are recommended.")

    # Periodogram at positive Fourier frequencies
    fft_values = np.fft.fft(x)
    frequencies = 2 * np.pi * np.arange(1, n // 2 + 1) / n
    periodogram = (        np.abs(fft_values[1:n // 2 + 1]) ** 2 / (2 * np.pi * n))

    if bandwidths is None:
        bandwidths = [            int(n ** 0.50),            int(n ** 0.60),            int(n ** 0.65),          int(n ** 0.70)        ]

    rows = []

    for m in bandwidths:
        if m < 2 or m > len(frequencies):
            continue

        lam = frequencies[:m]
        I = periodogram[:m]

        valid = I > 0
        lam = lam[valid]
        I = I[valid]
        m_eff = len(I)

        if m_eff < 10:
            continue

        log_lam = np.log(lam)

        # Gaussian semiparametric (local Whittle) objective
        def objective(d):
            weighted_periodogram = I * np.exp(2 * d * log_lam)
            mean_weighted = np.mean(weighted_periodogram)

            if mean_weighted <= 0:
                return np.inf

            return (    np.log(mean_weighted)  - 2 * d * np.mean(log_lam)            )

        fit = minimize_scalar(            objective,            bounds=(-0.49, 0.49),            method="bounded"        )

        d_hat = fit.x

        # Asymptotic variance: 1 / (4m)
        se = 1 / (2 * np.sqrt(m_eff))

        z_stat = d_hat / se
        p_value = 2 * norm.sf(abs(z_stat))

        z_critical = norm.ppf(1 - alpha / 2)
        ci_lower = d_hat - z_critical * se
        ci_upper = d_hat + z_critical * se

        rows.append({            "Bandwidth": m,            "Effective m": m_eff,            "d estimate": d_hat,            "Std. error": se,            "Z statistic": z_stat,            "p-value": p_value,            "CI lower": ci_lower,            "CI upper": ci_upper,            "Reject H0": p_value < alpha        })

    result = pd.DataFrame(rows)

    print("\nRobinson's Gaussian Semiparametric Test")
    print("=" * 105)
    print(f"Observations       : {n}")
    print(f"Significance level : {alpha:.2f}")
    print("H0                 : d = 0")
    print("H1                 : d != 0")
    print(result.to_string(
        index=False,
        float_format=lambda v: f"{v:.6f}"
    ))

    return result

# Run test on GSPC daily log returns
gsp_results = robinson_gsp_test(returns)

Robinson's Gaussian Semiparametric Test
=========================================================================================================
Observations       : 1507
Significance level : 0.05
H0                 : d = 0
H1                 : d != 0
 Bandwidth  Effective m  d estimate  Std. error  Z statistic  p-value  CI lower  CI upper  Reject H0
        38           38   -0.124921    0.081111    -1.540124 0.123530 -0.283895  0.034053      False
        80           80   -0.003143    0.055902    -0.056217 0.955169 -0.112708  0.106423      False
       116          116   -0.001696    0.046424    -0.036533 0.970858 -0.092685  0.089293      False
       167          167   -0.045173    0.038691    -1.167519 0.243001 -0.121006  0.030661      False
