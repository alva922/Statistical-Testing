#The Geweke–Porter-Hudak (GPH) test
prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

def gph_test(series, bandwidths=None, alpha=0.05):
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)

    if n < 50:
        raise ValueError("At least 50 observations are recommended.")

    x = x - np.mean(x)

    # Periodogram at positive Fourier frequencies
    fft_values = np.fft.fft(x)
    frequencies = 2 * np.pi * np.arange(1, n // 2 + 1) / n
    periodogram = (        np.abs(fft_values[1:n // 2 + 1]) ** 2 / (2 * np.pi * n)    )

    if bandwidths is None:
        bandwidths = [            int(n ** 0.50),            int(n ** 0.60),            int(n ** 0.65),            int(n ** 0.70)      ]

    rows = []

    for m in bandwidths:
        if m < 2 or m > len(frequencies):
            continue

        lam = frequencies[:m]
        I = periodogram[:m]

        valid = I > 0
        lam = lam[valid]
        I = I[valid]

        # GPH log-periodogram regression
        z = np.log(4 * np.sin(lam / 2) ** 2)
        y = np.log(I)

        regression = linregress(z, y)

        # Regression slope = -d
        d = -regression.slope
        se = regression.stderr
        df = len(y) - 2

        if se > 0 and df > 0:
            t_stat = d / se
            p_value = 2 * student_t.sf(abs(t_stat), df)
            critical = student_t.ppf(1 - alpha / 2, df)
            ci_lower = d - critical * se
            ci_upper = d + critical * se
        else:
            t_stat = np.nan
            p_value = np.nan
            ci_lower = np.nan
            ci_upper = np.nan

        rows.append({
            "Bandwidth": m,            "d estimate": d,            "Std. error": se,            "t statistic": t_stat,            "p-value": p_value,            "CI lower": ci_lower,            "CI upper": ci_upper,            "R-squared": regression.rvalue ** 2,            "Reject H0": p_value < alpha if np.isfinite(p_value) else False
        })

    result = pd.DataFrame(rows)

    print("\nGeweke-Porter-Hudak (GPH) Test")
    print("=" * 105)
    print(f"Observations       : {n}")
    print(f"Significance level : {alpha:.2f}")
    print("H0                 : d = 0")
    print("H1                 : d != 0")
    print(result.to_string(        index=False,        float_format=lambda v: f"{v:.6f}"    ))

    return result

# Run GPH test on GSPC daily log returns
gph_results = gph_test(returns)

Geweke-Porter-Hudak (GPH) Test
=========================================================================================================
Observations       : 1507
Significance level : 0.05
H0                 : d = 0
H1                 : d != 0
 Bandwidth  d estimate  Std. error  t statistic  p-value  CI lower  CI upper  R-squared  Reject H0
        38   -0.146881    0.094407    -1.555833 0.128496 -0.338347  0.044585   0.063003      False
        80    0.054758    0.083160     0.658472 0.512174 -0.110800  0.220316   0.005528      False
       116    0.009842    0.062148     0.158357 0.874455 -0.113274  0.132957   0.000220      False
       167   -0.043181    0.048760    -0.885584 0.377131 -0.139455  0.053093   0.004731      False
