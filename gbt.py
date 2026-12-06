#Generalized bispectrum tests
prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

def iaaft_surrogate(x, rng, max_iter=500, tolerance=1e-8):
    """Generate an IAAFT surrogate."""

    x = np.asarray(x, dtype=float)
    sorted_x = np.sort(x)
    target_amplitude = np.abs(np.fft.rfft(x))

    y = rng.permutation(x)
    previous_error = np.inf

    for _ in range(max_iter):
        spectrum = np.fft.rfft(y)
        phase = np.angle(spectrum)

        reconstructed = np.fft.irfft(            target_amplitude * np.exp(1j * phase),            n=len(x)        )

        ranks = np.argsort(np.argsort(reconstructed))
        y_new = sorted_x[ranks]

        current_amplitude = np.abs(np.fft.rfft(y_new))

        error = np.mean(            (current_amplitude - target_amplitude) ** 2        ) / (np.mean(target_amplitude ** 2) + 1e-12)
        y = y_new

        if abs(previous_error - error) < tolerance:
            break

        previous_error = error

    return y

def generalized_bicoherence(
    x,
    segment_size=32
):
    """Estimate squared bicoherence using Welch segments."""

    x = np.asarray(x, dtype=float)
    x = x - x.mean()

    step = segment_size // 2
    taper = get_window("hann", segment_size)

    spectra = []

    for i in range(0, len(x) - segment_size + 1, step):
        segment = x[i:i + segment_size]
        spectra.append(np.fft.rfft(segment * taper))

    spectra = np.asarray(spectra)
    n_freq = spectra.shape[1]

    values = []

    for k1 in range(1, n_freq - 1):
        for k2 in range(1, k1 + 1):

            k3 = k1 + k2

            if k3 >= n_freq:
                continue

            X1 = spectra[:, k1]
            X2 = spectra[:, k2]
            X3 = spectra[:, k3]

            numerator = np.abs(                np.mean(X1 * X2 * np.conj(X3))            ) ** 2

            denominator = (                np.mean(np.abs(X1 * X2) ** 2)                * np.mean(np.abs(X3) ** 2)            )

            if denominator > 0:
                values.append(                    np.clip(numerator / denominator, 0, 1)                )

    return np.asarray(values)

def generalized_bispectrum_test(
    returns,
    window_size=250,
    segment_size=32,
    n_surrogates=199,
    significance=0.05,
    random_state=42
):
    """IAAFT surrogate-based generalized bispectrum test."""

    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]

    rng = np.random.default_rng(random_state)

    n_windows = len(x) // window_size
    results = []

    for w in range(n_windows):

        start = w * window_size
        end = start + window_size

        window = x[start:end]

        # Observed bicoherence
        observed = generalized_bicoherence(            window,            segment_size        )

        if len(observed) == 0:
            continue

        observed_mean = np.mean(observed)
        observed_max = np.max(observed)

        surrogate_means = []
        surrogate_maxima = []

        # Generate IAAFT surrogates
        for _ in range(n_surrogates):

            surrogate = iaaft_surrogate(                window,                rng            )

            bicoherence = generalized_bicoherence(                surrogate,                segment_size            )

            surrogate_means.append(                np.mean(bicoherence)            )

            surrogate_maxima.append(                np.max(bicoherence)            )

        surrogate_means = np.asarray(surrogate_means)
        surrogate_maxima = np.asarray(surrogate_maxima)

        # Empirical upper-tail p-values
        p_mean = (            1 + np.sum(surrogate_means >= observed_mean)        ) / (n_surrogates + 1)

        p_max = (            1 + np.sum(surrogate_maxima >= observed_max)        ) / (n_surrogates + 1)

        results.append({            "window": w + 1,            "start": returns.index[start],            "end": returns.index[end - 1],            "observations": window_size,            "frequency_pairs": len(observed),            "mean_bicoherence": observed_mean,            "max_bicoherence": observed_max,            "surrogate_mean": np.mean(surrogate_means),            "surrogate_max": np.mean(surrogate_maxima),            "p_value_mean": p_mean,            "p_value_max": p_max,            "reject_mean": p_mean < significance,            "reject_max": p_max < significance        })

    result = pd.DataFrame(results)

    if not result.empty:
        m = len(result)

        result["p_mean_bonferroni"] = np.minimum(            result["p_value_mean"] * m, 1.0        )

        result["p_max_bonferroni"] = np.minimum(            result["p_value_max"] * m, 1.0        )

        result["reject_mean_adjusted"] = (            result["p_mean_bonferroni"] < significance        )

        result["reject_max_adjusted"] = (            result["p_max_bonferroni"] < significance        )

    return result

# Run generalized bispectrum test
result = generalized_bispectrum_test(    returns,    window_size=250,    segment_size=32,    n_surrogates=199,    significance=0.05,    random_state=42)

print("Generalized Bispectrum Test")
print("=" * 100)
print(result.to_string(index=False))

print("\nSummary")
print("-" * 60)

print("Windows tested:", len(result))

print(    "Significant mean bicoherence:",    result["reject_mean"].sum())

print(    "Significant maximum bicoherence:",    result["reject_max"].sum())

print(    "Mean bicoherence after Bonferroni:",    result["reject_mean_adjusted"].sum())

print(    "Maximum bicoherence after Bonferroni:",    result["reject_max_adjusted"].sum())

Generalized Bispectrum Test
====================================================================================================
 window      start        end  observations  frequency_pairs  mean_bicoherence  max_bicoherence  surrogate_mean  surrogate_max  p_value_mean  p_value_max  reject_mean  reject_max  p_mean_bonferroni  p_max_bonferroni  reject_mean_adjusted  reject_max_adjusted
      1 2020-01-03 2020-12-29           250               64          0.313454         0.759997        0.146743       0.462826         0.020        0.020         True        True               0.12              0.12                 False                False
      2 2020-12-30 2021-12-27           250               64          0.158981         0.602603        0.084737       0.334708         0.005        0.010         True        True               0.03              0.06                  True                False
      3 2021-12-28 2022-12-22           250               64          0.071260         0.394301        0.081336       0.334888         0.785        0.190        False       False               1.00              1.00                 False                False
      4 2022-12-23 2023-12-21           250               64          0.075688         0.418917        0.073402       0.304627         0.430        0.065        False       False               1.00              0.39                 False                False
      5 2023-12-22 2024-12-19           250               64          0.100046         0.359907        0.093719       0.352258         0.360        0.430        False       False               1.00              1.00                 False                False
      6 2024-12-20 2025-12-19           250               64          0.251427         0.747190        0.151070       0.463142         0.075        0.025        False        True               0.45              0.15                 False                False

Summary
------------------------------------------------------------
Windows tested: 6
Significant mean bicoherence: 2
Significant maximum bicoherence: 3
Mean bicoherence after Bonferroni: 1
Maximum bicoherence after Bonferroni: 0
