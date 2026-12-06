#Higher-order spectral analysis
prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

def iaaft_surrogate(x, rng, max_iter=500, tolerance=1e-8):
    """Generate an IAAFT surrogate."""

    x = np.asarray(x, dtype=float)
    sorted_x = np.sort(x)
    target = np.abs(np.fft.rfft(x))

    y = rng.permutation(x)
    previous_error = np.inf

    for _ in range(max_iter):
        spectrum = np.fft.rfft(y)
        phase = np.angle(spectrum)

        reconstructed = np.fft.irfft(            target * np.exp(1j * phase),            n=len(x)        )

        ranks = np.argsort(np.argsort(reconstructed))
        y_new = sorted_x[ranks]

        amplitude = np.abs(np.fft.rfft(y_new))

        error = np.mean(    (amplitude - target) ** 2  ) / (np.mean(target ** 2) + 1e-12)

        y = y_new

        if abs(previous_error - error) < tolerance:
            break

        previous_error = error

    return y

def higher_order_spectral_statistics(x, segment_size=32):
    """Calculate squared bicoherence and tricoherence."""

    x = np.asarray(x, dtype=float)
    x = x - x.mean()

    step = segment_size // 2
    taper = get_window("hann", segment_size)

    spectra = []

    for i in range(0, len(x) - segment_size + 1, step):
        segment = x[i:i + segment_size]
        spectra.append(np.fft.rfft(segment * taper))

    spectra = np.asarray(spectra)

    # Frequency-wise scaling for numerical stability.
    scale = np.sqrt(np.mean(np.abs(spectra) ** 2, axis=0))
    scale[scale < 1e-12] = 1.0
    spectra = spectra / scale

    M, n_freq = spectra.shape

    # Third-order bicoherence
    bicoh = []

    for k1 in range(1, n_freq - 1):
        for k2 in range(k1, n_freq - 1):

            k3 = k1 + k2

            if k3 >= n_freq:
                continue

            X1 = spectra[:, k1]
            X2 = spectra[:, k2]
            X3 = spectra[:, k3]

            numerator = np.abs(       np.mean(X1 * X2 * np.conj(X3))            ) ** 2

            denominator = ( np.mean(np.abs(X1 * X2) ** 2) * np.mean(np.abs(X3) ** 2)            )

            if denominator > 0:
                bicoh.append(     np.clip(numerator / denominator, 0, 1)    )

    # Fourth-order tricoherence
    tricoh = []

    for k1 in range(1, n_freq - 2):
        for k2 in range(k1, n_freq - 2):
            for k3 in range(k2, n_freq - 1):

                k4 = k1 + k2 + k3

                if k4 >= n_freq:
                    continue

                X1 = spectra[:, k1]
                X2 = spectra[:, k2]
                X3 = spectra[:, k3]
                X4 = spectra[:, k4]

                product = X1 * X2 * X3

                numerator = np.abs(  np.mean(product * np.conj(X4))    ) ** 2

                denominator = (                    np.mean(np.abs(product) ** 2)                    * np.mean(np.abs(X4) ** 2)                )

                if denominator > 0:
                    tricoh.append(                        np.clip(numerator / denominator, 0, 1)                    )

    return {        "bicoherence": np.asarray(bicoh),        "tricoherence": np.asarray(tricoh),        "segments": M    }

def higher_order_spectral_tests(
    returns,
    window_size=250,
    segment_size=32,
    n_surrogates=199,
    significance=0.05,
    random_state=42
):
    """Surrogate-based third- and fourth-order spectral analysis."""

    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]

    rng = np.random.default_rng(random_state)

    n_windows = len(x) // window_size
    results = []

    for w in range(n_windows):

        start = w * window_size
        end = start + window_size
        window = x[start:end]

        observed = higher_order_spectral_statistics(            window,            segment_size        )

        b = observed["bicoherence"]
        t = observed["tricoherence"]

        if len(b) == 0 or len(t) == 0:
            continue

        surrogate_b_mean = []
        surrogate_b_max = []
        surrogate_t_mean = []
        surrogate_t_max = []

        for _ in range(n_surrogates):

            surrogate = iaaft_surrogate(window, rng)

            stats = higher_order_spectral_statistics(                surrogate,                segment_size            )

            sb = stats["bicoherence"]
            st = stats["tricoherence"]

            surrogate_b_mean.append(np.mean(sb))
            surrogate_b_max.append(np.max(sb))
            surrogate_t_mean.append(np.mean(st))
            surrogate_t_max.append(np.max(st))

        surrogate_b_mean = np.asarray(surrogate_b_mean)
        surrogate_b_max = np.asarray(surrogate_b_max)
        surrogate_t_mean = np.asarray(surrogate_t_mean)
        surrogate_t_max = np.asarray(surrogate_t_max)

        def empirical_p(observed_value, simulated):
            return (                1 + np.sum(simulated >= observed_value)            ) / (n_surrogates + 1)
        results.append({
            "window": w + 1,            "start": returns.index[start],            "end": returns.index[end - 1],            "observations": window_size,            "segments": observed["segments"],            "bicoherence_pairs": len(b),            "tricoherence_triplets": len(t),
            "mean_bicoherence": np.mean(b),            "max_bicoherence": np.max(b),            "surrogate_bicoherence_mean": np.mean(                surrogate_b_mean            ),

            "mean_tricoherence": np.mean(t),
            "max_tricoherence": np.max(t),
            "surrogate_tricoherence_mean": np.mean(                surrogate_t_mean            ),            "p_bicoherence_mean": empirical_p(                np.mean(b), surrogate_b_mean            ),            "p_bicoherence_max": empirical_p(                np.max(b), surrogate_b_max            ),            "p_tricoherence_mean": empirical_p(                np.mean(t), surrogate_t_mean            ),            "p_tricoherence_max": empirical_p(                np.max(t), surrogate_t_max            )        })

    result = pd.DataFrame(results)

    if result.empty:
        return result

    # Bonferroni correction across windows,
    # separately for each of the four statistics.
    p_columns = [        "p_bicoherence_mean",        "p_bicoherence_max",        "p_tricoherence_mean",        "p_tricoherence_max"    ]

    for col in p_columns:
        adjusted = col + "_bonferroni"

        result[adjusted] = np.minimum(            result[col] * len(result), 1.0        )

        result["reject_" + col] = (
            result[adjusted] < significance        )

    return result

# Run higher-order spectral tests
result = higher_order_spectral_tests(    returns,    window_size=250,    segment_size=32,    n_surrogates=199,    significance=0.05,    random_state=42)

print("Higher-Order Spectral Tests")
print("=" * 100)
print(result.to_string(index=False))

print("\nSummary")
print("-" * 60)

for col in [
    "reject_p_bicoherence_mean",
    "reject_p_bicoherence_max",
    "reject_p_tricoherence_mean",
    "reject_p_tricoherence_max"
]:
    print(f"{col}: {result[col].sum()} significant windows")

Higher-Order Spectral Tests
====================================================================================================
 window      start        end  observations  segments  bicoherence_pairs  tricoherence_triplets  mean_bicoherence  max_bicoherence  surrogate_bicoherence_mean  mean_tricoherence  max_tricoherence  surrogate_tricoherence_mean  p_bicoherence_mean  p_bicoherence_max  p_tricoherence_mean  p_tricoherence_max  p_bicoherence_mean_bonferroni  reject_p_bicoherence_mean  p_bicoherence_max_bonferroni  reject_p_bicoherence_max  p_tricoherence_mean_bonferroni  reject_p_tricoherence_mean  p_tricoherence_max_bonferroni  reject_p_tricoherence_max
      1 2020-01-03 2020-12-29           250        14                 64                    123          0.313454         0.759997                    0.146743           0.329072          0.804239                     0.210276               0.020              0.020                0.040               0.015                           0.12                      False                          0.12                     False                            0.24                       False                           0.09                      False
      2 2020-12-30 2021-12-27           250        14                 64                    123          0.158981         0.602603                    0.084737           0.096931          0.437236                     0.078422               0.005              0.010                0.115               0.135                           0.03                       True                          0.06                     False                            0.69                       False                           0.81                      False
      3 2021-12-28 2022-12-22           250        14                 64                    123          0.071260         0.394301                    0.081336           0.077478          0.307258                     0.074557               0.785              0.190                0.370               0.630                           1.00                      False                          1.00                     False                            1.00                       False                           1.00                      False
      4 2022-12-23 2023-12-21           250        14                 64                    123          0.075688         0.418917                    0.073402           0.094565          0.327638                     0.069689               0.430              0.065                0.025               0.460                           1.00                      False                          0.39                     False                            0.15                       False                           1.00                      False
      5 2023-12-22 2024-12-19           250        14                 64                    123          0.100046         0.359907                    0.093719           0.081229          0.438062                     0.093332               0.360              0.430                0.740               0.185                           1.00                      False                          1.00                     False                            1.00                       False                           1.00                      False
      6 2024-12-20 2025-12-19           250        14                 64                    123          0.251427         0.747190                    0.151070           0.264412          0.705388                     0.282590               0.075              0.025                0.585               0.165                           0.45                      False                          0.15                     False                            1.00                       False                           0.99                      False

Summary
------------------------------------------------------------
reject_p_bicoherence_mean: 1 significant windows
reject_p_bicoherence_max: 0 significant windows
reject_p_tricoherence_mean: 0 significant windows
reject_p_tricoherence_max: 0 significant windows
