#Hinich Bispectrum Test
prices = data["Close"].squeeze().dropna()
returns = np.log(prices / prices.shift(1)).dropna()

def hinich_bispectrum_test(
    returns,
    window_size=250,
    segment_size=32,
    significance=0.05
):
    x = np.asarray(returns, dtype=float).ravel()
    x = x[np.isfinite(x)]

    if segment_size < 8 or segment_size > window_size:
        raise ValueError("Invalid segment_size.")

    results = []
    step = segment_size // 2
    taper = get_window("hann", segment_size)

    # Non-overlapping test windows
    n_windows = len(x) // window_size

    for w in range(n_windows):
        start = w * window_size
        end = start + window_size
        window = x[start:end]

        # Remove local mean
        window = window - window.mean()

        # Extract overlapping FFT segments
        spectra = []

        for i in range(0, window_size - segment_size + 1, step):
            segment = window[i:i + segment_size]
            segment = segment * taper

            spectrum = np.fft.rfft(segment)
            spectra.append(spectrum)

        spectra = np.asarray(spectra)
        M = len(spectra)

        if M < 5:
            continue

        n_freq = spectra.shape[1]

        bispectrum = []
        bicoherence = []

        # Principal frequency domain
        for k1 in range(1, n_freq - 1):
            for k2 in range(1, k1 + 1):

                k3 = k1 + k2

                if k3 >= n_freq:
                    continue

                X1 = spectra[:, k1]
                X2 = spectra[:, k2]
                X3 = spectra[:, k3]

                product = X1 * X2 * np.conj(X3)

                B = np.mean(product)

                denominator = (  np.mean(np.abs(X1 * X2) ** 2)* np.mean(np.abs(X3) ** 2)                )

                if denominator <= 0:
                    continue

                b2 = np.abs(B) ** 2 / denominator

                bispectrum.append(B)
                bicoherence.append(    np.clip(b2, 0, 1)                )

        bispectrum = np.asarray(bispectrum)
        bicoherence = np.asarray(bicoherence)

        K = len(bicoherence)

        if K == 0:
            continue

        # Hinich-style zero-bispectrum S statistic
        S = 2 * M * np.sum(bicoherence)

        df_s = 2 * K

        p_value = chi2.sf(S, df_s)

        critical_value = chi2.ppf(
            1 - significance,
            df_s
        )

        results.append({            "window": w + 1,            "start": returns.index[start],            "end": returns.index[end - 1],            "observations": window_size,            "segments": M,            "frequency_pairs": K,            "S_statistic": S,            "S_df": df_s,            "critical_value": critical_value,            "p_value": p_value,            "mean_bicoherence": np.mean(bicoherence),            "max_bicoherence": np.max(bicoherence),            "reject_H0": p_value < significance        })

    result = pd.DataFrame(results)

    if not result.empty:
        result["p_value_bonferroni"] = np.minimum(            result["p_value"] * len(result),            1.0        )

        result["reject_H0_adjusted"] = (            result["p_value_bonferroni"] < significance        )

    return result

# Run test
result = hinich_bispectrum_test(    returns,    window_size=250,    segment_size=32,    significance=0.05)

print("Hinich Bispectrum Test")
print("=" * 80)
print(result.to_string(index=False))

print("\nSummary")
print("-" * 48)

print("Windows tested:", len(result))
print("Significant windows:", result["reject_H0"].sum())
print(
    "Significant after Bonferroni:",
    result["reject_H0_adjusted"].sum()
)

Hinich Bispectrum Test
================================================================================
 window      start        end  observations  segments  frequency_pairs  S_statistic  S_df  critical_value      p_value  mean_bicoherence  max_bicoherence  reject_H0  p_value_bonferroni  reject_H0_adjusted
      1 2020-01-03 2020-12-29           250        14               64   561.709621   128      155.404721 1.239286e-55          0.313454         0.759997       True        7.435717e-55                True
      2 2020-12-30 2021-12-27           250        14               64   284.894434   128      155.404721 5.866288e-14          0.158981         0.602603       True        3.519773e-13                True
      3 2021-12-28 2022-12-22           250        14               64   127.698777   128      155.404721 4.908853e-01          0.071260         0.394301      False        1.000000e+00               False
      4 2022-12-23 2023-12-21           250        14               64   135.632222   128      155.404721 3.052608e-01          0.075688         0.418917      False        1.000000e+00               False
      5 2023-12-22 2024-12-19           250        14               64   179.282868   128      155.404721 1.888684e-03          0.100046         0.359907       True        1.133210e-02                True
      6 2024-12-20 2025-12-19           250        14               64   450.557766   128      155.404721 1.691281e-37          0.251427         0.747190       True        1.014769e-36                True

Summary
------------------------------------------------
Windows tested: 6
Significant windows: 4
Significant after Bonferroni: 4
