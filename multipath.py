"""
multipath.py  -  Step 9: Multipath (reflections from walls)
The receiver gets the direct path PLUS delayed copies reflected from walls.
Each path = (distance travelled in m, amplitude, phase shift at reflection).
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate, correlation_lags
from scipy.signal.windows import tukey
from signals import make_chirp, C
from channel import delay_signal, add_noise
from tof import estimate_tof

os.makedirs("plots", exist_ok=True)
FS, T = 1e9, 1e-6


def tx_chirp(B):
    t, x = make_chirp(B, T, FS)
    return x * tukey(len(x), 0.1)


def multipath_channel(x, paths, snr_db, rng, n_out):
    """Received chirp = sum of delayed, scaled copies (one per path) + noise."""
    y = np.zeros(n_out, dtype=complex)
    for dist, amp, ph in paths:
        y += amp * np.exp(1j * ph) * delay_signal(x, FS, dist / C, n_out)
    return add_noise(y, snr_db, np.mean(np.abs(x) ** 2), rng)


def estimate_tof_first_path(y, x, fs, thr=0.4):
    """
    First-path detection: instead of the HIGHEST peak, take the EARLIEST peak
    whose height is at least thr * (highest peak). The direct path always
    arrives first, even when a reflection is stronger.
    """
    corr = correlate(y, x, mode="full", method="fft")
    lags = correlation_lags(len(y), len(x), mode="full")
    mag = np.abs(corr)
    k = np.argmax(mag >= thr * mag.max())          # first sample above threshold
    while mag[k + 1] > mag[k]:                      # climb to the top of that peak
        k += 1
    a, b, c = mag[k - 1], mag[k], mag[k + 1]
    delta = 0.5 * (a - c) / (a - 2 * b + c)
    return (lags[k] + delta) / fs, lags, mag


if __name__ == "__main__":
    rng = np.random.default_rng(5)

    # ---------- Part A: reflection stronger than the direct path ----------
    B, snr_db = 200e6, 20
    paths = [(10.0, 0.6, 0.0),          # direct path, partly blocked (weaker)
             (14.0, 1.0, np.pi / 3)]    # wall reflection, 4 m longer (stronger)
    x = tx_chirp(B)
    y = multipath_channel(x, paths, snr_db, rng, len(x) + 200)
    tau_peak, lags, mag = estimate_tof(y, x, FS)
    tau_first = estimate_tof_first_path(y, x, FS)[0]
    print("Part A: direct path 10 m (amplitude 0.6), reflection 14 m (amplitude 1.0)")
    print(f"Highest-peak ToF      : {C*tau_peak:.3f} m   (error {C*tau_peak - 10:+.3f} m)")
    print(f"First-path ToF        : {C*tau_first:.3f} m   (error {(C*tau_first - 10)*100:+.2f} cm)")

    # ---------- Part B: error vs extra length of one reflection ----------
    snr_db, trials = 30, 100
    extra = np.arange(0, 10.01, 0.25)                # reflection is this much longer (m)
    curves = {"ToF, B = 20 MHz": 20e6, "ToF, B = 50 MHz": 50e6, "ToF, B = 200 MHz": 200e6}
    chirps = {k: tx_chirp(b) for k, b in curves.items()}
    res = {k: [] for k in curves}
    for ex in extra:
        errs = {k: [] for k in res}
        for _ in range(trials):
            d = rng.uniform(3, 20)
            p = [(d, 1.0, 0.0), (d + ex, 0.7, rng.uniform(0, 2 * np.pi))]
            for k, x in chirps.items():
                y = multipath_channel(x, p, snr_db, rng, len(x) + 200)
                errs[k].append(C * estimate_tof(y, x, FS)[0] - d)
        for k in res:
            res[k].append(np.sqrt(np.mean(np.square(errs[k]))))

    print("\nPart B: RMSE (cm) vs extra path length of a reflection (amplitude 0.7, SNR 30 dB)")
    print(" extra (m) | " + " | ".join(f"{k:>11s}" for k in ["B = 20 MHz", "B = 50 MHz", "B = 200 MHz"]))
    for i, ex in enumerate(extra):
        if ex in (0.5, 1, 1.5, 2, 3, 4, 6, 8, 10):
            print(f" {ex:9.1f} | " + " | ".join(f"{res[k][i]*100:11.1f}" for k in res))

    # ---------- plots ----------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    dist_axis = lags / FS * C
    ax[0].plot(dist_axis, mag / mag.max())
    ax[0].axvline(10, color="g", ls="--", label="direct path 10 m")
    ax[0].axvline(14, color="gray", ls=":", label="reflection 14 m")
    ax[0].axvline(C * tau_peak, color="r", ls="-.", label=f"highest peak -> {C*tau_peak:.2f} m")
    ax[0].axvline(C * tau_first, color="b", ls="--", label=f"first path -> {C*tau_first:.2f} m")
    ax[0].axhline(0.4, color="k", lw=0.8, ls=":", label="threshold 0.4")
    ax[0].set_xlim(0, 25)
    ax[0].set_xlabel("distance (m)")
    ax[0].set_ylabel("normalised correlation")
    ax[0].set_title("Correlation with a strong reflection (B = 200 MHz)")
    ax[0].legend(fontsize=8)

    for k, mk in zip(res, ["o-", "s-", "^-"]):
        ax[1].plot(extra, np.array(res[k]) * 100, mk, ms=3, label=k)
    ax[1].set_xlabel("extra path length of the reflection (m)")
    ax[1].set_ylabel("distance error RMSE (cm)")
    ax[1].set_title("Plot 5: Multipath error vs reflection delay")
    ax[1].legend(fontsize=8)
    for a in ax:
        a.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("plots/plot5_multipath.png", dpi=150)
    print("\nPlot saved in the 'plots' folder.")
    plt.show()