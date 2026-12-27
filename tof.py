"""
tof.py  -  Step 4: Time-of-Flight estimation by cross-correlation
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate, correlation_lags
from signals import make_chirp, C
from channel import channel


def estimate_tof(y, x, fs):
    """
    Estimate the arrival time of the known chirp x inside the received signal y.
    1. Cross-correlate y with x (matched filter).
    2. Find the sample with the largest correlation (coarse delay).
    3. Fit a parabola through the peak and its two neighbours (fine delay).
    Returns: tau_hat (seconds), lags (samples), corr_mag (correlation magnitude)
    """
    corr = correlate(y, x, mode="full", method="fft")
    lags = correlation_lags(len(y), len(x), mode="full")
    mag = np.abs(corr)

    k = np.argmax(mag)                      # coarse peak (whole samples)
    a, b, c = mag[k - 1], mag[k], mag[k + 1]
    delta = 0.5 * (a - c) / (a - 2 * b + c)  # fractional correction (-0.5 ... +0.5)

    tau_hat = (lags[k] + delta) / fs
    return tau_hat, lags, mag


if __name__ == "__main__":
    fs = 1e9
    B = 50e6
    T = 1e-6
    d = 10.0       # true distance (m)
    snr_db = 10

    t, x = make_chirp(B, T, fs)
    rng = np.random.default_rng(1)
    y = channel(x, fs, d, snr_db, rng)

    tau_hat, lags, mag = estimate_tof(y, x, fs)
    d_hat = C * tau_hat

    print("True distance      :", d, "m")
    print("True delay         :", round(d / C * 1e9, 3), "ns")
    print("Estimated delay    :", round(tau_hat * 1e9, 3), "ns")
    print("Estimated distance :", round(d_hat, 3), "m")
    print("Error              :", round((d_hat - d) * 100, 2), "cm")

    dist_axis = lags / fs * C          # convert lag (samples) to distance (m)
    mag_db = 20 * np.log10(mag / mag.max())

    fig, ax = plt.subplots(2, 1, figsize=(8, 7))
    ax[0].plot(dist_axis, mag_db)
    ax[0].set_xlim(-100, 150)
    ax[0].set_ylim(-40, 3)
    ax[0].set_title("Cross-correlation output (matched filter)")
    ax[0].set_xlabel("distance (m)")
    ax[0].set_ylabel("magnitude (dB)")

    ax[1].plot(dist_axis, mag / mag.max(), ".-")
    ax[1].set_xlim(d - 8, d + 8)
    ax[1].set_title("Zoom on the peak")
    ax[1].set_xlabel("distance (m)")
    ax[1].set_ylabel("normalised magnitude")

    for a in ax:
        a.axvline(d, color="g", ls="--", label=f"true = {d:.2f} m")
        a.axvline(d_hat, color="r", ls=":", label=f"estimate = {d_hat:.2f} m")
        a.grid(True)
        a.legend(loc="upper right")
    plt.tight_layout()
    plt.show()