"""
signals.py  -  Step 2: the ranging signal (a linear chirp)
"""
import numpy as np
import matplotlib.pyplot as plt

C = 3e8  # speed of light (m/s)


def make_chirp(B, T, fs):
    """
    Complex baseband linear chirp.
    B  : bandwidth in Hz (frequency sweeps from -B/2 to +B/2)
    T  : duration in seconds
    fs : sampling rate in Hz (must be larger than B)
    Returns the time axis t and the chirp samples x.
    """
    n = int(round(T * fs))            # number of samples
    t = np.arange(n) / fs             # time axis (s)
    k = B / T                         # sweep rate (Hz per second)
    x = np.exp(1j * np.pi * k * (t - T / 2) ** 2)
    return t, x


if __name__ == "__main__":
    fs = 1e9      # 1 GHz sampling rate
    B = 50e6      # 50 MHz bandwidth
    T = 1e-6      # 1 microsecond long

    t, x = make_chirp(B, T, fs)

    print("Number of samples :", len(x))
    print("Bandwidth         :", B / 1e6, "MHz")
    print("Duration          :", T * 1e6, "us")
    print("Range resolution  : c / 2B =", round(C / (2 * B), 2), "m")

    # instantaneous frequency = derivative of phase / (2*pi)
    inst_f = np.diff(np.unwrap(np.angle(x))) * fs / (2 * np.pi)

    # spectrum
    X = np.fft.fftshift(np.fft.fft(x, 8192))
    f = np.fft.fftshift(np.fft.fftfreq(8192, 1 / fs))
    X_db = 20 * np.log10(np.abs(X) / np.abs(X).max() + 1e-12)

    fig, ax = plt.subplots(3, 1, figsize=(8, 8))
    ax[0].plot(t * 1e6, x.real)
    ax[0].set_title("Chirp signal (real part)")
    ax[0].set_xlabel("time (us)")
    ax[0].set_ylabel("amplitude")

    ax[1].plot(t[1:] * 1e6, inst_f / 1e6)
    ax[1].set_title("Frequency changes linearly with time")
    ax[1].set_xlabel("time (us)")
    ax[1].set_ylabel("frequency (MHz)")

    ax[2].plot(f / 1e6, X_db)
    ax[2].set_xlim(-100, 100)
    ax[2].set_ylim(-60, 5)
    ax[2].set_title("Spectrum: energy spread over the 50 MHz band")
    ax[2].set_xlabel("frequency (MHz)")
    ax[2].set_ylabel("magnitude (dB)")

    for a in ax:
        a.grid(True)
    plt.tight_layout()
    plt.show()