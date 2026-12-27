"""
channel.py  -  Step 3: the indoor channel (delay + noise)
"""
import numpy as np
import matplotlib.pyplot as plt
from signals import make_chirp, C


def delay_signal(x, fs, tau, n_out):
    """
    Delay signal x by tau seconds (tau does not need to be a whole number
    of samples). Done in the frequency domain: a delay = a phase shift.
    n_out : length of the output (must be long enough to hold the delayed signal)
    """
    xp = np.zeros(n_out, dtype=complex)
    xp[:len(x)] = x
    f = np.fft.fftfreq(n_out, 1 / fs)
    return np.fft.ifft(np.fft.fft(xp) * np.exp(-2j * np.pi * f * tau))


def add_noise(y, snr_db, signal_power, rng):
    """Add complex white Gaussian noise for a given SNR (in dB)."""
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))
    return y + noise


def channel(x, fs, d, snr_db, rng=None, n_out=None):
    """
    Simple line-of-sight channel: the signal travels distance d (metres),
    so it arrives tau = d / c seconds later, plus noise.
    """
    if rng is None:
        rng = np.random.default_rng()
    tau = d / C
    if n_out is None:
        n_out = len(x) + int(np.ceil(tau * fs)) + 100
    y = delay_signal(x, fs, tau, n_out)
    y = add_noise(y, snr_db, np.mean(np.abs(x) ** 2), rng)
    return y


if __name__ == "__main__":
    fs = 1e9      # sampling rate
    B = 50e6      # bandwidth
    T = 1e-6      # chirp length
    d = 10.0      # true distance (m)
    snr_db = 10   # signal-to-noise ratio (dB)

    t, x = make_chirp(B, T, fs)
    rng = np.random.default_rng(1)
    y = channel(x, fs, d, snr_db, rng)

    tau = d / C
    print("True distance      :", d, "m")
    print("Travel time (tau)  :", round(tau * 1e9, 2), "ns")
    print("Delay in samples   :", round(tau * fs, 2), "samples")
    print("Transmitted length :", len(x), "samples")
    print("Received length    :", len(y), "samples")

    ty = np.arange(len(y)) / fs
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t * 1e9, x.real)
    ax[0].set_title("Transmitted chirp (start)")
    ax[1].plot(ty * 1e9, y.real, color="tab:red")
    ax[1].set_title(f"Received signal: delayed by {tau*1e9:.1f} ns, SNR = {snr_db} dB")
    ax[1].set_xlabel("time (ns)")
    for a in ax:
        a.axvline(0, color="k", ls=":")
        a.axvline(tau * 1e9, color="g", ls="--", label="arrival time tau")
        a.set_xlim(-10, 200)
        a.set_ylabel("amplitude")
        a.grid(True)
    ax[1].legend(loc="upper right")
    plt.tight_layout()
    plt.show()