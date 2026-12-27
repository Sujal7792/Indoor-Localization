"""
phase.py  -  Step 7: Phase-based ranging with several carrier frequencies
A tone at frequency f travels to the target and back (2d). Its phase rotates by
    phi = 4*pi*f*d / c   (mod 2*pi)
Measuring phi at many frequencies f_k = f0 + k*df, the SLOPE of phase vs
frequency gives the distance:   d = c * slope / (4*pi)
"""
import numpy as np
import matplotlib.pyplot as plt

C = 3e8


def tone_frequencies(f0=2.402e9, df=1e6, K=80):
    """K tones starting at f0, spaced df apart (like Bluetooth Channel Sounding)."""
    return f0 + df * np.arange(K)


def measure_phases(d, f, snr_db, rng):
    """
    Simulate the round-trip phase measured at each tone, with receiver noise.
    Each tone is received as a unit phasor exp(j*phi) plus complex noise.
    Returns the measured (wrapped) phases in [-pi, pi).
    """
    phi_true = 4 * np.pi * f * d / C
    snr = 10 ** (snr_db / 10)
    noise = np.sqrt(1 / (2 * snr)) * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f)))
    H = np.exp(1j * phi_true) + noise
    return np.angle(H)


def estimate_phase_range(f, phi):
    """
    Unwrap the phases and fit a straight line phi = a*f + b.
    Distance = c * a / (4*pi). The unambiguous range is c / (2*df).
    """
    phi_un = np.unwrap(phi)
    slope, intercept = np.polyfit(f, phi_un, 1)
    d_hat = C * slope / (4 * np.pi)
    df = f[1] - f[0]
    d_max = C / (2 * df)
    return d_hat % d_max, phi_un, slope, intercept


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    f = tone_frequencies()          # 80 tones, 2.402 ... 2.481 GHz, 1 MHz apart
    df = f[1] - f[0]
    d = 10.0                        # true distance (m)
    snr_db = 20                     # SNR per tone (dB)

    phi = measure_phases(d, f, snr_db, rng)
    d_hat, phi_un, slope, b = estimate_phase_range(f, phi)

    print("Number of tones     :", len(f))
    print("Frequency range     :", f[0] / 1e9, "-", round(f[-1] / 1e9, 3), "GHz")
    print("Tone spacing        :", df / 1e6, "MHz")
    print("Unambiguous range   : c / (2*df) =", C / (2 * df), "m")
    print("Wavelength / 2      :", round(C / f[0] / 2 * 100, 2), "cm")
    print("True distance       :", d, "m")
    print(f"Estimated distance  : {d_hat:.4f} m   (error {(d_hat - d)*100:+.2f} cm)")

    # ambiguity demo: a target 150 m further away gives the same phases
    d_far = d + C / (2 * df)
    phi_far = measure_phases(d_far, f, snr_db, rng)
    d_far_hat = estimate_phase_range(f, phi_far)[0]
    print(f"\nAmbiguity: true {d_far:.1f} m  ->  estimated {d_far_hat:.2f} m  (wrapped by {C/(2*df):.0f} m)")

    fx = (f - f[0]) / 1e6           # frequency offset in MHz for plotting
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))
    ax[0].plot(fx, phi, ".-")
    ax[0].set_title("Measured phase at each tone (wrapped between -pi and pi)")
    ax[0].set_xlabel("frequency offset from 2.402 GHz (MHz)")
    ax[0].set_ylabel("phase (rad)")

    ax[1].plot(fx, phi_un - phi_un[0], ".", label="unwrapped phase")
    ax[1].plot(fx, slope * (f - f[0]) + (b + slope * f[0] - phi_un[0]), "r-",
               label=f"straight-line fit -> d = {d_hat:.3f} m")
    ax[1].set_title("Unwrapped phase: the slope gives the distance")
    ax[1].set_xlabel("frequency offset from 2.402 GHz (MHz)")
    ax[1].set_ylabel("phase (rad)")
    ax[1].legend()
    for a in ax:
        a.grid(True)
    plt.tight_layout()
    plt.show()