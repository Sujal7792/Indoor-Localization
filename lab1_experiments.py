"""
lab1_experiments.py  -  Step 5: How does ToF accuracy depend on SNR and bandwidth?
Monte Carlo: repeat the measurement many times (random noise, random distance)
and compute the RMSE (root-mean-square error) of the estimated distance.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal.windows import tukey
from signals import make_chirp, C
from channel import channel
from tof import estimate_tof

FS = 1e9          # sampling rate (Hz)
T = 1e-6          # chirp length (s)
TRIALS = 300      # measurements per point
rng = np.random.default_rng(2026)
os.makedirs("plots", exist_ok=True)


def tx_chirp(B):
    """Chirp with smoothed start/end (10% Tukey taper), like a real transmitter,
    so that its spectrum stays inside the band B."""
    t, x = make_chirp(B, T, FS)
    return x * tukey(len(x), 0.1)


def rms_bandwidth(x):
    """RMS bandwidth beta (Hz) of a signal, computed from its spectrum."""
    X = np.fft.fft(x, 16 * len(x))
    f = np.fft.fftfreq(len(X), 1 / FS)
    P = np.abs(X) ** 2
    return np.sqrt(np.sum(f ** 2 * P) / np.sum(P))


def crlb_tof(B, snr_db):
    """
    Cramer-Rao lower bound on the distance error (m):
        sigma_d >= c / (2*sqrt(2)*pi*beta*sqrt(E/N0)),   E/N0 = N * SNR
    beta = RMS bandwidth, N = number of samples in the chirp.
    """
    x = tx_chirp(B)
    snr = 10 ** (np.asarray(snr_db) / 10)
    return C / (2 * np.sqrt(2) * np.pi * rms_bandwidth(x) * np.sqrt(len(x) * snr))


def rmse_tof(B, snr_db, trials=TRIALS):
    """Run many ToF measurements and return the RMSE of distance (m)."""
    x = tx_chirp(B)
    n_out = len(x) + 200                        # room for delays up to ~60 m
    errors = []
    for _ in range(trials):
        d = rng.uniform(1, 30)                  # random true distance (m)
        y = channel(x, FS, d, snr_db, rng, n_out)
        tau_hat, _, _ = estimate_tof(y, x, FS)
        errors.append(C * tau_hat - d)
    return np.sqrt(np.mean(np.square(errors)))


# ---------------- Experiment 1: error vs SNR ----------------
B = 50e6
snr_list = np.arange(-30, 21, 5)
rmse_snr = []
print("Experiment 1: RMSE vs SNR  (B = 50 MHz)")
print(" SNR (dB) | RMSE (cm) | CRLB (cm)")
for snr_db in snr_list:
    r = rmse_tof(B, snr_db)
    rmse_snr.append(r)
    print(f" {snr_db:8d} | {r*100:9.2f} | {crlb_tof(B, snr_db)*100:9.2f}")

plt.figure(figsize=(7, 4.5))
plt.semilogy(snr_list, np.array(rmse_snr) * 100, "o-", label="simulation (RMSE)")
plt.semilogy(snr_list, crlb_tof(B, snr_list) * 100, "k--", label="theory (CRLB)")
plt.xlabel("SNR (dB)")
plt.ylabel("distance error (cm)")
plt.title("Plot 1: ToF ranging error vs SNR (B = 50 MHz)")
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("plots/plot1_error_vs_snr.png", dpi=150)

# ---------------- Experiment 2: error vs bandwidth ----------------
snr_db = 0
B_list = np.array([10e6, 20e6, 50e6, 100e6, 200e6, 500e6])
rmse_bw, crlb_bw = [], []
print("\nExperiment 2: RMSE vs bandwidth  (SNR = 0 dB)")
print(" B (MHz) | resolution c/2B (m) | RMSE (cm) | CRLB (cm)")
for B in B_list:
    r = rmse_tof(B, snr_db)
    cb = crlb_tof(B, snr_db)
    rmse_bw.append(r)
    crlb_bw.append(cb)
    print(f" {B/1e6:7.0f} | {C/(2*B):19.2f} | {r*100:9.2f} | {cb*100:9.2f}")

plt.figure(figsize=(7, 4.5))
plt.loglog(B_list / 1e6, np.array(rmse_bw) * 100, "o-", label="simulation (RMSE)")
plt.loglog(B_list / 1e6, np.array(crlb_bw) * 100, "k--", label="theory (CRLB)")
plt.xlabel("bandwidth B (MHz)")
plt.ylabel("distance error (cm)")
plt.title("Plot 2: ToF ranging error vs bandwidth (SNR = 0 dB)")
plt.grid(True, which="both", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("plots/plot2_error_vs_bandwidth.png", dpi=150)

print("\nPlots saved in the 'plots' folder.")
plt.show()