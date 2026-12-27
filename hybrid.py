"""
hybrid.py  -  Step 8: Hybrid ToF + phase ranging
Stage 1 (coarse): ToF from a chirp      -> robust, but only tens of cm accurate
Stage 2 (fine)  : phases of 80 tones    -> very precise, but ambiguous and
                  fragile at low SNR (unwrapping fails)
Hybrid: search ONLY near the ToF value for the distance that best explains all
measured phases. No unwrapping is needed, so it stays robust at low SNR.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal.windows import tukey
from signals import make_chirp, C
from channel import channel
from tof import estimate_tof
from phase import tone_frequencies, measure_phases, estimate_phase_range

os.makedirs("plots", exist_ok=True)
FS, T = 1e9, 1e-6
B_TOF = 20e6                     # narrowband ToF chirp (20 MHz)


def tof_coarse(d, snr_db, rng):
    """Coarse distance from a 20 MHz chirp (Steps 2-4)."""
    t, x = make_chirp(B_TOF, T, FS)
    x = x * tukey(len(x), 0.1)
    y = channel(x, FS, d, snr_db, rng, len(x) + 200)
    return C * estimate_tof(y, x, FS)[0]


def hybrid_range(f, phi, d_coarse, search=2.0, step=0.001):
    """
    Try every distance from d_coarse - search to d_coarse + search (1 mm steps).
    For each candidate, remove the phase it would cause; the right distance makes
    all 80 tones line up, so the sum of the phasors is largest.
    """
    cand = d_coarse + np.arange(-search, search + step, step)
    H = np.exp(1j * phi)                                   # measured phasors
    model = np.exp(-1j * 4 * np.pi * np.outer(cand, f) / C)
    score = np.abs(model @ H)
    return cand[np.argmax(score)], cand, score / len(f)


if __name__ == "__main__":
    rng = np.random.default_rng(17)
    f = tone_frequencies()

    # ---------- single example at low SNR ----------
    d, snr_db = 10.0, 0
    d_tof = tof_coarse(d, snr_db, rng)
    phi = measure_phases(d, f, snr_db, rng)
    d_ph = estimate_phase_range(f, phi)[0]
    d_hy, cand, score = hybrid_range(f, phi, d_tof)
    print(f"True distance : {d} m,  SNR = {snr_db} dB")
    print(f"ToF only      : {d_tof:8.3f} m   (error {(d_tof - d)*100:+7.2f} cm)")
    print(f"Phase only    : {d_ph:8.3f} m   (error {(d_ph - d)*100:+7.2f} cm)")
    print(f"Hybrid        : {d_hy:8.3f} m   (error {(d_hy - d)*100:+7.2f} cm)")

    # ---------- Monte Carlo: Plot 4 ----------
    trials = 300
    snr_list = np.arange(-10, 31, 5)
    res = {"ToF only (20 MHz chirp)": [], "Phase only (unwrap + slope)": [], "Hybrid ToF + phase": []}
    print("\n SNR (dB) | ToF only (cm) | Phase only (cm) | Hybrid (cm)")
    for s in snr_list:
        e_t, e_p, e_h = [], [], []
        for _ in range(trials):
            dist = rng.uniform(1, 30)
            dt = tof_coarse(dist, s, rng)
            ph = measure_phases(dist, f, s, rng)
            dp = estimate_phase_range(f, ph)[0]
            dh = hybrid_range(f, ph, dt)[0]
            e_t.append(dt - dist)
            e_p.append(dp - dist)
            e_h.append(dh - dist)
        r = [np.sqrt(np.mean(np.square(e))) for e in (e_t, e_p, e_h)]
        for key, val in zip(res, r):
            res[key].append(val)
        print(f" {s:8d} | {r[0]*100:13.2f} | {r[1]*100:15.2f} | {r[2]*100:11.2f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(cand, score)
    ax[0].axvline(d, color="g", ls="--", label=f"true {d:.2f} m")
    ax[0].axvline(d_tof, color="orange", ls=":", label=f"ToF coarse {d_tof:.2f} m")
    ax[0].axvline(d_hy, color="r", ls="-.", label=f"hybrid {d_hy:.3f} m")
    ax[0].set_xlabel("candidate distance (m)")
    ax[0].set_ylabel("phase match score")
    ax[0].set_title(f"Hybrid search around the ToF estimate (SNR {snr_db} dB)")
    ax[0].legend()

    for key, mk in zip(res, ["o-", "s-", "^-"]):
        ax[1].semilogy(snr_list, np.array(res[key]) * 100, mk, label=key)
    ax[1].set_xlabel("SNR (dB)")
    ax[1].set_ylabel("distance error RMSE (cm)")
    ax[1].set_title("Plot 4: ToF vs phase vs hybrid ranging")
    ax[1].legend()
    for a in ax:
        a.grid(True, which="both", alpha=0.4)
    plt.tight_layout()
    plt.savefig("plots/plot4_tof_phase_hybrid.png", dpi=150)
    print("\nPlot saved in the 'plots' folder.")
    plt.show()