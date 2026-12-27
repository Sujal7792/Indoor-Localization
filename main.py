"""
main.py  -  Step 12: End-to-end demo of the complete indoor localization system
For every position of a moving target and every anchor:
  1. Indoor channel   : direct path + one wall reflection, SNR falls with distance
  2. ToF              : 100 MHz chirp, first-path detection           (Steps 2-4, 9)
  3. DS-TWR           : 3 messages, each device has its own drifting clock (Step 6)
  4. Hybrid           : 80 phase tones refine the DS-TWR distance         (Steps 7-8)
  5. Localization     : least squares + Gauss-Newton with 4 anchors      (Step 10)
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal.windows import tukey
from signals import make_chirp, C
from twr import Clock
from multipath import multipath_channel, estimate_tof_first_path
from phase import tone_frequencies
from hybrid import hybrid_range
from localization import locate, ANCHORS, ROOM

os.makedirs("plots", exist_ok=True)
rng = np.random.default_rng(12)
FS, T, B = 1e9, 1e-6, 100e6
X = make_chirp(B, T, FS)[1] * tukey(int(T * FS), 0.1)
F = tone_frequencies()
N_OUT = len(X) + 200
LIVE = True                        # draw the estimates one by one


def snr_for(d):
    """SNR drops with distance (free-space style): 30 dB at 1 m, 10 dB at 10 m."""
    return 30 - 20 * np.log10(max(d, 0.5))


def make_link(d):
    """Multipath for one anchor-target link: direct path + one weaker reflection."""
    return [(d, 1.0, 0.0),
            (d + rng.uniform(1, 6), rng.uniform(0.2, 0.6), rng.uniform(0, 2 * np.pi))]


def rx_timestamp_error(paths, snr_db):
    """Run the chirp through the channel and return the ToF timing error (s)."""
    y = multipath_channel(X, paths, snr_db, rng, N_OUT)
    return estimate_tof_first_path(y, X, FS)[0] - paths[0][0] / C


def ds_twr(paths, snr_db, t_reply=1e-3):
    """DS-TWR between anchor A and tag B with real clocks and real ToF errors."""
    tau = paths[0][0] / C
    A = Clock(rng.uniform(-20, 20), rng.uniform(0, 1))
    Bc = Clock(rng.uniform(-20, 20), rng.uniform(0, 1))
    TA0 = A.local(0.0)
    TB1 = Bc.local(tau + rx_timestamp_error(paths, snr_db))
    TB2 = TB1 + t_reply
    TA3 = A.local(Bc.true(TB2) + tau + rx_timestamp_error(paths, snr_db))
    TA4 = TA3 + t_reply
    TB5 = Bc.local(A.true(TA4) + tau + rx_timestamp_error(paths, snr_db))
    r1, p1, r2, p2 = TA3 - TA0, TB2 - TB1, TB5 - TB2, TA4 - TA3
    return C * (r1 * r2 - p1 * p2) / (r1 + r2 + p1 + p2)


def tone_phases(paths, snr_db):
    """Round-trip phases of the 80 tones through the multipath channel."""
    H = sum(a * np.exp(1j * ph) * np.exp(1j * 4 * np.pi * F * d / C) for d, a, ph in paths)
    s = 10 ** (snr_db / 10)
    H = H + np.sqrt(1 / (2 * s)) * (rng.standard_normal(len(F)) + 1j * rng.standard_normal(len(F)))
    return np.angle(H)


# target walks a loop through the room
t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
path = np.c_[5 + 3.2 * np.cos(t), 4 + 2.4 * np.sin(2 * t) * 0.9 + 0.6 * np.sin(t)]

fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
ax[0].add_patch(plt.Rectangle((0, 0), *ROOM, fill=False, lw=2))
ax[0].plot(ANCHORS[:, 0], ANCHORS[:, 1], "k^", ms=13, label="anchors")
ax[0].plot(*np.vstack([path, path[:1]]).T, "g-", lw=1.5, label="true path")
ax[0].set_xlim(-0.8, ROOM[0] + 0.8)
ax[0].set_ylim(-0.8, ROOM[1] + 0.8)
ax[0].set_aspect("equal")
ax[0].set_xlabel("x (m)")
ax[0].set_ylabel("y (m)")
ax[0].set_title("Plot 9: End-to-end tracking of a moving target")
ax[0].grid(True, alpha=0.3)
if LIVE:
    plt.ion()

est_tof, est_hyb = [], []
for k, p in enumerate(path):
    r_tof, r_hyb = [], []
    for a in ANCHORS:
        d = np.linalg.norm(p - a)
        paths, snr = make_link(d), snr_for(d)
        d_twr = ds_twr(paths, snr)
        r_tof.append(d_twr)
        r_hyb.append(hybrid_range(F, tone_phases(paths, snr), d_twr)[0])
    est_tof.append(locate(ANCHORS, np.array(r_tof)))
    est_hyb.append(locate(ANCHORS, np.array(r_hyb)))
    if LIVE:
        ax[0].plot(*est_tof[-1], "bo", ms=4, mfc="none")
        ax[0].plot(*est_hyb[-1], "rx", ms=6)
        plt.pause(0.05)

est_tof, est_hyb = np.array(est_tof), np.array(est_hyb)
e_tof = np.linalg.norm(est_tof - path, axis=1) * 100
e_hyb = np.linalg.norm(est_hyb - path, axis=1) * 100

if not LIVE:
    ax[0].plot(*est_tof.T, "bo", ms=4, mfc="none")
    ax[0].plot(*est_hyb.T, "rx", ms=6)
ax[0].plot([], [], "bo", ms=4, mfc="none", label="estimate: DS-TWR ToF")
ax[0].plot([], [], "rx", ms=6, label="estimate: hybrid ToF + phase")
ax[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)

ax[1].plot(e_tof, "bo-", ms=4, mfc="none", label=f"DS-TWR ToF  (RMSE {np.sqrt(np.mean(e_tof**2)):.1f} cm)")
ax[1].plot(e_hyb, "rx-", ms=5, label=f"Hybrid ToF + phase  (RMSE {np.sqrt(np.mean(e_hyb**2)):.1f} cm)")
ax[1].set_xlabel("position number along the path")
ax[1].set_ylabel("position error (cm)")
ax[1].set_title("Position error at each point")
ax[1].grid(True, alpha=0.4)
ax[1].legend()
plt.tight_layout()
plt.savefig("plots/plot9_end_to_end.png", dpi=150)

print("End-to-end system: 4 anchors, 40 target positions, multipath + clock drift + noise")
print(f"DS-TWR ToF   : RMSE {np.sqrt(np.mean(e_tof**2)):5.1f} cm, median {np.median(e_tof):5.1f} cm, worst {e_tof.max():5.1f} cm")
print(f"Hybrid       : RMSE {np.sqrt(np.mean(e_hyb**2)):5.1f} cm, median {np.median(e_hyb):5.1f} cm, worst {e_hyb.max():5.1f} cm")
print("\nPlot saved in the 'plots' folder.")
if LIVE:
    plt.ioff()
plt.show()