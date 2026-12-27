"""
twr.py  -  Step 6: Two-way ranging (TWR) and clock drift
Each device has its own clock that runs slightly fast or slow (drift in ppm)
and starts at a random time (offset). We compare:
  SS-TWR : single-sided two-way ranging  (2 messages)
  DS-TWR : double-sided two-way ranging  (3 messages)
"""
import os
import numpy as np
import matplotlib.pyplot as plt

C = 3e8
os.makedirs("plots", exist_ok=True)


class Clock:
    """Local clock of a device: local_time = (1 + drift) * true_time + offset."""
    def __init__(self, drift_ppm, offset_s):
        self.k = 1 + drift_ppm * 1e-6
        self.offset = offset_s

    def local(self, t_true):
        return self.k * t_true + self.offset

    def true(self, t_local):
        return (t_local - self.offset) / self.k


def twr_measure(d, driftA_ppm, driftB_ppm, t_reply, rng, ts_noise=0.1e-9):
    """
    Simulate one ranging exchange between device A (anchor) and B (tag).
    d         : true distance (m)
    t_reply   : reply delay used by both devices (s), measured on their own clock
    ts_noise  : timing error of each receive timestamp (s), from the ToF estimator
    Returns the distance estimated by SS-TWR and by DS-TWR (m).
    """
    tau = d / C
    A = Clock(driftA_ppm, rng.uniform(0, 1))     # random start time of each clock
    B = Clock(driftB_ppm, rng.uniform(0, 1))
    n = lambda: rng.normal(0, ts_noise)          # receive timestamp error

    # message 1: A -> B (poll)
    t0 = 0.0
    TA0 = A.local(t0)
    TB1 = B.local(t0 + tau + n())
    # message 2: B -> A (response), sent t_reply later on B's clock
    TB2 = TB1 + t_reply
    t2 = B.true(TB2)
    TA3 = A.local(t2 + tau + n())
    # message 3: A -> B (final), sent t_reply later on A's clock
    TA4 = TA3 + t_reply
    t4 = A.true(TA4)
    TB5 = B.local(t4 + tau + n())

    round1, reply1 = TA3 - TA0, TB2 - TB1        # measured by A, by B
    round2, reply2 = TB5 - TB2, TA4 - TA3        # measured by B, by A

    tau_ss = (round1 - reply1) / 2
    tau_ds = (round1 * round2 - reply1 * reply2) / (round1 + round2 + reply1 + reply2)
    return C * tau_ss, C * tau_ds


if __name__ == "__main__":
    rng = np.random.default_rng(7)

    # ---------- single example ----------
    d = 10.0
    dA, dB = +10, -10        # clock drifts (ppm): A runs fast, B runs slow
    t_reply = 1e-3           # 1 ms reply time
    d_ss, d_ds = twr_measure(d, dA, dB, t_reply, rng)
    print("True distance            :", d, "m")
    print("Clock drifts             : A =", dA, "ppm,  B =", dB, "ppm")
    print("Reply time               :", t_reply * 1e3, "ms")
    print(f"SS-TWR estimate          : {d_ss:.3f} m   (error {d_ss - d:+.3f} m)")
    print(f"DS-TWR estimate          : {d_ds:.3f} m   (error {(d_ds - d)*100:+.2f} cm)")

    # ---------- experiment A: error vs clock drift ----------
    trials = 200
    drift_diff = np.arange(0, 41, 4)            # |driftA - driftB| in ppm
    ss_err, ds_err = [], []
    for dd in drift_diff:
        e_ss, e_ds = [], []
        for _ in range(trials):
            dist = rng.uniform(1, 30)
            s, ds_ = twr_measure(dist, +dd / 2, -dd / 2, 1e-3, rng)
            e_ss.append(s - dist)
            e_ds.append(ds_ - dist)
        ss_err.append(np.sqrt(np.mean(np.square(e_ss))))
        ds_err.append(np.sqrt(np.mean(np.square(e_ds))))

    print("\nExperiment A: error vs clock drift (reply time 1 ms)")
    print(" drift difference (ppm) | SS-TWR RMSE (m) | DS-TWR RMSE (cm)")
    for dd, a, b in zip(drift_diff, ss_err, ds_err):
        print(f" {dd:22d} | {a:15.3f} | {b*100:16.2f}")

    # ---------- experiment B: SS-TWR error vs reply time ----------
    reply_list = np.array([0.1, 0.25, 0.5, 1, 2, 5]) * 1e-3
    ss_rep, ds_rep = [], []
    for tr in reply_list:
        e_ss, e_ds = [], []
        for _ in range(trials):
            dist = rng.uniform(1, 30)
            s, ds_ = twr_measure(dist, +10, -10, tr, rng)
            e_ss.append(s - dist)
            e_ds.append(ds_ - dist)
        ss_rep.append(np.sqrt(np.mean(np.square(e_ss))))
        ds_rep.append(np.sqrt(np.mean(np.square(e_ds))))

    print("\nExperiment B: error vs reply time (drift difference 20 ppm)")
    print(" reply time (ms) | SS-TWR RMSE (m) | DS-TWR RMSE (cm)")
    for tr, a, b in zip(reply_list, ss_rep, ds_rep):
        print(f" {tr*1e3:15.2f} | {a:15.3f} | {b*100:16.2f}")

    # ---------- Plot 3 ----------
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].semilogy(drift_diff, ss_err, "o-", label="SS-TWR")
    ax[0].semilogy(drift_diff, ds_err, "s-", label="DS-TWR")
    ax[0].set_xlabel("clock drift difference between devices (ppm)")
    ax[0].set_ylabel("distance error RMSE (m)")
    ax[0].set_title("Error vs clock drift (reply time 1 ms)")

    ax[1].semilogy(reply_list * 1e3, ss_rep, "o-", label="SS-TWR")
    ax[1].semilogy(reply_list * 1e3, ds_rep, "s-", label="DS-TWR")
    ax[1].set_xlabel("reply time (ms)")
    ax[1].set_ylabel("distance error RMSE (m)")
    ax[1].set_title("Error vs reply time (drift difference 20 ppm)")

    for a in ax:
        a.grid(True, which="both", alpha=0.4)
        a.legend()
    fig.suptitle("Plot 3: Effect of clock drift on two-way ranging")
    plt.tight_layout()
    plt.savefig("plots/plot3_twr_clock_drift.png", dpi=150)
    print("\nPlot saved in the 'plots' folder.")
    plt.show()