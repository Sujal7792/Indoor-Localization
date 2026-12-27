"""
localization.py  -  Step 10: Locate the target from its distances to several anchors
Each anchor i at position a_i measures a distance d_i to the target p:
        || p - a_i || = d_i
1. Linear least squares (LS): subtract the first equation from the others
   -> the p^2 terms cancel -> a linear system A p = b  (quick first guess)
2. Gauss-Newton (GN): start from the LS answer and repeatedly correct p
   so that the predicted distances match the measured ones (more accurate)
"""
import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("plots", exist_ok=True)

ROOM = (10.0, 8.0)                                       # room size (m)
ANCHORS = np.array([[0, 0], [10, 0], [10, 8], [0, 8]], dtype=float)


def locate_ls(anchors, d):
    """Linear least squares position estimate."""
    a0, d0 = anchors[0], d[0]
    A = 2 * (anchors[1:] - a0)
    b = (np.sum(anchors[1:] ** 2, axis=1) - np.sum(a0 ** 2)) - (d[1:] ** 2 - d0 ** 2)
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    return p


def locate_gn(anchors, d, p0, iters=10):
    """Gauss-Newton refinement starting from p0."""
    p = p0.astype(float).copy()
    for _ in range(iters):
        diff = p - anchors                               # vectors anchor -> p
        rng_pred = np.linalg.norm(diff, axis=1)          # predicted distances
        r = rng_pred - d                                 # residuals
        J = diff / rng_pred[:, None]                     # Jacobian (unit vectors)
        step, *_ = np.linalg.lstsq(J, r, rcond=None)
        p = p - step
        if np.linalg.norm(step) < 1e-6:
            break
    return p


def locate(anchors, d):
    """Full method: LS first guess, then Gauss-Newton."""
    return locate_gn(anchors, d, locate_ls(anchors, d))


def measure_ranges(p, anchors, sigma, rng):
    """True distances to each anchor plus ranging error (std sigma, m)."""
    return np.linalg.norm(anchors - p, axis=1) + rng.normal(0, sigma, len(anchors))


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    target = np.array([3.5, 5.2])
    sigma = 0.05                                         # 5 cm ranging error

    d = measure_ranges(target, ANCHORS, sigma, rng)
    p_ls = locate_ls(ANCHORS, d)
    p_gn = locate_gn(ANCHORS, d, p_ls)

    print("Anchors (m)      :", ANCHORS.tolist())
    print("True target      :", target.tolist())
    print("Measured ranges  :", np.round(d, 3).tolist(), "m  (ranging error std 5 cm)")
    print(f"LS estimate      : ({p_ls[0]:.3f}, {p_ls[1]:.3f})   error {np.linalg.norm(p_ls - target)*100:.2f} cm")
    print(f"Gauss-Newton     : ({p_gn[0]:.3f}, {p_gn[1]:.3f})   error {np.linalg.norm(p_gn - target)*100:.2f} cm")

    # repeat 2000 times at the same target
    e_ls, e_gn = [], []
    for _ in range(2000):
        dd = measure_ranges(target, ANCHORS, sigma, rng)
        pl = locate_ls(ANCHORS, dd)
        e_ls.append(np.linalg.norm(pl - target))
        e_gn.append(np.linalg.norm(locate_gn(ANCHORS, dd, pl) - target))
    print(f"\nOver 2000 trials : LS RMSE = {np.sqrt(np.mean(np.square(e_ls)))*100:.2f} cm,"
          f"  Gauss-Newton RMSE = {np.sqrt(np.mean(np.square(e_gn)))*100:.2f} cm")

    # ---------- plot ----------
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.add_patch(plt.Rectangle((0, 0), *ROOM, fill=False, lw=2))
    th = np.linspace(0, 2 * np.pi, 400)
    for i, (a, r) in enumerate(zip(ANCHORS, d)):
        ax.plot(a[0] + r * np.cos(th), a[1] + r * np.sin(th), lw=0.8, alpha=0.6)
        ax.plot(*a, "k^", ms=12)
        ax.annotate(f"A{i+1}", a, textcoords="offset points", xytext=(8, 6))
    ax.plot(*target, "g*", ms=16, label="true target")
    ax.plot(*p_ls, "bs", ms=7, mfc="none", label="LS estimate")
    ax.plot(*p_gn, "rx", ms=10, mew=2, label="Gauss-Newton estimate")
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1, 9)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Plot 6: Locating the target with 4 anchors")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.savefig("plots/plot6_localization.png", dpi=150)
    print("\nPlot saved in the 'plots' folder.")
    plt.show()