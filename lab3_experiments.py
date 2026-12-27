"""
lab3_experiments.py  -  Step 11: Positioning accuracy across the whole room
 - Plot 7: error heat-maps for 3 anchor layouts (same 5 cm ranging error)
 - Plot 8: error CDF for 3, 4 and 6 anchors
GDOP (geometric dilution of precision): position error ~ GDOP x ranging error.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from localization import locate, measure_ranges, ROOM

os.makedirs("plots", exist_ok=True)
rng = np.random.default_rng(8)
SIGMA = 0.05                       # ranging error std (m)

LAYOUTS = {
    "4 anchors in corners": np.array([[0, 0], [10, 0], [10, 8], [0, 8]], float),
    "3 anchors": np.array([[0, 0], [10, 0], [0, 8]], float),
    "4 anchors bunched in one corner": np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float),
}
SIX = np.array([[0, 0], [5, 0], [10, 0], [10, 8], [5, 8], [0, 8]], float)


def gdop(p, anchors):
    """GDOP at point p: sqrt(trace((H^T H)^-1)), H = unit vectors anchor -> p."""
    diff = p - anchors
    H = diff / np.linalg.norm(diff, axis=1)[:, None]
    return np.sqrt(np.trace(np.linalg.inv(H.T @ H)))


def rmse_at(p, anchors, trials):
    """Simulated position RMSE (m) at point p."""
    e = [np.linalg.norm(locate(anchors, measure_ranges(p, anchors, SIGMA, rng)) - p) for _ in range(trials)]
    return np.sqrt(np.mean(np.square(e)))


# ---------------- Plot 7: heat-maps ----------------
xs = np.arange(0.25, ROOM[0], 0.5)
ys = np.arange(0.25, ROOM[1], 0.5)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
print("Plot 7: position RMSE over the room (ranging error 5 cm)")
print(" layout                          | median (cm) | worst (cm) | mean GDOP")
for a, (name, anc) in zip(ax, LAYOUTS.items()):
    E = np.zeros((len(ys), len(xs)))
    G = np.zeros_like(E)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            p = np.array([x, y])
            E[i, j] = rmse_at(p, anc, 40)
            G[i, j] = gdop(p, anc)
    print(f" {name:31s} | {np.median(E)*100:11.1f} | {E.max()*100:10.1f} | {G.mean():9.2f}")
    im = a.imshow(E * 100, origin="lower", extent=[0, ROOM[0], 0, ROOM[1]],
                  cmap="viridis", vmin=0, vmax=30)
    a.plot(anc[:, 0], anc[:, 1], "r^", ms=12, mec="k", clip_on=False)
    a.set_xlim(-0.5, ROOM[0] + 0.5)
    a.set_ylim(-0.5, ROOM[1] + 0.5)
    a.set_title(name)
    a.set_xlabel("x (m)")
    a.set_ylabel("y (m)")
fig.colorbar(im, ax=ax, label="position error RMSE (cm)", shrink=0.9)
fig.suptitle("Plot 7: Position error across the room for different anchor layouts")
plt.savefig("plots/plot7_heatmaps.png", dpi=150, bbox_inches="tight")

# ---------------- Plot 8: CDF for 3 / 4 / 6 anchors ----------------
configs = {"3 anchors": LAYOUTS["3 anchors"],
           "4 anchors (corners)": LAYOUTS["4 anchors in corners"],
           "6 anchors": SIX}
print("\nPlot 8: error over 3000 random target positions")
print(" setup               | RMSE (cm) | median (cm) | 90% of errors below (cm)")
plt.figure(figsize=(7, 4.5))
for name, anc in configs.items():
    err = []
    for _ in range(3000):
        p = rng.uniform([0.2, 0.2], [ROOM[0] - 0.2, ROOM[1] - 0.2])
        err.append(np.linalg.norm(locate(anc, measure_ranges(p, anc, SIGMA, rng)) - p))
    err = np.sort(np.array(err)) * 100
    print(f" {name:19s} | {np.sqrt(np.mean(err**2)):9.2f} | {np.median(err):11.2f} | {np.percentile(err, 90):24.2f}")
    plt.plot(err, np.arange(1, len(err) + 1) / len(err), label=name)
plt.xlim(0, 25)
plt.xlabel("position error (cm)")
plt.ylabel("fraction of positions (CDF)")
plt.title("Plot 8: CDF of position error (ranging error 5 cm)")
plt.grid(True, alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig("plots/plot8_cdf_anchors.png", dpi=150)
print("\nPlots saved in the 'plots' folder.")
plt.show()