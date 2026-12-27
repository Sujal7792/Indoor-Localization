"""
phase_track.py  -  SDR Step 2: distance change from the measured carrier phase
Reads the file recorded by sdr_step2_phase.grc (complex64, 10 000 samples/s).

The received tone = (moving part, whose phase turns once per 12.3 cm of movement)
                  + (constant part: Tx->Rx leakage inside the Pluto/cables and
                     reflections from fixed objects).
The constant part shifts the centre of the circle the phasor draws. We find that
centre with a least-squares circle fit and measure the angle around it.

Usage:
  python phase_track.py phase_run2.dat 0.50 0.55 0.60 0.65 0.70 0.75 0.80
  python phase_track.py phase_run1.dat 0.50 0.55 0.60 0.65 0.70 0.75 0.80 --skip 150
      --skip S : ignore the first S seconds of the recording
      --end  E : ignore everything after E seconds
      --raw    : use the raw phase (no circle fit) for the final table and Plot 10
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

C = 3e8
F_RF = 2.44e9 + 125e3          # LO + tone offset
LAM = C / F_RF                 # wavelength = 12.3 cm
FS_FILE = 10_000               # samples per second in the file
FS_OUT = 100                   # averaged down to 100 points per second
MERGE_M = 0.03                 # pauses closer than 3 cm in level count as one position

# ---------- arguments ----------
args, skip, end, use_raw = [], 0.0, None, False
it = iter(sys.argv[1:])
for a in it:
    if a == "--skip":
        skip = float(next(it))
    elif a == "--end":
        end = float(next(it))
    elif a == "--raw":
        use_raw = True
    else:
        args.append(a)
fname = args[0] if args else "phase_run1.dat"
true_pos = np.array([float(v) for v in args[1:]]) if len(args) > 1 else None
os.makedirs("plots", exist_ok=True)

# ---------- load and average ----------
x = np.fromfile(fname, dtype=np.complex64)
if x.size < 2 * FS_FILE:
    sys.exit(f"File too short ({x.size} samples). Record for at least a few seconds.")
n = FS_FILE // FS_OUT
x = x[: (len(x) // n) * n].reshape(-1, n).mean(axis=1)
t_all = np.arange(len(x)) / FS_OUT
keep = (t_all >= max(skip, 0.5)) & ((t_all <= end) if end else True)
x, t = x[keep], t_all[keep]


def circle_fit(z):
    """Least-squares (Kasa) circle fit: returns centre (complex) and radius."""
    A = np.c_[2 * z.real, 2 * z.imag, np.ones(len(z))]
    b = np.abs(z) ** 2
    (cx, cy, k), *_ = np.linalg.lstsq(A, b, rcond=None)
    c = cx + 1j * cy
    return c, np.sqrt(max(k + abs(c) ** 2, 0))


def to_distance(z):
    phi = np.unwrap(np.angle(z))
    return -(phi - phi[0]) * LAM / (2 * np.pi), phi


centre, radius = circle_fit(x)
d_raw, phi_raw = to_distance(x)
d_fit, phi_fit = to_distance(x - centre)

print(f"File              : {fname}")
print(f"Analysed          : {t[0]:.1f} s to {t[-1]:.1f} s ({t[-1] - t[0]:.1f} s)")
print(f"Wavelength        : {LAM * 100:.2f} cm  (one full phase turn = {LAM * 100:.2f} cm)")
print(f"Signal amplitude  : min {np.abs(x).min():.3f}, max {np.abs(x).max():.3f}")
print(f"Constant part     : {abs(centre):.3f}   Moving part (circle radius): {radius:.3f}")
if abs(centre) > radius:
    print("  -> the constant part is STRONGER than the moving part: raw phase under-counts the movement.")
    print("     Using the circle-centred phase fixes this.")
small = np.abs(x - centre) < 0.2 * radius
if small.mean() > 0.05:
    print(f"WARNING: {100 * small.mean():.0f}% of samples are close to the circle centre (deep fades);")
    print("         the phase is unreliable there. Try a cleaner run (nobody moving nearby).")
jumps = np.where(np.abs(np.diff(phi_fit)) > 1.5)[0]
if len(jumps):
    print(f"WARNING: {len(jumps)} sudden phase jumps (first at t = {t[jumps[0]]:.1f} s).")

# ---------- find the pauses (antenna standing still for at least 2 s) ----------
def find_pauses(d):
    win = FS_OUT // 2
    speed = np.abs(np.convolve(np.gradient(d) * FS_OUT, np.ones(win) / win, mode="same"))
    still = speed < 0.01                       # slower than 1 cm/s
    holds, i = [], 0
    while i < len(still):
        if still[i]:
            j = i
            while j < len(still) and still[j]:
                j += 1
            if j - i >= 2 * FS_OUT and j - win > i + win:
                holds.append((i + win, j - win))
            i = j
        else:
            i += 1
    # merge neighbouring pauses at the same position (antenna not moved in between)
    merged = []
    for a, b in holds:
        if merged and abs(np.median(d[a:b]) - np.median(d[merged[-1][0]:merged[-1][1]])) < MERGE_M:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return merged, np.array([np.median(d[a:b]) for a, b in merged])


def compare(name, d):
    holds, hold_d = find_pauses(d)
    print(f"\n=== {name}: {len(holds)} pauses found")
    if true_pos is None or not len(holds):
        return holds, hold_d, None
    k = min(len(hold_d), len(true_pos))
    if len(hold_d) != len(true_pos):
        print(f"NOTE: {len(hold_d)} pauses but {len(true_pos)} positions; comparing the first {k}.")
        print("      (Use --skip / --end to cut away waiting time, or record a shorter run.)")
    meas = true_pos[0] + (hold_d[:k] - hold_d[0])
    err = (meas - true_pos[:k]) * 100
    print(" tape position (m) | measured (m) | error (cm)")
    for tp, m, e in zip(true_pos[:k], meas, err):
        print(f" {tp:17.3f} | {m:12.3f} | {e:+10.2f}")
    if k > 1:
        print(f" RMS error over the moved positions: {np.sqrt(np.mean(err[1:] ** 2)):.2f} cm")
    return holds, hold_d, (k, meas)


r_raw = compare("Raw phase", d_raw)
r_fit = compare("Circle-centred phase (constant part removed)", d_fit)
holds, hold_d, res = r_raw if use_raw else r_fit
print("\nPlot 10 uses the", "RAW phase" if use_raw else "CIRCLE-CENTRED phase", "(add --raw to switch)" if not use_raw else "")

# ---------- plots ----------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
ax[0].plot(x.real, x.imag, lw=0.5, label="received")
th = np.linspace(0, 2 * np.pi, 200)
ax[0].plot(centre.real + radius * np.cos(th), centre.imag + radius * np.sin(th), "r--", lw=1, label="fitted circle")
ax[0].plot(centre.real, centre.imag, "r+", ms=12)
ax[0].plot(0, 0, "k+", ms=12)
ax[0].set_aspect("equal")
ax[0].set_xlabel("I")
ax[0].set_ylabel("Q")
ax[0].set_title("Received phasor (+ = origin, red + = fitted centre)")
ax[0].legend(fontsize=8)

ax[1].plot(t, d_raw * 100, color="0.6", lw=0.8, label="raw phase")
ax[1].plot(t, d_fit * 100, lw=1, label="circle-centred phase")
for (a, b), hd in zip(holds, hold_d):
    ax[1].hlines(hd * 100, t[a], t[b - 1], colors="r", lw=3)
ax[1].set_xlabel("time (s)")
ax[1].set_ylabel("distance change (cm)")
ax[1].set_title("Distance change from carrier phase")
ax[1].legend(fontsize=8)

if res:
    k, meas = res
    ax[2].plot(true_pos[:k], meas, "o-", label="measured (phase)")
    ax[2].plot(true_pos[:k], true_pos[:k], "k--", label="ideal")
    ax[2].set_xlabel("tape position (m)")
    ax[2].set_ylabel("measured position (m)")
    ax[2].legend()
else:
    ax[2].plot(t, np.abs(x - centre))
    ax[2].set_xlabel("time (s)")
    ax[2].set_ylabel("moving-part amplitude")
ax[2].set_title("Plot 10: phase ranging on real hardware" + (" (raw phase)" if use_raw else ""))
for a in ax:
    a.grid(True, alpha=0.4)
plt.tight_layout()
out = "plots/plot10_" + os.path.splitext(os.path.basename(fname))[0] + ("_raw" if use_raw else "") + ".png"
plt.savefig(out, dpi=150)
print(f"\nPlot saved: {out}")
plt.show()
