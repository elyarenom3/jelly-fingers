"""
simulate_pad.py  -  forward model of the jelly fingertip pad. No hardware needed.

Models the gel as a 2D sheet of resistors with 8 bolt electrodes around a thin membrane
window, driven the way jelly_readout.ino drives it: one electrode pair at a time through
two series resistors, voltage read at all 8 electrodes, both polarities.

  python simulate_pad.py                         signal-size check (how many ADC counts a touch gives)
  python simulate_pad.py --make 300 --stage fresh  --out sim_F00.csv
  python simulate_pad.py --make 300 --stage healed --out sim_F00.csv     (same file, new stage)

The --make files have the same format as the real logs, so I can rehearse train.py on them.
The press model is a toy (a bump of stretch that grows with force). I use it to test code,
never as evidence on the poster.

pip install numpy scipy
"""
import argparse
import itertools

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# ---------- geometry (mm), keep in step with jelly_finger.scad ----------
PAD_L, PAD_W = 44.0, 28.0          # gel footprint
WIN_L, WIN_W = 28.0, 14.0          # membrane window
BOLT_X, BOLT_Y = 18.0, 10.5        # bolt ring half spacing
T_RIM, T_MEM = 4.5, 2.5            # gel thickness on the rim / on the membrane
CELL = 0.5                         # grid size
RHO = 50.0                         # gel resistivity in ohm metres. My guess until I measure it with jf_common.py --watch
RS = 10e3                          # series resistor on each drive pin
VCC, ADC_BITS = 5.0, 14
NAVG = 16                          # matches jelly_readout.ino since 12 Dec (was 4, and 2 before 11 Dec)
GAUGE = 1.5                        # resistance change per unit stretch (Hardman et al. 2022)

ELECTRODES = [(-BOLT_X, -BOLT_Y), (0, -BOLT_Y), (BOLT_X, -BOLT_Y), (BOLT_X, 0),
              (BOLT_X, BOLT_Y), (0, BOLT_Y), (-BOLT_X, BOLT_Y), (-BOLT_X, 0)]
PAIRS = list(itertools.combinations(range(8), 2))


def grid():
    nx, ny = int(round(PAD_L / CELL)), int(round(PAD_W / CELL))
    xs = (np.arange(nx) + 0.5) * CELL - PAD_L / 2
    ys = (np.arange(ny) + 0.5) * CELL - PAD_W / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    window = (np.abs(X) < WIN_L / 2) & (np.abs(Y) < WIN_W / 2)
    sheet_g = np.where(window, T_MEM, T_RIM) * 1e-3 / RHO          # siemens per square
    return X, Y, sheet_g


def solve(sheet_g, X, Y):
    """Returns the differential reading d[pair, electrode] in volts: (a driven high) minus (b driven high)."""
    nx, ny = sheet_g.shape
    n = nx * ny
    idx = np.arange(n).reshape(nx, ny)
    gx = 2 * sheet_g[:-1] * sheet_g[1:] / (sheet_g[:-1] + sheet_g[1:])
    gy = 2 * sheet_g[:, :-1] * sheet_g[:, 1:] / (sheet_g[:, :-1] + sheet_g[:, 1:])
    a = np.concatenate([idx[:-1].ravel(), idx[:, :-1].ravel()])
    b = np.concatenate([idx[1:].ravel(), idx[:, 1:].ravel()])
    g = np.concatenate([gx.ravel(), gy.ravel()])
    for k, (ex, ey) in enumerate(ELECTRODES):                      # cells under each M2 nut share one node
        under = idx[(X - ex) ** 2 + (Y - ey) ** 2 < 2.0 ** 2]
        a = np.concatenate([a, under]); b = np.concatenate([b, np.full(len(under), n + k)])
        g = np.concatenate([g, np.ones(len(under))])
    m = n + 8
    G = sp.coo_matrix((np.concatenate([g, g, -g, -g]),
                       (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))), shape=(m, m)).tocsc()
    keep = np.arange(m) != n                                       # electrode 0 is the reference node
    lu = spla.splu(G[keep][:, keep])
    phi = np.zeros((8, 8))                                         # phi[i, e]: potential at e for 1 A in at i, out at 0
    for i in range(1, 8):
        rhs = np.zeros(m); rhs[n + i] = 1.0
        sol = np.zeros(m); sol[keep] = lu.solve(rhs[keep])
        phi[i] = sol[n:]
    d = np.zeros((len(PAIRS), 8))
    r_pair = np.zeros(len(PAIRS))
    for p, (i, j) in enumerate(PAIRS):
        ph = phi[i] - phi[j]                                       # 1 A from i to j
        r_pair[p] = ph[i] - ph[j]
        cur = VCC / (2 * RS + r_pair[p])
        d[p] = cur * (2 * ph - ph[i] - ph[j])
    return d, r_pair


def features(d):
    feats, span = [], []
    for p, (a, b) in enumerate(PAIRS):
        s = d[p, a] - d[p, b]
        span.append(s / (2 * VCC))
        feats.extend([(d[p, i] - d[p, b]) / s for i in range(8) if i not in (a, b)])
    return np.array(feats), np.array(span)


def press_map(X, Y, x0, y0, force_n):
    """Toy press model: a bump of stretch centred on the contact. Peak and width grow with force."""
    peak = 0.06 * (force_n / 0.5) ** 0.67
    sigma = 3.0 + 2.0 * force_n
    return 1.0 + GAUGE * peak * np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * sigma ** 2))


def scar(X, Y, factor):
    """A cut across the membrane: 8 mm long, 1 mm wide. factor = how much conductance is left."""
    line = (np.abs(X - 4.0) < 0.5) & (np.abs(Y) < 4.0)
    return np.where(line, factor, 1.0)


def to_counts(d, rng, noise=20 * (NAVG / 2) ** 0.5):   # measured on F01, 11 Dec: about 20 counts at NAVG 2
    c = d / VCC * 2 ** ADC_BITS * NAVG
    return np.round(c + rng.normal(0, noise, c.shape))


def make_dataset(n, stage, out, finger, seed):
    from jf_common import Log
    rng = np.random.default_rng(seed)
    X, Y, g0 = grid()
    if stage == "cut":
        g0 = g0 * scar(X, Y, 0.02)
    if stage == "healed":
        g0 = g0 * scar(X, Y, 0.5) / 1.15                           # weak scar, and the pad has dried a little
    log = Log(out)
    d0, _ = solve(g0, X, Y)
    for k in range(n):
        u, v = rng.random(2)
        x0, y0 = (u - 0.5) * WIN_L, (v - 0.5) * WIN_W
        meta = dict(finger=finger, stage=stage, press=seed * 100000 + k, u=u, v=v,
                    x_mm=u * WIN_L, y_mm=v * WIN_W, temp_c=21.0, rh=45.0)
        for _ in range(2):
            log.row(to_counts(d0, rng), t=k, step=0, force_n=0.0, **meta)
        for step, f in enumerate(np.sort(rng.uniform(0.05, 1.0, 4)), start=1):
            d, _ = solve(g0 / press_map(X, Y, x0, y0, f), X, Y)
            log.row(to_counts(d, rng), t=k, step=step, force_n=f + rng.normal(0, 0.01), **meta)
    print(f"wrote {n} simulated presses, stage '{stage}', to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", type=int, default=0)
    ap.add_argument("--stage", default="fresh", choices=["fresh", "cut", "healed"])
    ap.add_argument("--out", default="sim_F00.csv")
    ap.add_argument("--finger", default="F00")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    if a.make:
        make_dataset(a.make, a.stage, a.out, a.finger, a.seed + {"fresh": 0, "cut": 1, "healed": 2}[a.stage])
        raise SystemExit

    X, Y, g0 = grid()
    d0, r_pair = solve(g0, X, Y)
    f0, s0 = features(d0)
    lsb = VCC / 2 ** ADC_BITS
    print(f"electrode-pair resistance: {r_pair.min() / 1e3:.0f} to {r_pair.max() / 1e3:.0f} kOhm")
    print(f"share of the 5 V that lands across the gel: {s0.min():.2f} to {s0.max():.2f}")
    for (x0, y0, f) in [(0, 0, 0.1), (0, 0, 0.5), (8, 3, 0.5), (-10, -4, 0.5)]:
        d1, _ = solve(g0 / press_map(X, Y, x0, y0, f), X, Y)
        dv = np.abs(d1 - d0)
        f1, _ = features(d1)
        print(f"touch at ({x0:+.0f},{y0:+.0f}) mm, {f:.1f} N: largest change {dv.max() * 1e3:5.1f} mV "
              f"= {dv.max() / lsb:4.0f} counts, median {np.median(dv) / lsb:4.1f} counts, "
              f"largest pattern-feature change {np.abs(f1 - f0).max():.4f}")
    d2, _ = solve(g0 / 1.10, X, Y)
    f2, s2 = features(d2)
    print(f"whole pad 10 % more resistive: pattern features move {np.abs(f2 - f0).max():.6f}, "
          f"span features move {np.abs(s2 - s0).max():.4f}")
