"""
jf_common.py  -  shared code for the jelly fingertip: serial readout, features, dataset loading.

pip install pyserial numpy

Quick checks from a terminal:
  python jf_common.py --port /dev/ttyACM0 --watch      live view of the 8 strongest features
  python jf_common.py --port /dev/ttyACM0 --phantom    test with the 8-resistor ring instead of gel
  python jf_common.py --port /dev/ttyACM0 --jitter 40 --label battery
                                                       resting jitter over 40 back-to-back frames, nothing touching the pad
"""
import argparse
import csv
import itertools
import time

import numpy as np

N_EL = 8
PAIRS = list(itertools.combinations(range(N_EL), 2))        # 28 drive pairs, same order as the firmware
QUICK_PAIRS = [(0, 4), (1, 5), (2, 6), (3, 7)]
ADC_FULL = 2 ** 14 * 16                                      # 14 bit, NAVG = 16 samples summed
RS = 10e3                                                    # series resistor on each drive pin, ohms

META = ["t", "finger", "stage", "press", "u", "v", "x_mm", "y_mm", "step", "force_n", "temp_c", "rh"]
N_RAW = len(PAIRS) * N_EL                                    # 224 numbers per full frame


class NoReply(RuntimeError):
    """The Arduino is connected but did not answer."""


class Readout:
    """Talks to jelly_readout.ino over USB serial."""

    def __init__(self, port, baud=115200, timeout=3.0):
        import serial
        self.ser = serial.Serial(port, baud, timeout=timeout)
        time.sleep(2.0)
        self.ser.reset_input_buffer()

    def _ask(self, cmd, tag):
        self.ser.write(cmd)
        for _ in range(5):
            parts = self.ser.readline().decode(errors="ignore").strip().split(",")
            if parts and parts[0] == tag:
                return parts
        raise NoReply(f"no '{tag}' reply from the Arduino, check the port and the sketch")

    def frame(self, quick=False):
        """Returns (load cell raw, array of shape (pairs, 8))."""
        p = self._ask(b"Q" if quick else b"F", "Q" if quick else "F")
        return int(p[2]), np.array(p[3:], dtype=np.float64).reshape(-1, N_EL)

    def load_raw(self):
        return int(self._ask(b"L", "L")[2])

    def env(self):
        p = self._ask(b"E", "E")
        return float(p[2]), float(p[3])

    def close(self):
        self.ser.close()


def features(raw, pairs=PAIRS):
    """
    raw: (..., n_pairs, 8) differential counts from the firmware.
    Returns (pattern, span).
      pattern: potential at each of the 6 passive electrodes as a fraction of the drive span.
               Depends on the SHAPE of the current flow only, so a uniform change in gel
               conductivity (temperature, humidity) cancels out.
      span:    fraction of the supply that lands across the gel for each pair.
               Rises and falls with the overall gel resistance, so it carries the drift.
    """
    raw = np.asarray(raw, dtype=np.float64)
    pat, span = [], []
    for k, (a, b) in enumerate(pairs):
        d = raw[..., k, :]
        s = d[..., a] - d[..., b]
        s = np.where(np.abs(s) < 1.0, 1.0, s)
        passive = [i for i in range(N_EL) if i not in (a, b)]
        pat.append((d[..., passive] - d[..., [b]]) / s[..., None])
        span.append(s / (2.0 * ADC_FULL))
    return np.concatenate(pat, axis=-1), np.stack(span, axis=-1)


def feature_vector(raw, pairs=PAIRS):
    pat, span = features(raw, pairs)
    return np.concatenate([pat, span], axis=-1)              # 168 + 28 = 196 for a full frame


class Log:
    """Appends rows to a CSV: the META columns, then the 224 raw numbers."""

    def __init__(self, path):
        import os
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.f = open(path, "a", newline="")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(META + [f"d{i}" for i in range(N_RAW)])

    def row(self, raw, **meta):
        self.w.writerow([meta.get(k, "") for k in META] + [int(x) for x in np.asarray(raw).ravel()])
        self.f.flush()


def load(paths):
    """Reads one or more log files. Returns (meta dict of arrays, raw array (n, 28, 8))."""
    rows = []
    for path in ([paths] if isinstance(paths, str) else paths):
        with open(path) as f:
            r = csv.reader(f)
            next(r, None)
            rows += [row for row in r if len(row) == len(META) + N_RAW]
    cols = list(zip(*rows)) or [()] * len(META)          # a log with no rows yet gives empty arrays
    meta = {}
    for i, k in enumerate(META):
        if k in ("finger", "stage"):
            meta[k] = np.array(cols[i], dtype=str)
        else:
            meta[k] = np.array([float(x) if x not in ("", "nan") else np.nan for x in cols[i]])
    raw = np.array([r[len(META):] for r in rows], dtype=np.float64).reshape(-1, len(PAIRS), N_EL)
    return meta, raw


def make_xy(meta, raw):
    """
    Model input and target for every pressed frame.
      X: feature vector of the pressed frame MINUS the unloaded frame taken just before that press
      Y: x_mm, y_mm, force_n
      g: press id (keep all frames of one press on the same side of a train/test split)
    """
    f = feature_vector(raw)
    key = np.array([f"{a}|{b}|{int(c)}" for a, b, c in zip(meta["finger"], meta["stage"], meta["press"])])
    X, Y, g = [], [], []
    for k in np.unique(key):
        idx = np.where(key == k)[0]
        base = idx[meta["step"][idx] == 0]
        hit = idx[meta["step"][idx] > 0]
        if len(base) == 0 or len(hit) == 0:
            continue
        f0 = f[base].mean(axis=0)
        X.append(f[hit] - f0)
        Y.append(np.stack([meta["x_mm"][hit], meta["y_mm"][hit], meta["force_n"][hit]], axis=1))
        g += [k] * len(hit)
    return np.concatenate(X), np.concatenate(Y), np.array(g)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--phantom", action="store_true")
    ap.add_argument("--jitter", type=int, default=0, help="take this many back-to-back resting frames and print the jitter")
    ap.add_argument("--label", default="", help="jitter: a word for the conditions, for example battery or charger")
    a = ap.parse_args()
    dev = Readout(a.port)
    if a.phantom:
        # ring of 8 equal resistors between neighbouring electrodes, drive pair (0,4)
        _, raw = dev.frame()
        pat, span = features(raw)
        k = PAIRS.index((0, 4))
        got = pat[k * 6:(k + 1) * 6]
        want = np.array([0.75, 0.50, 0.25, 0.25, 0.50, 0.75])
        print("pair (0,4) pattern:", np.round(got, 3), " expected:", want)
        print("PASS" if np.allclose(got, want, atol=0.03) else "FAIL: check wiring and resistor values")
    if a.jitter:
        # I compare back-to-back frames, so slow drift of the gel mostly cancels and what is left is the jitter
        n, navg = max(a.jitter, 3), ADC_FULL // 2 ** 14
        print(f"taking {n} resting frames, keep hands and leads still ...")
        t0 = time.time()
        R = np.array([dev.frame()[1] for _ in range(n)])     # frames x 28 pairs x 8 readings
        dt = (time.time() - t0) / n
        D = np.diff(R, axis=0)
        sig = np.sqrt((D ** 2).mean(0) / 2)                  # one-frame jitter of each reading, counts
        pair = 100 * (D.mean(2) ** 2).mean() / (D ** 2).mean()   # part shared by the 8 readings of one drive pair
        print(f"jitter{' (' + a.label + ')' if a.label else ''}: {n} frames, {dt:.2f} s each, NAVG {navg}")
        print(f"  one-frame jitter of a typical reading: {np.median(sig):.1f} counts, {np.median(sig) / navg:.1f} per summed sample")
        print(f"  quietest to noisiest tenth of readings: {np.percentile(sig, 10) / navg:.1f} to {np.percentile(sig, 90) / navg:.1f} per summed sample")
        print(f"  typical gap between back-to-back frames: {np.median(np.abs(D)):.1f} counts")
        print(f"  shared by the 8 readings of a drive pair: {pair:.0f}% of the jitter")
    if a.watch:
        _, raw0 = dev.frame()
        f0 = feature_vector(raw0)
        _, span = features(raw0)
        r = span / (1 - span) * 2 * RS / 1e3
        print(f"share of the supply across the gel: {span.min():.2f} to {span.max():.2f} (aim for 0.2 to 0.8)")
        print(f"electrode-pair resistance: {r.min():.0f} to {r.max():.0f} kOhm")
        print("unloaded frame stored. Press the pad. Ctrl+C to stop.")
        while True:
            hx, raw = dev.frame()
            d = feature_vector(raw) - f0
            top = np.argsort(-np.abs(d))[:8]
            print(f"load {hx:>9d} | change x1000: " + " ".join(f"{1000 * d[i]:+6.1f}" for i in top)
                  + f" | norm {1000 * np.linalg.norm(d):6.1f}")
