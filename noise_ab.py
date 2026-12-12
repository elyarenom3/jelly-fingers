"""
noise_ab.py  -  how noisy are the readings with nothing touching the pad? Run it once for each
                set-up (arm off, arm on, Wi-Fi off, foil, capacitors...) and compare the numbers.

Put it in the jelly folder, next to jf_common.py. Stop any live view first (Ctrl+C).
Don't touch the pad or its leads while it runs.
    python noise_ab.py --dev /dev/cu.usbmodem101 --label "arm off"
    python noise_ab.py --dev /dev/cu.usbmodem101 --label "arm on"
Each run is added to noise_ab.csv, and the table at the end lists every run so far.
Only compare runs made with the same fingertip in the same place. Lower is quieter.
"""
import argparse
import csv
import os
import time

import numpy as np

from jf_common import N_EL, PAIRS, Readout, feature_vector

LOG = "noise_ab.csv"
HEAD = ["t", "date", "label", "frames", "noise", "raw_pct", "drive"] + [f"E{e}" for e in range(N_EL)]


def measure(dev, n):
    for _ in range(2):                                   # the first frames after connecting can be off
        dev.frame()
    raw = np.array([dev.frame()[1] for _ in range(n)], dtype=float)        # (n, 28, 8)
    f = feature_vector(raw)
    # frame-to-frame differences: slow drift drops out, interference stays
    noise = 1000 * np.sqrt(np.mean(np.sum(np.diff(f, axis=0) ** 2, axis=1)) / 2)
    jit = np.std(np.diff(raw, axis=0), axis=0) / np.sqrt(2)                # (28, 8), counts
    drive = np.median([np.median(raw[:, k, a] - raw[:, k, b]) / 2 for k, (a, b) in enumerate(PAIRS)])
    passive = [[jit[k, e] for k, (a, b) in enumerate(PAIRS) if e not in (a, b)] for e in range(N_EL)]
    lead = np.array([np.median(p) for p in passive])
    raw_pct = 100 * np.median(np.concatenate(passive)) / abs(drive)
    return noise, raw_pct, abs(drive), lead


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True, help="the Arduino's serial port")
    ap.add_argument("--label", required=True, help='what is different this time, e.g. "arm on, wifi off"')
    ap.add_argument("--frames", type=int, default=25, help="frames to read, about 0.4 s each")
    a = ap.parse_args()

    dev = Readout(a.dev)
    print(f"Hands off the pad and its leads: reading {a.frames} frames, about {0.4 * a.frames + 2:.0f} s...")
    noise, raw_pct, drive, lead = measure(dev, a.frames)
    dev.close()

    print(f"\n{a.label}: noise {noise:.1f} (x1000, same units as the live view's norm), "
          f"raw jitter {raw_pct:.3f}% of the drive")
    print("jitter per lead, counts: " + "  ".join(f"E{e} {x:.0f}" for e, x in enumerate(lead)))

    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(HEAD)
        w.writerow([f"{time.time():.0f}", time.strftime("%d %b %H:%M"), a.label, a.frames,
                    f"{noise:.2f}", f"{raw_pct:.4f}", f"{drive:.0f}"] + [f"{x:.1f}" for x in lead])

    with open(LOG, newline="") as fh:
        rows = list(csv.DictReader(fh))
    best = min(float(r["noise"]) for r in rows)
    print(f"\nAll runs in {LOG} (lower is quieter; 1.0 = your quietest run):")
    print(f"  {'when':13s} {'label':32s} {'noise':>6s} {'x quietest':>11s}")
    for r in rows:
        print(f"  {r['date']:13s} {r['label'][:32]:32s} {float(r['noise']):6.1f} {float(r['noise']) / best:11.1f}")


if __name__ == "__main__":
    main()
