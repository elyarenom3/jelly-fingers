"""
jf_ring_check.py  -  check every electrode's drive, with the 8-resistor test ring plugged in.

  python jf_ring_check.py --port /dev/cu.usbmodem2101

Reads a few full frames, prints the share of the supply across the ring for all 28 pairs,
and names any electrode whose drive (D pin, green wire, 10 k resistor) isn't working.
I keep this file in my jelly folder, next to jf_common.py, which it imports.
"""
import argparse

import numpy as np

import jf_common as jf


def expected_share(i, j):
    """Share for a perfect ring: 10 k ring resistors and 10 k drive resistors.
    Neighbours 0.30, two apart 0.43, three apart 0.48, opposite 0.50."""
    d = min(abs(i - j), jf.N_EL - abs(i - j))
    r = 10.0 * d * (jf.N_EL - d) / jf.N_EL       # ring resistance between the two joints, kOhm
    return r / (r + 20.0)


def analyse(spans):
    """spans: (frames, 28) from jf.features. Returns the report as a list of lines."""
    spans = np.asarray(spans, dtype=float)
    s = np.median(spans, axis=0)
    pairs = jf.PAIRS
    M = np.full((jf.N_EL, jf.N_EL), np.nan)
    for k, (i, j) in enumerate(pairs):
        M[i, j] = M[j, i] = s[k]

    out = ["Share of the supply across the ring, for every pair (neighbours about 0.30, opposite about 0.50):",
           "      " + "".join(f"    E{j}" for j in range(jf.N_EL))]
    for i in range(jf.N_EL):
        out.append(f"  E{i}  " + "".join("     -" if i == j else f"{M[i, j]:6.2f}" for j in range(jf.N_EL)))
    out.append("")

    dead = {(i, j) for (i, j), v in zip(pairs, s) if abs(v) < 0.10}
    neg = [(i, j) for (i, j), v in zip(pairs, s) if v <= -0.10]
    dev = {(i, j): v - expected_share(i, j) for (i, j), v in zip(pairs, s) if v > -0.10 and (i, j) not in dead}
    odd = {p: d for p, d in dev.items() if abs(d) > 0.06}

    n_dead = [sum(1 for p in dead if e in p) for e in range(jf.N_EL)]
    dead_el = [e for e in range(jf.N_EL) if n_dead[e] >= jf.N_EL - 2]
    problems, explained = [], set(dead_el)

    for e in dead_el:
        problems.append(f"E{e}: no current flows in any of its pairs, so its drive isn't reaching its row. "
                        f"Check E{e}'s 10 k resistor and its green wire from D{e + 2}: both ends pushed fully in, "
                        f"in the holes my wiring table gives, and the Arduino pressed flat so its D{e + 2} pin connects.")
    for i, j in sorted(dead):
        if i not in dead_el and j not in dead_el:
            problems.append(f"E{i} and E{j}: no current between them, though each works with the others. "
                            f"Their green wires probably land in the same row, which joins D{i + 2} and D{j + 2}.")
            explained |= {i, j}
    for i, j in neg:
        if i not in dead_el and j not in dead_el:
            problems.append(f"E{i} and E{j}: the share is negative, so their green wires are swapped: "
                            f"D{i + 2} feeds E{j}'s row and D{j + 2} feeds E{i}'s.")
            explained |= {i, j}
    for e in range(jf.N_EL):
        if e in explained:
            continue
        mine = [d for p, d in dev.items() if e in p and not (set(p) & explained)]
        hi = sum(1 for d in mine if d > 0.06)
        lo = sum(1 for d in mine if d < -0.06)
        if len(mine) >= 4 and hi >= len(mine) - 1:
            problems.append(f"E{e}: all its pairs read high. Its green wire may be in the left half of its row, "
                            f"skipping the resistor, or its resistor is smaller than 10 k.")
            explained.add(e)
        elif len(mine) >= 4 and lo >= len(mine) - 1:
            problems.append(f"E{e}: all its pairs read low. Its resistor is probably not 10 k "
                            f"(10 k is brown, black, black, red, brown).")
            explained.add(e)
    left = [(p, d) for p, d in odd.items() if not (set(p) & explained)]
    if left:
        problems.append("These pairs are off by more than 0.06 from a perfect ring: " +
                        ", ".join(f"E{i}-E{j} {M[i, j]:.2f} (expected {expected_share(i, j):.2f})" for (i, j), d in left) +
                        ". An electrode that appears in most of them has its green wire in the wrong row.")

    ok_pairs = [k for k, p in enumerate(pairs) if p not in dead and s[k] > -0.10]
    wob = (spans.max(axis=0) - spans.min(axis=0))[ok_pairs].max() if ok_pairs and len(spans) > 1 else 0.0

    if problems:
        out += ["Problem" + ("s:" if len(problems) > 1 else ":")] + [f"  - {t}" for t in problems]
    else:
        out.append("All 28 pairs look right.")
    if len(spans) > 1:
        out.append(f"Readings changed by at most {wob:.3f} between frames"
                   + (", which is steady." if wob <= 0.02 else ". That's a lot: something is loose."))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--frames", type=int, default=5)
    a = ap.parse_args()
    dev = jf.Readout(a.port)
    spans = []
    for _ in range(a.frames):
        _, raw = dev.frame()
        spans.append(jf.features(raw)[1])
    dev.close()
    print("\n".join(analyse(spans)))
