"""
jf_ring_check.py  -  check every electrode's drive, with the 8-resistor test ring plugged in.

  python jf_ring_check.py --port /dev/cu.usbmodem2101

Reads a few full frames, prints the share of the supply across the ring for all 28 pairs,
and names any electrode whose drive (D pin, green wire, 100 k resistor) isn't working.
I keep this file in my jelly folder, next to jf_common.py, which it imports.
"""
import argparse

import numpy as np

import jf_common as jf

# Limits as fractions of the share a perfect ring gives, so they still hold if I change RS again.
DEAD = 0.25       # a pair under this carries no current
ODD = 0.15        # a pair further off than this is wrong
STEADY = 0.05     # the most a pair may change between frames and still count as steady


def expected_share(i, j):
    """Share for a perfect ring: 10 k ring resistors and RS drive resistors.
    With 100 k drive resistors: neighbours 0.042, two apart 0.070, three apart 0.086, opposite 0.091."""
    d = min(abs(i - j), jf.N_EL - abs(i - j))
    r = 10.0 * d * (jf.N_EL - d) / jf.N_EL       # ring resistance between the two joints, kOhm
    return r / (r + 2 * jf.RS / 1e3)


def analyse(spans):
    """spans: (frames, 28) from jf.features. Returns the report as a list of lines."""
    spans = np.asarray(spans, dtype=float)
    s = np.median(spans, axis=0)
    pairs = jf.PAIRS
    want = np.array([expected_share(i, j) for i, j in pairs])
    rel = s / want                                # 1.0 for a perfect ring
    M = np.full((jf.N_EL, jf.N_EL), np.nan)
    for k, (i, j) in enumerate(pairs):
        M[i, j] = M[j, i] = s[k]

    out = [f"Share of the supply across the ring, for every pair "
           f"(neighbours about {expected_share(0, 1):.3f}, opposite about {expected_share(0, 4):.3f}):",
           "      " + "".join(f"     E{j}" for j in range(jf.N_EL))]
    for i in range(jf.N_EL):
        out.append(f"  E{i}  " + "".join("      -" if i == j else f"{M[i, j]:7.3f}" for j in range(jf.N_EL)))
    out.append("")

    dead = {(i, j) for (i, j), v in zip(pairs, rel) if abs(v) < DEAD}
    neg = [(i, j) for (i, j), v in zip(pairs, rel) if v <= -DEAD]
    dev = {(i, j): v - 1 for (i, j), v in zip(pairs, rel) if v > -DEAD and (i, j) not in dead}
    odd = {p: d for p, d in dev.items() if abs(d) > ODD}

    n_dead = [sum(1 for p in dead if e in p) for e in range(jf.N_EL)]
    dead_el = [e for e in range(jf.N_EL) if n_dead[e] >= jf.N_EL - 2]
    problems, explained = [], set(dead_el)

    for e in dead_el:
        problems.append(f"E{e}: no current flows in any of its pairs, so its drive isn't reaching its row. "
                        f"Check E{e}'s 100 k resistor and its green wire from D{e + 2}: both ends pushed fully in, "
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
        hi = sum(1 for d in mine if d > ODD)
        lo = sum(1 for d in mine if d < -ODD)
        if len(mine) >= 4 and hi >= len(mine) - 1:
            problems.append(f"E{e}: all its pairs read high. Its green wire may be in the left half of its row, "
                            f"skipping the resistor, or its resistor is smaller than 100 k.")
            explained.add(e)
        elif len(mine) >= 4 and lo >= len(mine) - 1:
            problems.append(f"E{e}: all its pairs read low. Its resistor is probably not 100 k "
                            f"(100 k is brown, black, black, orange, brown).")
            explained.add(e)
    left = [(p, d) for p, d in odd.items() if not (set(p) & explained)]
    if left:
        problems.append(f"These pairs are off by more than {100 * ODD:.0f} % from a perfect ring: " +
                        ", ".join(f"E{i}-E{j} {M[i, j]:.3f} (expected {expected_share(i, j):.3f})" for (i, j), d in left) +
                        ". An electrode that appears in most of them has its green wire in the wrong row.")

    ok_pairs = [k for k, p in enumerate(pairs) if p not in dead and rel[k] > -DEAD]
    wob = ((spans.max(axis=0) - spans.min(axis=0)) / want)[ok_pairs].max() if ok_pairs and len(spans) > 1 else 0.0

    if problems:
        out += ["Problem" + ("s:" if len(problems) > 1 else ":")] + [f"  - {t}" for t in problems]
    else:
        out.append("All 28 pairs look right.")
    if len(spans) > 1:
        out.append(f"Readings changed by at most {100 * wob:.1f} % between frames"
                   + (", which is steady." if wob <= STEADY else ". That's a lot: something is loose."))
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
