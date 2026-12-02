"""
export_stl.py  -  makes every STL file for the print service, checks each one, and writes the order sheet.

pip install numpy          (OpenSCAD must be installed: openscad.org)

  python export_stl.py            export all 13 files into the folder stl/, then check them
  python export_stl.py --check    only check STL files that are already in stl/ (for files exported by hand)

For each file it prints the size of the part in mm and compares it with the size the design should have.
I order only when every line says OK. It also writes print_order.csv: file, quantity, material, notes.
"""
import argparse
import csv
import math
import os
import re
import shutil
import struct
import subprocess
import sys

import numpy as np

SCAD = "jelly_finger.scad"
OUT = "stl"

# ---- the design numbers this check relies on. Values found in jelly_finger.scad replace these when the script runs. ----
P = dict(pad_l=44, pad_w=28, win_l=28, win_w=14, bolt_x=18, bolt_y=10.5, washer_d=5, plate_l=62, plate_w=34, plate_t=3, rail_h=3, rim_h=4.5, mem_t=2.5, mesa_h=1.5,
         tip_d=5, tpl_t=6, tpl_gap=1.5, fix_off=10.0, mov_off=6.0, pad_r=52, sad_t=5, anv_base=2,
         mov_pair_r=30.9, mov_tip_dx=32.5)


def anvil_size(grasp_w):
    """Same arithmetic as the anvil block in jelly_finger.scad."""
    a_ = P["pad_r"] - P["win_l"] / 2 - 2
    x_ = P["sad_t"] + P["rail_h"] + P["plate_t"] + P["rim_h"] + P["mesa_h"] - P["fix_off"] + grasp_w
    ang = math.asin((P["mov_off"] + P["anv_base"]) / math.hypot(a_, x_)) + math.atan2(x_, a_)
    r1 = a_ * math.cos(ang) + x_ * math.sin(ang)
    r2 = max((a_ + P["win_l"] + 4) * math.cos(ang) + x_ * math.sin(ang), P["mov_pair_r"] + P["mov_tip_dx"] + 3.5)
    n2 = P["anv_base"] + (r2 - r1) * math.tan(ang)
    return (r2 - (P["mov_pair_r"] - 4), n2 + 1.3, 30.0)


def plug_size(mem_t):
    return (min(P["win_l"] + 3, 2 * P["bolt_x"] - P["washer_d"] - 1), min(P["win_w"] + 2, 2 * P["bolt_y"] - P["washer_d"] - 1),
            8 + 2 + P["plate_t"] + P["rim_h"] + P["mesa_h"] - mem_t)


def read_scad():
    """Takes the current numbers from the scad file, so an edited CHECK value is checked as edited."""
    if not os.path.exists(SCAD):
        raise SystemExit(f"{SCAD} is not in this folder. Run this script from the jelly folder.")
    text = open(SCAD).read()
    for k in P:
        m = re.search(rf"^{k}\s*=\s*(-?[0-9.]+)\s*;", text, flags=re.M)
        if m:
            P[k] = float(m.group(1))


def jobs():
    """file name, PART, extra settings, quantity, material, expected size (x, y, z) in mm, what it is"""
    return [
        ("carrier.stl",  "carrier",  {}, 10, "PLA or PETG", (P["plate_l"], P["plate_w"], P["plate_t"] + P["rail_h"]), "8 fingertips, 1 for the dummy pad, 1 spare"),
        ("plug_25.stl",  "plug",     {"mem_t": 2.5}, 2, "PETG", plug_size(2.5), "standard plug, 2.5 mm skin"),
        ("plug_20.stl",  "plug",     {"mem_t": 2.0}, 1, "PETG", plug_size(2.0), "thinner skin, 2.0 mm"),
        ("plug_30.stl",  "plug",     {"mem_t": 3.0}, 1, "PETG", plug_size(3.0), "thicker skin, 3.0 mm"),
        ("mould.stl",    "mould",    {}, 2, "PETG", (P["plate_l"] + 9, P["plate_w"] + 9, P["rim_h"] + P["mesa_h"] + 5), "casting tray"),
        ("cradle.stl",   "cradle",   {}, 1, "PLA or PETG", (P["plate_l"] + 4, P["plate_w"] + 4, 6), "sits across the load cell"),
        ("template.stl", "template", {}, 1, "PLA or PETG", (P["plate_l"] + 4, P["plate_w"] + 4, P["rim_h"] + P["mesa_h"] + P["tpl_gap"] + P["tpl_t"] + 2), "stylus guide"),
        ("stylus.stl",   "stylus",   {}, 3, "PLA or PETG", (14, 14, 36 + P["tip_d"] / 2), "2 spares, the shaft is thin"),
        ("probe.stl",    "probe",    {}, 1, "PLA or PETG", (12, 12, 16 + P["tip_d"] / 2), "for the arm rig"),
        ("saddle.stl",   "saddle",   {}, 1, "PLA or PETG", (P["plate_l"] + 4, P["plate_w"], P["sad_t"] + 1.2), "fixed jaw of the arm"),
        ("anvil_5.stl",  "anvil",    {"grasp_w": 5}, 1, "PLA or PETG", anvil_size(5), "moving jaw, 5 mm objects"),
        ("anvil_20.stl", "anvil",    {"grasp_w": 20}, 1, "PLA or PETG", anvil_size(20), "moving jaw, 20 mm objects"),
        ("dummy.stl",    "dummy",    {}, 1, "PLA or PETG", (P["pad_l"], P["pad_w"], P["rim_h"] + P["mesa_h"]), "rigid stand-in for the gel"),
    ]


NOTE = ("Print each part in the orientation of the file, flat face on the bed, no supports. 0.2 mm layers, 100% infill. "
        "Functional parts: dimensions within 0.3 mm please. Plain filament only, no carbon fibre and no metal fill.")


def find_openscad():
    for name in [os.environ.get("OPENSCAD"), shutil.which("openscad"), shutil.which("OpenSCAD"),
                 r"C:\Program Files\OpenSCAD\openscad.exe", r"C:\Program Files\OpenSCAD (Nightly)\openscad.exe",
                 "/Applications/OpenSCAD.app/Contents/MacOS/OpenSCAD", "/usr/bin/openscad", "/snap/bin/openscad"]:
        if name and os.path.exists(name):
            return name
    return None


def load_stl(path):
    """Triangles of a binary or text STL as an array (n, 3, 3)."""
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[80:84])[0] if len(b) >= 84 else -1
    if len(b) == 84 + 50 * n:
        a = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84, count=n)
        return a["v"].astype(np.float64)
    v = [list(map(float, line.split()[1:4])) for line in b.decode(errors="ignore").splitlines() if line.strip().startswith("vertex")]
    return np.array(v).reshape(-1, 3, 3)


def measure(path):
    v = load_stl(path)
    size = v.reshape(-1, 3).max(0) - v.reshape(-1, 3).min(0)
    vol = abs(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()) / 6 / 1000        # cm3
    return size, vol, len(v)


def export_all(exe):
    os.makedirs(OUT, exist_ok=True)
    for name, part, extra, *_ in jobs():
        cmd = [exe, "-o", os.path.join(OUT, name), "-D", f'PART="{part}"']
        for k, val in extra.items():
            cmd += ["-D", f"{k}={val}"]
        cmd.append(SCAD)
        print("exporting", name, "...", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(os.path.join(OUT, name)):
            print(r.stderr.strip()[-600:])
            raise SystemExit(f"OpenSCAD could not export {name}. Fix the error above before ordering anything.")


def check_all():
    bad, total, pieces = 0, 0.0, 0
    print(f"\n{'file':14s} {'qty':>3s}  {'size in the file, mm':>24s}  {'size by design, mm':>24s}  {'cm3 each':>8s}  result")
    with open("print_order.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "quantity", "material", "size_x_mm", "size_y_mm", "size_z_mm", "volume_cm3_each", "what"])
        for name, part, extra, qty, material, want, what in jobs():
            path = os.path.join(OUT, name)
            if not os.path.exists(path):
                print(f"{name:14s} {qty:3d}  {'missing':>24s}")
                bad += 1
                continue
            size, vol, ntri = measure(path)
            ok = bool(np.all(np.abs(size - np.array(want)) < 0.06)) and ntri > 10
            bad += not ok
            total += vol * qty
            pieces += qty
            fmt = lambda s: " x ".join(f"{x:.1f}" for x in s)
            print(f"{name:14s} {qty:3d}  {fmt(size):>24s}  {fmt(want):>24s}  {vol:8.1f}  {'OK' if ok else 'CHECK: size differs'}")
            w.writerow([name, qty, material] + [f"{x:.1f}" for x in size] + [f"{vol:.1f}", what])
    print(f"\n{pieces} pieces, {total:.0f} cm3 of plastic in total. Order sheet written to print_order.csv.")
    print("Note to paste into the order:\n  " + NOTE)
    if bad:
        print(f"\n{bad} file(s) need attention. Do not order yet.")
        sys.exit(1)
    print("\nAll files match the design. Ready to upload.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="skip the export and only check the files in stl/")
    a = ap.parse_args()
    read_scad()
    if not a.check:
        exe = find_openscad()
        if exe is None:
            raise SystemExit("OpenSCAD was not found. Install it from openscad.org, or set the OPENSCAD variable to its full path.\n"
                             "I can also export each part by hand (set PART, press F6, File > Export > STL), save the files in stl/ "
                             "under the names in this script, and run:  python export_stl.py --check")
        export_all(exe)
    check_all()
