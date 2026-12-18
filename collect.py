"""
collect.py  -  labelled presses for the jelly fingertip, by hand or with a Waveshare RoArm-M3-S,
               plus the drift log and the grasp test.

pip install pyserial numpy

Housekeeping, any time:
  python collect.py ports                                   list the serial ports on this computer
  python collect.py mass  --finger F01 --what day --grams 15.82    log one weighing (what: tare, cast or day)
  python collect.py note  --finger F01 --text "cut made, photo F01_cut.jpg"

Before the arm arrives (cartridge in the cradle on the load cell, stylus through the template):
  python collect.py scale --dev PORT                        calibrate the load cell with a known mass
  python collect.py hand  --dev PORT --finger F02 --stage fresh --rounds 20 --block 5
  python collect.py drift --dev PORT --finger F04 --hours 168

With the arm (cartridge on the fixed jaw, probe standing in the cradle):
  python collect.py arm   --arm auto                        find the arm and print its joint angles
  python collect.py teach --arm auto [--show 40]            store the four corners by moving the limp arm by hand, then see each
  python collect.py check --arm auto --dev PORT             find the surface at each point, get told what to change, save it
  python collect.py adjust --across 2 --straight            fix the taught poses without the arm (--undo puts them back)
  python collect.py press --arm auto --dev PORT --finger F01 --stage fresh --n 600 [--clear 12 --up 1]
  python collect.py grasp --arm auto --dev PORT --empty     store the angle where the anvil meets the bare pad
  python collect.py grasp --arm auto --dev PORT --mode touch|load|blind --tilt --object crisp --condition 4

Files this script writes, all in the folder I run it from:
  jelly_config.json    load cell calibration, taught arm poses, pad limit
  presses_<finger>.csv one row per frame: 12 label columns, then 224 raw numbers
  presses_<finger>_setaside.csv   hand rounds that failed the check after each round, or were stopped half way,
                       and hand presses taken back with r
  drift_<finger>.csv   same columns, unloaded frames only
  masses.csv           date, finger, what, grams
  notes.csv            date, finger, text
  grasp_trials.csv     one row per grasp trial with its two scores

--dev is the Arduino's serial port. --arm is the RoArm's serial port, or "auto" to search for it.
Arm positions are joint angles in radians, read from and sent to the arm's own firmware.
"""
import argparse
import copy
import csv
import json
import os
import time

import numpy as np

from jf_common import N_EL, PAIRS, Log, NoReply, QUICK_PAIRS, Readout, feature_vector, features, load

CFG = "jelly_config.json"
WIN_L, WIN_W = 28.0, 14.0        # membrane window in mm, same as jelly_finger.scad
G = 9.80665
G_OPEN = 1.60                    # gripper angle used while pressing: about 90 degrees open
LIFT_MM = 8.0                    # one lift raises the pad this far, straight up, by the arm's geometry
CLEAR_MM = 12.0                  # press: the pad waits this far above the probe between presses, unless --clear says otherwise
UP_MM = 1.0                      # press: each press starts this far above the taught touch, unless --up says otherwise
STEP_MM = 0.24                   # press: each step down, mm
DROP_MM = 1.0                    # press: the drop from the waiting pose to each press start comes down this far at a time;
                                 # with stiff servos (--pgain 48) 5 mm jumps from 42 mm up bounced the pad onto the dummy
WATCH_MM = 6.0                   # press: the last this many mm of each drop read the load cell after every step, so a pad
                                 # sitting higher than the corners say is felt and pressed from just above, not pushed into
HOVER_MM = 40.0                  # the first move of a run arrives this far above the waiting pose, if the joints allow it
PARK_MM = 50.0                   # a run ends with the pad at least this far above E0: the next run's first move, made
                                 # before the arm's sag is learned again, drops by that sag and must not reach the probe
BIAS_MAX = 0.25                  # radians: the most the arm's weight is taken to pull any joint below where it is told
F_TOUCH = 0.02                   # newtons: anything above this counts as contact
F_GUARD = 0.05                   # newtons: a rise this big while the pad should move through air stops the arm, if it lasts
CONFIRM_S = 0.3                  # seconds the arm stands still before the load cell is read again to confirm a touch
TILT_DEG = 3.0                   # a lift that turns the gripper, roll or base by more than this is a tilt, not a lift
MARGIN = 0.03                    # radians kept between a planned pose and a joint limit
COARSE_MM = 1.0                  # check: how far below the surface something must be felt to count as touching there
DESCENT_DT = 0.05                # check: seconds per press step on the slow way down to the surface
SEARCH_MM = 10.0                 # check: how far below the taught touch it keeps searching
RETRY_MM = 10.0                  # check: when the smooth way down feels nothing, the nudged one starts this far above it
REFINE_MM = 2.0                  # check: from the first touch on the way down it goes back up this far above it, and above
                                 # where the encoders put the pad then, and comes down again in press steps
FLAT_MM = 0.3                    # check: corners further than this from the surface get moved onto it when saving
BUMP_MM = 0.7                    # check: a point further than this from the fitted surface means it is not flat
LIFT_MAX_MM = 60.0               # check: a gap that makes one lift higher than this was mistyped or mismeasured
PITCH_DEG = 8.0                  # teach: corners where the gripper points more differently than this get taught again
SHOW_MM = 40.0                   # teach: how far above each new corner the pad stops so I can see what is under it; the
                                 # arm drops 25 mm or more once its motors are on, so much lower lands it on the corner
SLANT_DEG = 5.0                  # check: a lift further than this from vertical slides the pad on the probe
R_GUESS_MM = 270.0               # roughly how far the pad is from the base axis over the rig, when the arm gives no x, y
GRID = [(i, j) for j in range(3) for i in range(4)]          # the 12 press points of the template


def grid_uv(i, j):
    """Window coordinates of press point (i, j). u runs from the E0 end to the E2 end, v from the E0 row to the E6 row."""
    return (i + 0.5) / 4, 0.2 + 0.3 * j


def cfg_load():
    return json.load(open(CFG)) if os.path.exists(CFG) else {}


def cfg_save(c):
    json.dump(c, open(CFG, "w"), indent=1)


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def add_row(path, header, row):
    """Appends one row to a CSV, writing the header first if the file is new."""
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def ask_yn(question):
    while True:
        r = input(question + " Type y or n, then Enter: ").strip().lower()
        if r in ("y", "n"):
            return r


def file_summary(path, finger):
    """Prints how many presses each stage of this fingertip has in the log so far."""
    count = {}
    with open(path, newline="") as f:
        r = csv.reader(f)
        head = next(r)
        i_f, i_s, i_p = head.index("finger"), head.index("stage"), head.index("press")
        for row in r:
            if row[i_f] == finger and row[i_s] != "drift":
                count.setdefault(row[i_s], set()).add(row[i_p])
    print(f"{path} now holds, for {finger}: " + ", ".join(f"{len(v)} presses in stage '{k}'" for k, v in count.items()))


def need(c, key, hint):
    if key not in c:
        raise SystemExit(f"{CFG} has no '{key}' yet: {hint}")


class Arm:
    """
    Waveshare RoArm-M3-S over USB serial: one JSON command per line, 115200 baud.
    Joint order everywhere: base, shoulder, elbow, wrist, roll, gripper. Radians.
    Gripper: 3.14 is closed, smaller numbers open it.
    """
    KEYS = ["base", "shoulder", "elbow", "wrist", "roll", "hand"]     # names in the move command
    FB = ["b", "s", "e", "t", "r", "g"]                               # names in the feedback reply
    LO = np.array([-3.14, -1.57, 0.00, -1.57, -3.14, 1.08])
    HI = np.array([3.14, 1.57, 3.14, 1.57, 3.14, 3.14])
    COUNT = 2 * np.pi / 4096                                          # one encoder count in radians

    def __init__(self, port="auto", skip=None):
        import serial
        from serial.tools import list_ports
        if port in (None, "auto"):       # the driver board has two USB-C sockets, only one talks to the arm
            found = [p for p in list_ports.comports() if p.device != skip and p.vid is not None]   # USB ports only
            found.sort(key=lambda p: "UART" not in (p.description or ""))   # the arm's CP2102N first
            ports = [p.device for p in found]
        else:
            ports = [port]
        self.ser = None
        for name in ports:
            s = serial.Serial()
            s.port, s.baudrate, s.timeout = name, 115200, 0.05
            try:
                s.open()
                # RTS on by itself restarts the arm's controller. The port opens with both lines on, and setting both
                # off before open() let pyserial drop DTR first: every run restarted the arm, which drove itself to its
                # start pose and only answered about 6 s later. Turning RTS off first leaves it running (17 Dec).
                s.rts = False
                s.dtr = False
                time.sleep(0.3)
                self.ser = s
                self.feedback(timeout=3.5)   # up to 10.5 s, in case it does restart (just switched on)
                self.port = name
                break
            except Exception:
                self.ser = None
                try:
                    s.close()
                except Exception:
                    pass
        if self.ser is None:
            raise SystemExit("No RoArm-M3 answered on " + (", ".join(ports) or "any port")
                             + ". Check the 12 V switch, try the other USB-C socket on the arm, close the Arduino Serial Monitor.")
        self.keys = list(self.KEYS)
        self.target = None               # the last pose the arm was told to go to, as planned
        self.bias = np.zeros(6)          # added to every pose sent, so the arm's weight does not leave it below it
        # Without the restart, whatever the last run left behind stays. The gain goes back to the firmware's own, as
        # a restart did (press and check raise it again themselves), and motors left off by a teach that was stopped
        # half way come back on, holding the pose the arm is in.
        self.gain_reset()
        fb = self.feedback()
        if not all(fb.get("torswitch" + k, 1) for k in "BSETRG"):
            print("The arm's motors were off. Switching them on, holding the arm where it is.")
            self.stiff()

    def _tx(self, cmd):
        self.ser.write((json.dumps(cmd) + "\n").encode())

    def feedback(self, timeout=1.0):
        """Asks the arm for its state. Returns the reply as a dict: joints b s e t r g, loads tB..tG, voltage v."""
        for _ in range(3):
            self.ser.reset_input_buffer()
            self._tx({"T": 105})
            end, buf = time.time() + timeout, b""
            while time.time() < end:
                buf += self.ser.read(256)
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.decode(errors="ignore").strip()
                    if line.startswith('{"T":1051'):
                        try:
                            return json.loads(line, strict=False)
                        except ValueError:
                            pass
        raise TimeoutError('the arm did not answer {"T":105}')

    def read(self):
        fb = self.feedback()
        return np.array([float(fb[k]) for k in self.FB])

    def _drive(self, q, spd, acc):
        """Sends six joint targets exactly as given."""
        q = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        cmd = {"T": 102}
        cmd.update({k: round(float(x), 4) for k, x in zip(self.KEYS, q)})
        cmd.update(spd=int(spd), acc=int(acc))
        self._tx(cmd)

    def send(self, q, spd=0, acc=10):
        """
        Sends six joint targets, plus the bias that goto learned, so the arm ends up at q and not below it.
        spd is in encoder counts per second (0 means as fast as possible).
        """
        self.target = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        self._drive(self.target + self.bias, spd, acc)

    def _wait(self, q=None, seconds=1.0):
        """Waits until the arm has stopped moving, or has reached q, for at most 2 * seconds + 2."""
        end, prev, still = time.time() + 2 * seconds + 2.0, None, 0
        while time.time() < end:
            cur = self.read()
            if q is not None and np.abs(cur - q)[:5].max() < 0.01:
                break
            still = still + 1 if prev is not None and np.abs(cur - prev).max() < 1.5 * self.COUNT else 0
            if still >= 3:
                break
            prev = cur
            time.sleep(0.03)

    def goto(self, q, seconds=1.0, fix=3, learn=False):
        """
        Moves to q and waits until the arm has stopped. Then nudges the command until the encoders agree with q,
        because the servos stop short under load: with the motors on, the arm's own weight holds it below where it
        is told to go. learn=True, for a pose in free air only, keeps that nudge as the bias that every later
        command carries, so the arm stays up where it is told instead of sagging between moves. A sag of 25 mm
        needs more than a press step's nudge, so then it nudges up to BIAS_MAX from q, at least six times, and
        lets the arm stop after each one; a nudge that would put the gripper below q means something is holding
        it up, so it is not made.
        The gripper joint is sent but left out of the correction.
        """
        q = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        counts = np.abs(q - self.read()).max() / self.COUNT
        base = np.clip(q + self.bias, self.LO, self.HI)
        self.target = q
        self._drive(base, spd=int(np.clip(counts / max(seconds, 0.05), 60, 1500)), acc=30)
        self._wait(q, seconds)
        cmd = base.copy()
        lo, hi = (q - BIAS_MAX, q + BIAS_MAX) if learn else (base - 0.08, base + 0.08)
        for _ in range(max(fix, 6) if learn else fix):
            time.sleep(0.12)
            err = (q - self.read())[:5]
            if np.abs(err).max() < 2.5 * self.COUNT:
                break
            nxt = cmd.copy()
            nxt[:5] = np.clip(cmd[:5] + 0.8 * err, lo[:5], hi[:5])
            if learn and gripper_rz(nxt)[1] < gripper_rz(q)[1] - 1.0:
                break                                          # not pushing down on whatever holds the arm up
            cmd = nxt
            self._drive(cmd, spd=200, acc=30)
            if learn:
                self._wait(seconds=0.5)                        # read the next error only once the arm has stopped
        if learn:
            self.bias = np.r_[cmd[:5] - q[:5], 0.0]

    def gain(self, p):
        """Position gain of joints 1 to 5. The firmware starts at 16. A higher gain holds a pose more tightly."""
        for joint in range(1, 6):
            self._tx({"T": 108, "joint": joint, "p": int(p), "i": 0})
            time.sleep(0.02)

    def gain_reset(self):
        self._tx({"T": 109})

    def grip(self, g, spd=0, acc=0):
        """Moves the gripper only."""
        self._tx({"T": 106, "cmd": round(float(np.clip(g, self.LO[5], self.HI[5])), 4), "spd": int(spd), "acc": int(acc)})

    def limp(self):
        """Motors off. Current firmware first drives the arm to its start pose and then lets go, so this can take a while."""
        self._tx({"T": 210, "cmd": 0})
        end = time.time() + 40
        while time.time() < end:
            try:
                fb = self.feedback(timeout=1.0)
            except TimeoutError:
                continue
            if not any(fb.get("torswitch" + k, 0) for k in "BSETRG"):
                return
        print("warning: could not confirm that the motors are off")

    def stiff(self):
        """Motors on, holding the pose the arm is in now. Until goto has learned the bias, it sags once let go."""
        self.send(self.read(), spd=300, acc=10)       # target = where it is, so nothing jumps
        self._tx({"T": 210, "cmd": 1})
        time.sleep(0.3)

    def gripper_load(self):
        """The gripper servo's own load estimate, used by the 'load' baseline."""
        return float(self.feedback().get("tG", 0.0))

    def close(self):
        self.ser.close()


def force_n(dev, c):
    return (dev.load_raw() - c["hx_zero"]) / c["hx_per_n"]


def env(dev):
    try:
        return dev.env()
    except Exception:
        return np.nan, np.nan


def cmd_ports(a):
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    if not ports:
        print("no serial ports found. Check the USB cable: some cables carry power only.")
    for p in ports:
        print(f"{p.device:28s} {p.description}")
    print("To tell two devices apart: unplug one, run this again, and see which line has gone.")


def cmd_mass(a):
    """Logs one weighing and reports how far the gel has dried."""
    if a.grams is None or a.what not in ("tare", "cast", "day"):
        raise SystemExit("use: python collect.py mass --finger F01 --what tare|cast|day --grams 15.82")
    add_row("masses.csv", ["t", "date", "finger", "what", "grams"], [f"{time.time():.0f}", now(), a.finger, a.what, a.grams])
    rows = [r for r in read_rows("masses.csv") if r["finger"] == a.finger]
    tare = [float(r["grams"]) for r in rows if r["what"] == "tare"]
    cast = [float(r["grams"]) for r in rows if r["what"] == "cast"]
    print(f"logged: {a.finger} {a.what} {a.grams:.2f} g")
    if not tare or not cast:
        print("gel mass needs both a 'tare' weighing (before casting) and a 'cast' weighing (after trimming).")
        return
    gel0 = cast[-1] - tare[-1]
    gel = float(rows[-1]["grams"]) - tare[-1]
    print(f"gel when cast {gel0:.2f} g, gel now {gel:.2f} g, lost {100 * (1 - gel / gel0):.1f}% of its cast mass")
    after = [r for r in rows if r["what"] in ("cast", "day")]
    if len(after) >= 2:
        days = (float(after[-1]["t"]) - float(after[-2]["t"])) / 86400
        if days > 0.2:
            rate = 100 * (float(after[-2]["grams"]) - float(after[-1]["grams"])) / gel0 / days
            verdict = "READY: below 1% per day" if abs(rate) < 1.0 else "keep drying: above 1% per day"
            print(f"change since the last weighing: {rate:.2f}% of cast gel mass per day. {verdict}")


def cmd_note(a):
    if not a.text:
        raise SystemExit('use: python collect.py note --finger F01 --text "what happened"')
    add_row("notes.csv", ["date", "finger", "text"], [now(), a.finger, a.text])
    print("added to notes.csv")


def cmd_scale(a):
    dev, c = Readout(a.dev), cfg_load()
    input("Cradle on the load cell, nothing in it. Press Enter.")
    zero = np.mean([dev.load_raw() for _ in range(20)])
    grams = float(input("Rest a known mass in the cradle. Type its mass in grams: "))
    loaded = np.mean([dev.load_raw() for _ in range(20)])
    c["hx_zero"], c["hx_per_n"] = zero, (loaded - zero) / (grams / 1000 * G)
    cfg_save(c)
    print(f"saved: {c['hx_per_n']:.0f} counts per newton. Check: reading now {force_n(dev, c):.3f} N, "
          f"expected {grams / 1000 * G:.3f} N with the mass still in place")


# ----------------------------------------------------------------------------- presses by hand

def show_hole(side, i, j):
    """
    Text picture of the template seen from above, on the cartridge lying gel up in the cradle: the E0 end on the
    left and the row of bolts E0 E1 E2 at the bottom, as on my carriers (E0 to E7 run counterclockwise seen from
    the gel side). The bolts are named on each side so I can check the picture against the cartridge.
    """
    here = 0 if side == "A" else 1
    print("             bolts E6  E5  E4")
    print("        E0 end" + " " * 13 + "E2 end")
    for jj in (2, 1, 0):
        cells = ["X" if (ii, jj) == (i, j) else ("o" if (ii + jj) % 2 == here else ".") for ii in range(4)]
        left, right = ("<<", "  ") if side == "A" else ("  ", ">>")
        mark = left if jj == 1 else "  "
        tail = right if jj == 1 else "  "
        print(f"     {mark} |  " + "    ".join(cells) + f"  | {tail}")
    print("             bolts E0  E1  E2")
    print("     X = press here, o = other holes in this position, arrows = the notched end of the template")


# Checks after every 6 hand presses (one round in one template position) and after every seating of the template.
# I set the limits from H1 on F01, 14 Dec: over the 25 good half rounds no electrode's pairs moved more than 0.0006
# beyond the rest of the gel from one half to the next, no resting share wandered more than 0.0018 within a half, the
# resting noise stayed at 0.0021 to 0.0024 and the signal was 4.1 to 6.8 times the noise. In the first half after E5
# came off its pairs read 0.97, about 0.5 beyond the rest, and the signal was 3.3 times the noise.
SHARE_OK = (0.1, 0.9)       # outside this an electrode is cut off (near 1) or two electrodes are joined (near 0)
SHIFT_MAX = 0.01            # one electrode's pairs moving this much more than the rest of the gel since the last check
WANDER_MAX = 0.02           # one resting share wandering this far from its median within a round
NOISE_RISE = 1.5            # resting noise this many times the last good round's
SNR_MIN = 3.5               # signal at 0.5 N and above over the resting noise, worked out as analyze.py check does
# Presses that stop below 1 N (--fmax 0.5 in the cut stage) are judged from frames at half their stop force and up,
# against SNR_MIN cut in the same proportion. Faking half-force presses from the H1 presses on F01 to F04 (each press cut
# off at its first frame over 0.55 N), the signal from 0.25 N up came to 0.47 to 0.59 of the full-force check's (F03
# 2.6 times the noise, worst half 2.1), where at 0.5 N and up 88% of F03's halves and 35% of F01's fell under 3.5.


def own_pairs(e):
    return [k for k, p in enumerate(PAIRS) if e in p]


def rest_noise(f, pairs):
    """Resting noise from pairs of back-to-back unloaded frames, in the units of analyze.py check."""
    return float(np.median([np.linalg.norm(f[i] - f[j]) / np.sqrt(2) for i, j in pairs]))


def rest_ref(raw, pairs, noise=None):
    """What the next check compares against: the median share of each pair, and the resting noise."""
    return dict(span=np.median(features(raw)[1], axis=0), noise=noise or rest_noise(feature_vector(raw), pairs))


def rest_problems(raw, pairs, ref):
    """
    raw: unloaded frames (n, 28, 8). pairs: back-to-back frames among them, for the noise.
    ref: rest_ref of the last good round, or None. Returns a list of (what I found, what to check).
    """
    span = features(raw)[1]
    hi, lo = (span > SHARE_OK[1]).any(0), (span < SHARE_OK[0]).any(0)
    if hi.all():
        return [(f"every pair reads above {SHARE_OK[1]}, so the board sees no gel",
                 "is the fingertip in the cradle with all eight leads on?")]
    out = []
    cut = [e for e in range(N_EL) if hi[own_pairs(e)].all()]
    for e in cut:
        out.append((f"E{e} is cut off: all 7 of its pairs read {span[:, own_pairs(e)].max():.2f}",
                    f"check the E{e} lead, its clip and its resistor"))
    for k, (a, b) in enumerate(PAIRS):
        if lo[k]:
            out.append((f"E{a} and E{b} look joined: their pair reads {span[:, k].min():.2f}",
                        f"check that the E{a} and E{b} leads and resistors are not touching"))
        elif hi[k] and a not in cut and b not in cut:
            out.append((f"E{a}-E{b} reads {span[:, k].max():.2f}", f"check the E{a} and E{b} leads"))
    if out:
        return out
    med = np.median(span, axis=0)
    wander = np.abs(span - med).max(axis=0)
    if (wander > WANDER_MAX).any():
        bad = np.where(wander > WANDER_MAX)[0]
        e = int(np.bincount(np.array(PAIRS)[bad].ravel(), minlength=N_EL).argmax())
        out.append((f"{len(bad)} resting shares wandered up to {wander.max():.3f} within the round, most of them on E{e}",
                    f"a lead may be loose, E{e} first"))
    if ref is not None:
        d = med - ref["span"]
        d = d - np.median(d)                    # the whole gel drifts with the room, so I look for one electrode on its own
        for e in range(N_EL):
            s = float(np.median(d[own_pairs(e)]))
            if abs(s) > SHIFT_MAX:
                out.append((f"E{e}'s pairs moved {s:+.3f} more than the rest of the gel since the last good round",
                            f"its contact changed: check the E{e} lead and clip"))
        noise = rest_noise(feature_vector(raw), pairs)
        if noise > NOISE_RISE * ref["noise"]:
            out.append((f"the resting noise is {noise / ref['noise']:.1f} times the last good round's",
                        "is the charger or the arm plugged in, or a lead loose?"))
    return out


def round_problems(rows, ref, fmax=1.0):
    """rows: (raw, meta) of some presses, pressed up to fmax newtons. Returns (problems, rest_ref of them, signal over noise)."""
    scale = min(1.0, fmax)                                     # below 1 N the signal is judged at the force pressed
    f_sig, snr_min = 0.5 * scale, SNR_MIN * scale
    raw = np.array([r for r, _ in rows])
    press = np.array([m["press"] for _, m in rows])
    step = np.array([m["step"] for _, m in rows])
    force = np.array([m["force_n"] for _, m in rows])
    f = feature_vector(raw)
    ids = list(dict.fromkeys(press))
    rest = np.where(step == 0)[0]
    pairs = [tuple(np.where(rest_k)[0][:2]) for rest_k in (press[rest] == k for k in ids)]   # indices into rest
    out = rest_problems(raw[rest], pairs, ref)
    sig = []
    for k in ids:
        un = np.where((press == k) & (step == 0))[0]
        hit = np.where((press == k) & (step > 0) & (force >= f_sig))[0]
        if len(un) and len(hit):
            sig.append(np.linalg.norm(f[hit] - f[un].mean(0), axis=1).mean())
    noise = rest_noise(f[rest], pairs)
    snr = float(np.median(sig) / noise) if sig else 0.0
    empty = sum(1 for k in ids if not ((press == k) & (step > 0)).any())
    if 4 * empty >= len(ids):
        out.append((f"{empty} of the {len(ids)} presses kept no pressed frame", "is the load cell lead on? Press slowly"))
    if snr < snr_min:
        out.append((f"the signal is only {snr:.1f} times the resting noise"
                    + (" (good half rounds on 14 Dec: 4.1 to 6.8)" if scale == 1 else
                       f" at {f_sig:.2f} N and above, under the {snr_min:.2f} this check needs at --fmax {fmax:g}"),
                    "is the stylus reaching the skin, and are the leads on?"))
    return out, rest_ref(raw[rest], pairs, noise), snr


def last_round(path, finger, stage):
    """rest_ref of the last 12 presses this fingertip and stage already have in the log, or None."""
    if not os.path.exists(path):
        return None
    meta, raw = load(path)
    m = (meta["finger"] == finger) & (meta["stage"] == stage)
    ids = np.unique(meta["press"][m])[-12:]                        # press ids count up with time
    if not len(ids):
        return None
    rest = np.where(m & np.isin(meta["press"], ids) & (meta["step"] == 0))[0]
    pairs = [tuple(np.where(meta["press"][rest] == k)[0][:2]) for k in ids]
    return rest_ref(raw[rest], [p for p in pairs if len(p) == 2])


def position_counts(path, finger, stage):
    """Presses this fingertip and stage already have in each template position."""
    a_holes = {tuple(np.round(grid_uv(i, j), 3)) for i, j in GRID if (i + j) % 2 == 0}
    count = {"A": set(), "B": set()}
    for r in read_rows(path):
        if r["finger"] == finger and r["stage"] == stage:
            side = "A" if (round(float(r["u"]), 3), round(float(r["v"]), 3)) in a_holes else "B"
            count[side].add(r["press"])
    return {k: len(v) for k, v in count.items()}


def rest_check(dev, ref, n=10):
    """Takes n back-to-back resting frames (about 5 s) and checks them. Returns (problems, rest_ref of them)."""
    raw = np.array([dev.frame()[1] for _ in range(n)])
    pairs = [(i, i + 1) for i in range(0, n - 1, 2)]
    return rest_problems(raw, pairs, ref), rest_ref(raw, pairs)


def wait_for_fix(dev, ref, problems):
    """Shows the problems until a fresh resting check passes. Returns ('fixed' | 'keep' | 'stop', rest_ref)."""
    while True:
        print("\n   CHECK FAILED")
        for what, hint in problems:
            print(f"   - {what}: {hint}")
        try:
            r = input("   Fix it, seat the template with the stylus clear of the skin and press Enter to check again "
                      "(k: carry on as it is, q: stop): ").strip().lower()
        except KeyboardInterrupt:
            r = "q"
        if r in ("k", "q"):
            return ("keep" if r == "k" else "stop"), ref
        problems, now_ref = rest_check(dev, ref)
        if not problems:
            print("   the resting check passes now")
            return "fixed", dict(now_ref, noise=ref["noise"] if ref else now_ref["noise"])


def set_aside(path, rows):
    log = Log(path)
    for raw, m in rows:
        log.row(raw, **m)
    log.f.close()


def presses_in(rows):
    return len({m["press"] for _, m in rows})


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "es" if word.endswith("s") else "s")


def cmd_hand(a):
    from serial import SerialException
    dev, c = Readout(a.dev), cfg_load()
    board_lost = (SerialException, NoReply)                    # the USB lead came out, or the Arduino stopped answering
    need(c, "hx_per_n", "run 'python collect.py scale' first")
    path = a.out or f"presses_{a.finger}.csv"
    aside = os.path.splitext(path)[0] + "_setaside.csv"
    ref = last_round(path, a.finger, a.stage)                   # the last presses already in the log, if any
    log = Log(path)
    rng = np.random.default_rng()
    press = int(time.time())                                   # unique press ids across runs
    # One half is the 6 presses of one round in one template position. I press `block` rounds in position A, then
    # the same rounds in position B, and so on, so the template is turned once per block instead of every round.
    block = max(1, min(a.block, a.rounds))
    halves = [(f"round {r + 1} of {a.rounds}", side)
              for b in range(0, a.rounds, block) for side in "AB" for r in range(b, min(b + block, a.rounds))]
    # a run stopped part way through a block leaves one position ahead, so the next run first evens them up
    have = position_counts(path, a.finger, a.stage)
    gap, short = abs(have["A"] - have["B"]), ("B" if have["A"] > have["B"] else "A")
    if gap:
        n_extra = gap // 6 if gap % 6 == 0 else 0
        print(f"{path} has {have['A']} presses in position A and {have['B']} in position B for {a.finger}, stage {a.stage}: "
              + (f"I start with {n_extra} extra half round{'s' if n_extra > 1 else ''} in position {short} to even them up."
                 if n_extra else "not a whole number of half rounds, so I leave them as they are."))
        halves = [(f"extra round {r + 1} of {n_extra}", short) for r in range(n_extra)] + halves
    target = max(have.values()) + 6 * a.rounds                 # presses in each position once this run is done
    kept = {"A": 0, "B": 0}
    seated = None                                              # the position the template is in
    lost = None                                                # (where, rows, error) if the board dropped out

    def note(text):
        add_row("notes.csv", ["date", "finger", "text"], [now(), a.finger, f"hand presses, stage {a.stage}: " + text])

    h = 0
    while h < len(halves):
        label, side = halves[h]
        where = f"{label}, position {side}"
        rows = []                                              # this half's frames go to the log only once it passes
        try:
            if side != seated:
                end_name = "E0, E7 and E6" if side == "A" else "E2, E3 and E4"
                input(f"\n{where[0].upper() + where[1:]}. Seat the template with its notch at the end "
                      f"with leads {end_name}. Press Enter.")
                # seating the template can knock a lead, so I check the leads at rest before the first press after it
                since = "the last presses in the log" if seated is None else "the last check's"
                seated = side
                problems, seat_ref = rest_check(dev, ref)
                began = "pass"
                if problems:
                    began, fixed_ref = wait_for_fix(dev, ref, problems)
                    if began == "fixed":
                        seat_ref = fixed_ref
                    note(f"the check after seating the template for {where} found " + "; ".join(w for w, _ in problems)
                         + {"fixed": ". The resting check then passed and I went on pressing.",
                            "keep": ". I carried on as it was.", "stop": ". I stopped there."}[began])
                    if began == "stop":
                        break
                else:
                    print(f"   leads checked: all 28 pairs at {seat_ref['span'].min():.2f} to {seat_ref['span'].max():.2f}"
                          + (f", resting noise {seat_ref['noise'] / ref['noise']:.1f} times {since}" if ref else ""))
                if ref and began != "keep":
                    seat_ref["noise"] = ref["noise"]           # 6 or 12 presses give a steadier noise than 10 frames
                ref = seat_ref
            else:
                print(f"\n{where[0].upper() + where[1:]}. The template stays where it is.")
            temp, rh = env(dev)
            holes = [(i, j) for i, j in GRID if (i + j) % 2 == (0 if side == "A" else 1)]
            order = [holes[k] for k in rng.permutation(len(holes))]
            starts = []                                        # where each press of this half starts in rows
            while True:
                # r at the next prompt takes the last press back, for a press made at the wrong place: the stylus in
                # the wrong hole, slipped out of it, or on the template. Its frames go to the set-aside file.
                done = len(starts)
                if done == len(order):
                    r = input(f"   Press Enter to check these {done} presses (r: redo the last press). ")
                else:
                    i, j = order[done]
                    show_hole(side, i, j)
                    r = input("Stylus in hole X, tip clear of the skin. Press Enter, then push down slowly and lift off"
                              + (" (r: redo the last press). " if done else ". "))
                if r.strip().lower() == "r":
                    if not done:
                        print("   nothing to redo yet in this half")
                        continue
                    s = starts.pop()
                    set_aside(aside, rows[s:])
                    bad = rows[s][1]
                    del rows[s:]
                    note(f"I redid the press at x {bad['x_mm']:.1f} mm, y {bad['y_mm']:.1f} mm in {where}; "
                         f"the first try went to {aside}.")
                    print(f"   took that press back (its frames went to {aside}); press that hole again")
                    continue
                if done == len(order):
                    break
                u, v = grid_uv(i, j)
                starts.append(len(rows))
                zero = np.mean([dev.load_raw() for _ in range(5)])             # re-zero every press
                meta = dict(finger=a.finger, stage=a.stage, press=press, u=u, v=v,
                            x_mm=u * WIN_L, y_mm=v * WIN_W, temp_c=temp, rh=rh)
                for _ in range(2):                                             # two unloaded frames per press
                    _, raw = dev.frame()
                    rows.append((raw, dict(t=time.time(), step=0, force_n=0.0, **meta)))
                n, peak, t0 = 0, 0.0, time.time()
                while time.time() - t0 < a.timeout:
                    hx, raw = dev.frame()
                    f1 = (hx - zero) / c["hx_per_n"]                           # force just before the frame
                    f2 = (dev.load_raw() - zero) / c["hx_per_n"]               # and just after it
                    f = (f1 + f2) / 2
                    peak = max(peak, f)
                    bar = "#" * int(np.clip(20 * f / a.fmax, 0, 30))
                    print(f"\r   {f:5.2f} N |{bar:<30}| stop at {a.fmax:.1f} N ", end="", flush=True)
                    steady = abs(f2 - f1) < max(0.10, 0.3 * f)                 # the force changed little while the frame was taken
                    if 0.02 < f <= 1.5 * a.fmax and steady:
                        n += 1
                        rows.append((raw, dict(t=time.time(), step=n, force_n=f, **meta)))
                    if peak > 0.3 * a.fmax and f < 0.02:                       # pressed and released
                        break
                press += 1
                slow = "" if n >= 4 else "  (few frames: press more slowly next time)"
                print(f"\r   press {sum(kept.values()) + presses_in(rows)}: peak {peak:.2f} N, {n} frames kept{slow}" + " " * 20)
        except KeyboardInterrupt:
            if rows:
                set_aside(aside, rows)
                print(f"\nstopped half way through {where}: its {presses_in(rows)} presses went to {aside}")
            break
        except board_lost as e:
            lost = (where, rows, e)
            break
        # I check after every 6 presses, so a lead that comes loose costs at most 6 presses
        problems, half_ref, snr = round_problems(rows, ref, a.fmax)
        result = "pass"
        if problems:
            try:
                result, fixed_ref = wait_for_fix(dev, ref, problems)
            except board_lost as e:
                lost = (where, rows, e)
                break
            note(f"the check after {where} found " + "; ".join(w for w, _ in problems)
                 + {"fixed": f". The resting check then passed; I set its {presses_in(rows)} presses aside in {aside} and repeated them.",
                    "keep": ". I kept them as they were.",
                    "stop": f". I set its {presses_in(rows)} presses aside in {aside} and stopped."}[result])
        else:
            print(f"   {where} checked: all 28 pairs at {half_ref['span'].min():.2f} to {half_ref['span'].max():.2f}, "
                  f"resting noise {half_ref['noise'] / ref['noise']:.1f} times the last check's, signal {snr:.1f} times the noise. Kept.")
        if result in ("pass", "keep"):
            for raw, m in rows:
                log.row(raw, **m)
            kept[side] += presses_in(rows)
            ref = half_ref
            h += 1
            continue
        set_aside(aside, rows)
        if result == "stop":
            break
        ref = fixed_ref
        print(f"   repeating {where}")
    if lost:
        where, rows, e = lost
        if rows:
            set_aside(aside, rows)
        print(f"\nTHE READOUT DROPPED OUT during {where} ({type(e).__name__}: {e}). Check that the Arduino's USB lead is in "
              f"at both ends." + (f" This half's {plural(presses_in(rows), 'press')} went to {aside}." if rows else ""))
        note(f"the readout dropped out during {where} ({type(e).__name__}: {e})"
             + (f"; its {plural(presses_in(rows), 'press')} went to {aside}." if rows else ", before its first press."))
    print(f"\n{sum(kept.values())} presses added: {kept['A']} in position A, {kept['B']} in position B.")
    log.f.close()
    file_summary(path, a.finger)
    have = position_counts(path, a.finger, a.stage)
    left = max(0, (target - max(have.values())) // 6)
    if have["A"] != have["B"]:
        print(f"For stage {a.stage} the log has {have['A']} presses in position A and {have['B']} in position B, so the 12 points "
              "are uneven. The next run with this fingertip and stage presses the missing half rounds first.")
    if left or have["A"] != have["B"]:
        print(f"To finish this run, start it again with --rounds {left}"
              + (" (it then only presses the missing half rounds)." if not left else "."))


# ----------------------------------------------------------------------------- presses with the arm

def cmd_arm(a):
    arm = Arm(a.arm)
    fb = arm.feedback()
    print("found the arm on", arm.port)
    print("joint angles, rad:", "  ".join(f"{k} {float(fb[f]):+.3f}" for k, f in zip(Arm.KEYS, Arm.FB)))
    print("joint loads:      ", "  ".join(f"{k} {fb.get(k, '?')}" for k in ["tB", "tS", "tE", "tT", "tR", "tG"]))
    print(f"supply: {float(fb.get('v', 0)) / 100:.1f} V")
    if all(k in fb for k in ("x", "y", "z")):
        print(f"position, mm: x {float(fb['x']):.1f}  y {float(fb['y']):.1f}  z {float(fb['z']):.1f} (teach uses these to measure the lift height)")
    else:
        print("the reply has no x, y, z, so teach cannot measure the lift height; check asks for the gap instead")
    if input("Type y and Enter to open and close the gripper a little as a motion test: ").strip().lower() == "y":
        g = float(fb["g"])
        arm.grip(max(Arm.LO[5], g - 0.3), spd=400, acc=20)
        time.sleep(1.2)
        arm.grip(g, spd=400, acc=20)
    arm.close()


CORNERS = ("E0", "E2", "E6", "E4")
CORNER_UV = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
CARRIER = f"""\
Each corner of the window is named after the lead beside it on the carrier:
    E0, E1, E2 run along one long side and E6, E5, E4 along the other; E7 sits between E0 and E6, E3 between E2 and E4.
    E0 to E2 is {WIN_L:g} mm, along the jaw. E0 to E6 is {WIN_W:g} mm, across it. E4 is diagonally opposite E0.
Find each corner by its lead, not by left and right: left and right swap between looking from above and from the gel side."""
CORNER_PROMPTS = ["corner nearest E0 (u=0 v=0), beside the E0 lead; probe tip just touching the skin",
                  f"corner nearest E2 (u=1 v=0), beside the E2 lead, {WIN_L:g} mm from E0 along the jaw with E1 halfway; "
                  f"just touching",
                  f"corner nearest E6 (u=0 v=1), beside the E6 lead, {WIN_W:g} mm from E0 across the jaw with E7 between; "
                  f"just touching",
                  "corner nearest E4 (u=1 v=1), beside the E4 lead, diagonally opposite E0; just touching"]

# The arm's own geometry in mm, as its firmware uses it to report x, y, z: it matches the x, y, z of eight of my
# taught poses to a millionth of a mm. Shoulder, elbow and wrist turn about parallel axes, angles from straight up.
UPPER = (236.82, 30.00)          # shoulder to elbow: along the upper arm, and the offset across it
FORE = 144.49                    # elbow to wrist
HAND = (171.67, 13.69)           # wrist to the gripper point the firmware reports: along the gripper, and across it


def gripper_rz(q):
    """How far the gripper point is from the base axis and above the shoulder axis, in mm, at pose q."""
    s, e = q[1], q[2]
    p = q[1] + q[2] + q[3]                                     # the gripper's angle
    r = UPPER[0] * np.sin(s) + UPPER[1] * np.cos(s) + FORE * np.sin(s + e) + HAND[0] * np.sin(p) + HAND[1] * np.cos(p)
    z = UPPER[0] * np.cos(s) - UPPER[1] * np.sin(s) + FORE * np.cos(s + e) + HAND[0] * np.cos(p) - HAND[1] * np.sin(p)
    return np.array([r, z])


def gripper_xyz(q):
    """The x, y, z in mm that the arm's firmware reports for pose q."""
    r, z = gripper_rz(q)
    return np.array([r * np.cos(q[0]), r * np.sin(q[0]), z])


def straight_up(q, height=LIFT_MM):
    """
    The joint move that raises the gripper, and the pad on it, height mm straight up from pose q. The shoulder and
    elbow lift it, the wrist turns back what they turn so the gripper keeps its angle, the base and roll stay still.
    The gripper moves without turning, so every point on it, the pad too, rises exactly height mm.
    """
    q = np.asarray(q, dtype=float)
    goal = gripper_rz(q) + np.array([0.0, height])
    d = np.zeros(6)
    for _ in range(20):
        s, se = q[1] + d[1], q[1] + d[1] + q[2] + d[2]
        err = goal - gripper_rz(q + d)
        if np.abs(err).max() < 1e-9:
            break
        upper_r = UPPER[0] * np.cos(s) - UPPER[1] * np.sin(s)    # how r and z change as the shoulder turns ...
        upper_z = -UPPER[0] * np.sin(s) - UPPER[1] * np.cos(s)
        jac = np.array([[upper_r + FORE * np.cos(se), FORE * np.cos(se)],   # ... and the elbow, the gripper's angle held
                        [upper_z - FORE * np.sin(se), -FORE * np.sin(se)]])
        ds, de = np.linalg.solve(jac, err)
        d[1], d[2], d[3] = d[1] + ds, d[2] + de, d[3] - ds - de
    return d


def vertical_lift(corners):
    """The lift for these corners: LIFT_MM straight up, worked out at the middle of the window."""
    return straight_up(np.mean(np.asarray(corners, dtype=float), axis=0), LIFT_MM)


def lift_motion(q, lift):
    """
    What one lift does to the gripper point at pose q, by the arm's geometry: mm up, mm out along the jaw (away
    from the base), mm sideways (anticlockwise seen from above), and how far it turns the gripper, in degrees.
    """
    q, lift = np.asarray(q, dtype=float), np.asarray(lift, dtype=float)
    (r0, z0), (r1, z1) = gripper_rz(q), gripper_rz(q + lift)
    return dict(up=float(z1 - z0), out=float(r1 - r0), side=float(0.5 * (r0 + r1) * lift[0]),
                turn=float(np.degrees(lift[1] + lift[2] + lift[3])))


def lift_tilt(lift):
    """
    How far a lift turns the gripper, in degrees, and which way: its angle (shoulder + elbow + wrist, which turn
    about parallel axes), the roll, or the base. A straight lift turns none of them: the pad goes up without
    tilting or swinging sideways.
    """
    d = np.degrees(np.asarray(lift, dtype=float)[:5])
    turns = {"gripper's angle": d[1] + d[2] + d[3], "roll": d[4], "base": d[0]}
    name = max(turns, key=lambda k: abs(turns[k]))
    return abs(float(turns[name])), name


def lift_words(q, lift):
    """What a lift does at pose q, in words."""
    m = lift_motion(q, lift)
    return (f"{m['up']:.1f} mm up, {abs(m['out']):.1f} mm {'out along the jaw' if m['out'] >= 0 else 'in toward the base'}"
            f" and {abs(m['side']):.1f} mm sideways, turning the gripper {m['turn']:+.1f} degrees")


def hold_still(arm, n=3):
    """
    The pose the arm is held in, averaged over n readings: joint angles, and the x, y, z in mm that the arm's
    firmware works out from them, or None when its reply has no x, y, z.
    """
    fbs = [arm.feedback() for _ in range(n)]
    q = np.mean([[float(fb[k]) for k in arm.FB] for fb in fbs], axis=0)
    has = all(k in fbs[0] for k in ("x", "y", "z"))
    return q, (np.mean([[float(fb[k]) for k in ("x", "y", "z")] for fb in fbs], axis=0) if has else None)


def reach_mm(spots):
    """How far the E0 corner is from the base axis: from the arm's x, y when I have them, else a rough figure."""
    if spots and spots[0] is not None:
        return max(float(np.hypot(spots[0][0], spots[0][1])), 50.0)
    return R_GUESS_MM


def base_turn(corners, spots):
    """How far the taught corners turn the base, and how far a window WIN_W wide needs at this reach, in degrees."""
    b = np.asarray(corners, dtype=float)[:, 0]
    return float(np.degrees(b.max() - b.min())), float(np.degrees(WIN_W / reach_mm(spots)))


def gripper_angles(corners):
    """
    How far the gripper points up or down at each corner compared with E0, in degrees. Shoulder, elbow and wrist
    turn about parallel axes, so their sum is the gripper's angle, and with it the pad's.
    """
    q = np.asarray(corners, dtype=float)
    a = np.degrees(q[:, 1] + q[:, 2] + q[:, 3])
    return a - a[0]


def corner_problem(corners, spots):
    """
    What is grossly wrong with four taught corners, in words, or None. The x, y, z the arm reports belong to a
    point on the gripper, not to the pad, so a few degrees of tilt between corners shifts them by several mm:
    only mistakes far beyond that count, such as a corner on top of another or two corners swapped. Nothing here
    says which way round the window should be: corners taught mirrored pass, and only looking tells, which is
    why teach shows each corner before saving.
    """
    span, need = base_turn(corners, spots)
    msgs = []
    tilt = gripper_angles(corners)
    if tilt.max() - tilt.min() > PITCH_DEG:
        worst = int(np.argmax(np.abs(tilt)))
        msgs.append(f"The gripper points {tilt.max() - tilt.min():.0f} degrees differently between corners ({CORNERS[worst]} "
                    f"{tilt[worst]:+.0f} against E0), so the pad is tilted differently at each. Move the arm without "
                    f"turning the wrist, so the gripper keeps the same angle at all four.")
    if span < 0.5 * need:
        msgs.append(f"The four corners differ by only {span:.1f} degrees at the base. The window is {WIN_W:g} mm wide, which "
                    f"at this reach takes about {need:.0f} degrees, so the corners across the window sit almost on top of "
                    f"the near ones and presses there land on the wrong side. Turn the whole arm at the base to reach them.")
    if spots:
        s = np.asarray(spots, dtype=float)
        along, across = float(np.hypot(*(s[1] - s[0])[:2])), float(np.hypot(*(s[2] - s[0])[:2]))
        if not 0.5 * WIN_L <= along <= 1.6 * WIN_L or not 0.5 * WIN_W <= across <= 1.6 * WIN_W:
            msgs.append(f"The arm puts E0 to E2 at {along:.1f} mm (window {WIN_L:g}) and E0 to E6 at {across:.1f} mm "
                        f"(window {WIN_W:g}): the corners do not span the window.")
        ring = s[[0, 1, 3, 2], :2]                             # E0, E2, E4, E6: round the window in turn
        side = np.roll(ring, -1, axis=0) - ring
        nxt = np.roll(side, -1, axis=0)
        bend = side[:, 0] * nxt[:, 1] - side[:, 1] * nxt[:, 0]   # which way the outline bends at each corner
        if not (np.all(bend > 0) or np.all(bend < 0)):
            msgs.append("Going E0, E2, E4, E6 the corners do not run round the window but cross over it, as when two "
                        "of them are swapped, such as E2 with E4, or E6 with E4.")
        r = np.hypot(s[:, 0], s[:, 1])                         # distance from the base axis
        out = float((r[1] - r[0]) + (r[3] - r[2])) / 2         # how far the arm reaches in or out from E0 to E2
        if abs(out) < 0.5 * WIN_L:
            msgs.append(f"From E0 to E2 the arm should reach about {WIN_L:g} mm in or out along the jaw, but it moves "
                        f"{abs(out):.0f} mm: E2 is {WIN_L:g} mm along the jaw from E0, and E6 is {WIN_W:g} mm across it.")
    return " ".join(msgs) or None


def corner_report(spots):
    """
    Prints how far apart the arm's x, y, z put the corners. They belong to a point on the gripper, not to the pad,
    so they are a rough check only, and their heights say more about the gripper's tilt than the pad's: check
    measures the real surface height at each point.
    """
    s = np.asarray(spots, dtype=float)
    along, across = float(np.hypot(*(s[1] - s[0])[:2])), float(np.hypot(*(s[2] - s[0])[:2]))
    print(f"from the arm, roughly: E0 to E2 {along:.1f} mm (window {WIN_L:g}), E0 to E6 {across:.1f} mm (window {WIN_W:g})")


def show_corners(arm, c, height=SHOW_MM):
    """
    With the motors on, brings the pad height mm straight above each corner in c in turn and asks whether the probe
    stands under the corner of that name. Ends above E4, 20 mm higher and at least PARK_MM up, as every run ends.
    Returns the names of the corners where it did not.
    """
    wrong, q = [], None
    if arm.target is not None:                                 # back up to where I let go of it, learning its sag
        arm.goto(arm.target, seconds=0.5, fix=6, learn=True)
    for n, (name, (u, v)) in enumerate(zip(CORNERS, CORNER_UV)):
        q = touch_pose(c, u, v) + mm(c, height)
        if n == 0:
            approach(arm, c, q)                                # from above, then straight down
        else:
            glide(arm, q, seconds=1.5, steps=15)
        if ask_yn(f"{name}: is the probe tip right under the {name} corner of the window, about {height:g} mm below "
                  f"the pad?") == "n":
            wrong.append(name)
    glide(arm, q + mm(c, min(max(20.0, PARK_MM - height), room_mm(arm, q, c))), seconds=1.0, steps=10)
    return wrong


def cmd_teach(a):
    """
    Stores the four corners of the window, taught by moving the limp arm by hand. The lift is not taught: it comes
    from the arm's own geometry, LIFT_MM straight up with the gripper keeping its angle. Before saving, the arm
    shows each corner from --show mm above, and nothing is saved unless the probe stood under every one.
    """
    if a.show < 10.0:
        raise SystemExit(f"--show is how far above each corner the arm shows it, in mm, at least 10 (default {SHOW_MM:g}): "
                         f"the arm drops once its motors are on")
    arm, c = Arm(a.arm), cfg_load()
    print(CARRIER)
    while True:
        print("The arm may drive itself to its start pose before the motors let go. Keep hands and the rig clear,")
        print("then catch the forearm as soon as it stops.")
        input("Press Enter to switch the motors off.")
        arm.limp()
        while True:
            corners, spots = [], []
            for nm in CORNER_PROMPTS:
                input(f"Move the arm by hand to: {nm}. Hold it still and press Enter.")
                q, xyz = hold_still(arm)
                corners.append(q)
                spots.append(xyz)
            spots = None if any(s is None for s in spots) else spots
            problem = corner_problem(corners, spots)
            if problem is None:
                break
            print(problem)
            if not ask("Teach the four corners again?"):
                break
        input("Lift the arm about 5 cm above the probe and hold it there. Press Enter and the motors lock again.")
        arm.stiff()
        p = np.array(corners)
        p[:, 5] = G_OPEN                                       # the gripper stays wide open in every press pose
        lift = vertical_lift(p)
        input(f"Let go of the arm and keep hands clear: it may drop a little, then it comes back up and shows each corner "
              f"from {a.show:g} mm above. Press Enter.")
        wrong = show_corners(arm, dict(touch=p.tolist(), lift=lift.tolist(), lift_mm=LIFT_MM), a.show)
        if not wrong:
            break
        print(f"The probe was not under {', '.join(wrong)}, so these corners are not saved.")
        if not ask("Teach the four corners again?"):
            arm.close()
            raise SystemExit(f"Nothing saved: {CFG} keeps the corners it had.")
    c["touch"], c["keys"], c["lift"], c["lift_mm"] = p.tolist(), arm.keys, lift.tolist(), LIFT_MM
    for k in ("touch_taught", "contact", "before_adjust"):     # all about corners taught before these
        c.pop(k, None)
    if spots:
        c["touch_xyz"] = np.asarray(spots, dtype=float).tolist()
    else:
        c.pop("touch_xyz", None)
    cfg_save(c)
    print("saved the four corners to " + CFG)
    print(f"the lift goes {LIFT_MM:g} mm straight up, from the arm's geometry: "
          + "  ".join(f"{k} {np.degrees(x):+.2f}" for k, x in zip(arm.keys[1:4], lift[1:4])) + " degrees")
    along = np.abs(p[1] - p[0])[:5].max()
    across = np.abs(p[2] - p[0])[:5].max()
    print(f"largest joint change: E0 to E2 corner {along:.3f} rad, E0 to E6 corner {across:.3f} rad")
    if min(along, across) < 0.005:
        print("WARNING: one of these is close to zero. Two poses are the same. Run teach again and move the arm between prompts.")
    span, wide = base_turn(p, spots)
    print(f"the corners turn the base by {span:.1f} degrees; a {WIN_W:g} mm window needs about {wide:.0f}")
    print("the gripper's angle against E0: " + ", ".join(f"{n} {x:+.1f}" for n, x in zip(CORNERS[1:], gripper_angles(p)[1:]))
          + f" degrees (the same everywhere is best; up to {PITCH_DEG:g} apart is fine)")
    if spots:
        corner_report(spots)
    arm.close()


def touch_pose(c, u, v):
    t = np.array(c["touch"])
    return (1 - u) * (1 - v) * t[0] + u * (1 - v) * t[1] + (1 - u) * v * t[2] + u * v * t[3]


def lift_mm(c):
    """How far one lift raises the pad, in mm: LIFT_MM by the arm's geometry, as teach saves it, or what check measured."""
    return float(c.get("lift_mm", LIFT_MM))


def mm(c, x):
    """The joint move for x mm along the lift."""
    return np.array(c["lift"]) * (x / lift_mm(c))


def room_mm(arm, q, c):
    """How far the arm can go from q along the lift, in mm, before a joint comes within MARGIN of its limit."""
    lift = np.array(c["lift"])
    room = np.inf
    for j in np.flatnonzero(np.abs(lift[:5]) > 1e-6):
        edge = arm.HI[j] - MARGIN if lift[j] > 0 else arm.LO[j] + MARGIN
        room = min(room, max((edge - q[j]) / lift[j], 0.0) * lift_mm(c))
    return float(room)


def glide(arm, q, seconds=3.0, steps=30, settle=True, guard=None):
    """
    Moves to q in small steps along a straight line in joint space, so every joint arrives together.
    One big move command runs every servo at the same speed, so the joints with small changes finish
    early, and the last ones to finish swing the pad in from the side or drag it across the rig.
    settle=True ends with a goto, which corrects the last few counts and learns how far the arm sags there, so
    every later move allows for it: only for moves that end in free air. The press steps correct themselves.
    guard, when given, is called after every step: when it returns True the arm holds where it is and glide
    returns False. Otherwise glide returns True.
    """
    q = np.clip(np.asarray(q, dtype=float), arm.LO, arm.HI)
    q0 = arm.target if arm.target is not None else arm.read()  # from where it was told to be, not where it sags to
    dt = seconds / steps
    spd = np.abs(q - q0).max() / steps / arm.COUNT / dt * 1.3          # counts per second for the busiest joint
    for k in range(1, steps + 1):
        arm.send(q0 + (q - q0) * k / steps, spd=int(np.clip(spd, 40, 1500)), acc=30)
        time.sleep(dt)
        if guard is not None and guard():
            arm.send(arm.read(), spd=300, acc=30)              # hold where it is now
            return False
    if settle:
        arm.goto(q, seconds=0.5, learn=True)
    return True


class Blocked(Exception):
    """The load cell felt something while the pad should have been moving through air."""


def guarded(arm, dev, c, q, seconds, steps, where):
    """
    glide to q, settling at the end, while watching the load cell. When it reads more than F_GUARD above where it
    read at the start of the move, no further step is sent: the arm finishes the one it is on and stands still for
    CONFIRM_S, and the load cell is read again. A touch still presses then; a jolt, or a burst of electrical noise
    while the motors drive, has passed, and the move goes on. Only when the second reading is above F_GUARD too
    does the arm hold, and Blocked says what it felt and where. Returns the first readings that did not last, in
    newtons above the start of the move.
    """
    ref = float(np.median([dev.load_raw() for _ in range(3)]))
    jolts, felt = [], []

    def rise():
        return (float(dev.load_raw()) - ref) / c["hx_per_n"]

    def guard():
        f = rise()
        if f <= F_GUARD:
            return False
        time.sleep(CONFIRM_S)
        again = rise()
        if again > F_GUARD:
            felt.append((f, again))
            return True
        jolts.append(f)
        return False

    if not glide(arm, q, seconds=seconds, steps=steps, guard=guard):
        f, again = felt[-1]
        raise Blocked(f"the load cell felt {f:.2f} N {where}, and still {again:.2f} N with the arm standing still")
    return jolts


def approach(arm, c, wait, dev=None):
    """
    From wherever the arm is: up and over to HOVER_MM above the waiting pose over E0, then down along the lift.
    With dev, the way down watches the load cell and stops if anything touches, and the load cell jumps that did
    not last are returned.
    """
    hover = min(HOVER_MM, room_mm(arm, wait, c))
    if hover < HOVER_MM - 0.5:
        print(f"approach: hovering {hover:.0f} mm above the waiting pose instead of {HOVER_MM:.0f}, a joint is near its limit")
    glide(arm, wait + mm(c, hover), seconds=4.0, steps=40)
    if dev is None:
        glide(arm, wait, seconds=1.5, steps=15)
        return []
    return guarded(arm, dev, c, wait, 0.075 * hover, max(int(hover), 1), "on the way down to the waiting pose over E0")


def press_gain(a, c):
    """The servo gain for check and press: --pgain, else what check --save stored, else 0 (the firmware's own)."""
    return int(a.pgain) if a.pgain is not None else int(c.get("pgain", 0))


def raise_gain(arm, p):
    """Raises the position gain of joints 1 to 5 to p in stages: a jump can trip the current limit. 16 or less changes nothing."""
    for g in list(range(32, p, 16)) + ([p] if p > 16 else []):
        arm.gain(g)
        time.sleep(0.3)


def park(arm, c, clear, extra=0.0):
    """
    Straight up along the lift from wherever the arm stopped, then across to wait over E0, at least PARK_MM up.
    extra raises both by that many mm, for when something touched at the waiting height.
    """
    glide(arm, arm.read() + mm(c, clear + extra), seconds=0.6, steps=8, settle=False)
    e0 = touch_pose(c, 0, 0)
    glide(arm, e0 + mm(c, min(max(clear + extra, PARK_MM), room_mm(arm, e0, c))), seconds=1.0, steps=10)


def press_heights(a, c, arm):
    """The waiting and starting heights for this run, mm above the taught touch, checked against the joint limits."""
    clear = a.clear if a.clear is not None else float(c.get("clear", CLEAR_MM))
    up = a.up if a.up is not None else float(c.get("up", UP_MM))
    if not 0.05 <= a.step <= 1.0:
        raise SystemExit(f"--step is the press step in mm, from 0.05 to 1 (default {STEP_MM:g}); {a.step:g} is outside that")
    if up < 0:
        raise SystemExit("--up must be 0 or more")
    if clear < up + 2.0:
        raise SystemExit(f"--clear {clear:g} is too close to --up {up:g}: I want at least 2 mm between the waiting "
                         f"height and the start of a press")
    room = min(room_mm(arm, t, c) for t in np.array(c["touch"]))
    if clear > room:
        raise SystemExit(f"--clear {clear:g} mm would take a joint past its limit: with these taught poses it can be "
                         f"at most {room:.1f} mm")
    return clear, up


def step_down(arm, dev, c, a, start, zero, on_frame=None, max_steps=None):
    """
    Steps down from start, a.step mm at a time, until the force limit or max_steps (a.max_steps unless given).
    Returns the force after each step, in newtons, and why it stopped.
    """
    forces, f = [], 0.0
    for step in range(1, (max_steps or a.max_steps) + 1):
        arm.goto(start - mm(c, step * a.step), seconds=0.15, fix=1)
        time.sleep(a.hold)
        hx, raw = dev.frame()
        last, f = f, (hx - zero) / c["hx_per_n"]
        forces.append(f)
        if on_frame is not None:
            on_frame(step, f, raw)
        if f + max(0.0, f - last) >= a.fmax:           # stop if this step, or one more like it, passes the limit
            return forces, "force limit"
    return forces, "max steps"


def watch_down(arm, dev, c, t, top, bottom, zero):
    """
    The end of a press's drop, from top down to bottom mm above touch pose t, DROP_MM at a time, reading the load cell
    after every step, so a pad that sits higher than the corners say is felt here instead of pushed into unrecorded.
    Each step is a goto that nudges the joints until the encoders agree. Only told where to go, my arm's shoulder and
    elbow stop short while the wrist follows: in two traced runs on 12 Dec at gain 48, 5 of the 12 presses in each
    began with the pad 5 to 11 mm above where it was told, by the arm's geometry, and the first press step's nudge made
    all of that up in one lurch that hit the pad, at up to 0.49 N. Now the first step here makes that catch-up, well
    above the pad, and every reading is taken with the arm where it was told, give or take a mm or two.
    A reading above F_TOUCH counts when a second one, taken without moving further, is above it too: a jolt has passed
    by then. Returns the planned height of the step that touched (None if it got to bottom without touching), holding
    the arm there, and the readings that did not last.
    """
    def force():
        return (float(dev.load_raw()) - zero) / c["hx_per_n"]

    n = max(1, int(np.ceil((top - bottom) / DROP_MM - 1e-9)))
    jolts = []
    for i in range(1, n + 1):
        h = top - (top - bottom) * i / n
        arm.goto(t + mm(c, h), seconds=0.3, fix=3)
        f = force()
        if f > F_TOUCH:
            if force() > F_TOUCH:
                arm.send(arm.read(), spd=300, acc=30)         # hold where it touched
                return h, jolts
            jolts.append(f)
    return None, jolts


def start_touch(dev, c, a, zero):
    """
    Reads the load cell at the start of a press, once the arm has stood there for a.hold, before the first step. The
    drop's last nudged step, or the nudged rise after a touch, has just put the arm there, so nothing moves it here.
    A reading above F_TOUCH counts when a second one, CONFIRM_S later and without moving, is above it too. Returns that
    second reading if the pad presses at the start, else None, and the first reading if it did not last, else None.
    """
    def force():
        return (float(dev.load_raw()) - zero) / c["hx_per_n"]

    time.sleep(a.hold)
    f = force()
    if f <= F_TOUCH:
        return None, None
    time.sleep(CONFIRM_S)
    again = force()
    return (again, None) if again > F_TOUCH else (None, f)


def rise_to(arm, q):
    """
    Lifts the pad off to pose q after a touch, with a goto that nudges the joints until the encoders agree. Rising by
    plain sends, my arm's shoulder stayed put while the wrist followed, so the pad pressed harder: at u=0.38 v=0.8 on
    12 Dec it went from 0.33 N to 0.69 N when told 4 mm up, and was still on the pad 8 mm up.
    """
    arm.goto(q, seconds=0.5, fix=3)


def cmd_press(a):
    arm, dev, c = Arm(a.arm, skip=a.dev), Readout(a.dev), cfg_load()
    need(c, "hx_per_n", "run 'python collect.py scale' first")
    need(c, "touch", "run 'python collect.py teach' first")
    clear, up = press_heights(a, c, arm)
    gain = press_gain(a, c)
    watch = min(WATCH_MM, clear - up)
    print(f"waiting {clear:g} mm above the probe between presses, each press starts {up:g} mm above the taught touch "
          f"and steps down {a.step:g} mm at a time" + (f", servo gain {gain}" if gain > 16 else "")
          + f"; the last {watch:g} mm of each drop step down in moves nudged until the encoders agree, reading the load "
          f"cell after each, and the start reads it again once the arm stands still there")
    log = Log(a.out or f"presses_{a.finger}.csv")
    rng = np.random.default_rng()
    stopped, jolts, early, late, shakes, done = None, [], [], [], [], 0
    try:
        jolts += approach(arm, c, touch_pose(c, 0, 0) + mm(c, clear), dev)  # up and over the rig, then down, watching
        raise_gain(arm, gain)
        press0 = int(time.time())                              # unique press ids across runs
        for n in range(a.n):
            if a.grid:                                         # the same 12 points as the hand template
                u, v = grid_uv(*GRID[n % len(GRID)])
            else:
                u, v = rng.random(2)
            t = touch_pose(c, u, v)
            wait, start = t + mm(c, clear), t + mm(c, up)
            jolts += guarded(arm, dev, c, wait, 0.8, 8, f"on the way across to u={u:.2f} v={v:.2f}")  # every joint together
            time.sleep(0.3)
            zero = np.median([dev.load_raw() for _ in range(5)])               # re-zero every press, past any jolt
            temp, rh = env(dev)
            meta = dict(finger=a.finger, stage=a.stage, press=press0 + n, u=u, v=v,
                        x_mm=u * WIN_L, y_mm=v * WIN_W, temp_c=temp, rh=rh)
            for _ in range(2):                                 # two unloaded frames per press
                _, raw = dev.frame()
                log.row(raw, t=time.time(), step=0, force_n=0.0, **meta)
            if clear - up - watch > 1e-9:                      # down to the start, together, DROP_MM at a time ...
                glide(arm, start + mm(c, watch), seconds=0.3 + 0.03 * (clear - up - watch),
                      steps=max(8, int(np.ceil((clear - up - watch) / DROP_MM - 1e-9))), settle=False)
            felt, more = watch_down(arm, dev, c, t, up + watch, up, zero)   # ... the last mm reading the load cell
            jolts += more
            h = up
            if felt is not None:                               # the pad sits higher than the corners say: press from
                early.append(felt)                             # --up above the last step that did not touch it
                h = min(felt + DROP_MM + up, clear)
                rise_to(arm, t + mm(c, h))
            touched = []                                       # (height, newtons) at starts where the pad pressed
            while True:                                        # every press steps down from standing still
                f0, shook = start_touch(dev, c, a, zero)
                if shook is not None:
                    shakes.append(shook)
                if f0 is None:
                    break
                touched.append((h, f0))                        # the drop's last reading did not feel it: --up above
                if h >= clear:                                 # it, as for a touch on the way down
                    break
                h = min(h + DROP_MM + up, clear)
                rise_to(arm, t + mm(c, h))
            if touched:
                late.append(touched[-1][0])
            start = t + mm(c, h)
            kept = []

            def keep(step, f, raw, meta=meta):
                if f > F_TOUCH:                                # only log frames with real contact
                    kept.append(step)
                    log.row(raw, t=time.time(), step=step, force_n=f, **meta)

            extra = int((h - up) / a.step + 1e-9)              # a press that starts higher gets the steps to come down
            forces, why = step_down(arm, dev, c, a, start, zero, keep, a.max_steps + extra)   # as deep as one from --up
                                                               # and no deeper: in dryrun13 two started 4 and 9 mm up
                                                               # and ran out of steps at 0.54 N and 0.14 N
            glide(arm, wait, seconds=0.6, steps=8, settle=False)               # straight back up along the lift
            done += 1
            print(f"press {n + 1}/{a.n}  u={u:.2f} v={v:.2f}  peak {max(forces, default=0.0):.2f} N  "
                  f"{len(forces)} steps  {len(kept)} frames kept"
                  + (f"  (felt the pad on the way down, {felt:g} to {felt + DROP_MM:g} mm up)" if felt is not None else "")
                  + ("  (felt the pad at its start, " + " and ".join(f"{x:g} mm up at {f:.2f} N" for x, f in touched)
                     + f", once the arm stood still there, and pressed from {h:g} mm up)" if touched else ""))
    except Blocked as e:
        stopped = str(e)
    finally:
        park(arm, c, clear, clear if stopped else 0.0)         # up first, then across to wait over E0
        if gain > 16:
            arm.gain_reset()
        arm.close()
        file_summary(log.f.name, a.finger)
    if early:
        print(f"{len(early)} of {done} presses felt the pad on the way down, up to {max(early) + DROP_MM:g} mm above the "
              f"taught touch, and pressed from just above it instead.")
    if late:
        print(f"{len(late)} of {done} presses felt the pad only once the arm stood still at their start, as high as "
              f"{max(late):g} mm above the taught touch, and pressed from higher up instead.")
    if early or late:
        print("The surface sits higher than the corners say. Run check and save before the next run.")
    if shakes:
        print(f"At {len(shakes)} press start{'s' if len(shakes) > 1 else ''} the load cell read up to "
              f"{max(shakes):.2f} N with the arm standing still, and normally again {CONFIRM_S:g} s later: a jolt or "
              f"noise, not the pad, so those presses went ahead and nothing of it was logged.")
    if jolts:
        print(jolt_words(jolts))
    if stopped:
        raise SystemExit(f"Stopped: {stopped}. The pad should move through air there, so something is in its way or the "
                         f"corners sit below the surface. Run check before pressing again.")


def jolt_words(jolts):
    """What the load cell jumps that did not last mean, in words."""
    return (f"The load cell jumped {len(jolts)} time{'s' if len(jolts) > 1 else ''} while the arm moved, up to "
            f"{max(jolts):.2f} N, and read normally again each time once the arm stood still, so nothing stayed pressed "
            f"and the arm carried on. If I saw nothing touch, these were jolts or electrical noise from the motors.")


POINTS = [("E0", 0.0, 0.0), ("E2", 1.0, 0.0), ("E6", 0.0, 1.0), ("E4", 1.0, 1.0), ("centre", 0.5, 0.5)]


def ask(question, default="y"):
    """A yes or no question where Enter picks the default. Returns True for yes."""
    r = input(f"{question} [{'Y/n' if default == 'y' else 'y/N'}] ").strip().lower()
    return (r or default).startswith("y")


def ask_mm(question):
    """A length in mm, or None when I press Enter to skip."""
    while True:
        r = input(question + " (Enter to skip): ").strip()
        if not r:
            return None
        try:
            return float(r)
        except ValueError:
            print("a number please, like 11 or 11.5")


WHEN = {"a": "across", "d": "down", "p": "press"}


def ask_when(question):
    """Did it touch, and when: Enter or n for no, a on the way across, d on the way down, p while pressing."""
    while True:
        r = input(question + " [N/a/d/p: no, across, down, pressing] ").strip().lower()
        if not r or r.startswith("n"):
            return None
        if r[0] in WHEN:
            return WHEN[r[0]]
        print("Enter for no, or a, d or p for when it touched")


SPOTS = {"e0": "E0", "e2": "E2", "e6": "E6", "e4": "E4", "centre": "centre", "center": "centre",
         "out": "outside the window", "outside": "outside the window", "missed": "outside the window"}


def ask_where(name):
    """Where the probe met the pad: None when at name or within a few mm of it, else another spot, or outside the window."""
    while True:
        r = input(f"{name}: where did the probe meet the pad? Enter if at {name} or within a few mm of it; if it was "
                  f"clearly somewhere else, the nearest of E0, E2, E6, E4, centre, or out if it missed the window: "
                  ).strip().lower()
        if not r or r == name.lower():
            return None
        if r in SPOTS:
            return None if SPOTS[r] == name else SPOTS[r]
        print(f"Enter if it met the pad at {name} or a few mm off it; E0, E2, E6, E4 or centre if it was clearly at "
              f"another spot; out if it missed the window")


def geometry(c, arm, step_mm, clear):
    """What the taught poses imply for the press motion: resolution, room before the joint limits, how the lift is made up."""
    lift = np.array(c["lift"])
    L = lift_mm(c)
    counts = np.abs(lift[:5]) / arm.COUNT                      # encoder counts per lift on each joint
    j = int(np.argmax(counts))
    per_count = L / counts[j] if counts[j] > 0 else np.inf      # mm along the lift per count of the busiest joint
    corners = np.array(c["touch"])
    wait0 = touch_pose(c, 0, 0) + mm(c, clear)
    tilt, joint = lift_tilt(lift)
    span, wide = base_turn(corners, c.get("touch_xyz"))
    m = lift_motion(corners.mean(axis=0), lift)                # in the middle of the window
    slide = float(np.hypot(m["out"], m["side"]))
    slant = float(np.degrees(np.arctan2(slide, m["up"])))
    geometric = "lift_mm" in c and tilt < 0.5 and slant < 1.0 and abs(m["up"] - L) < 0.05 * L   # teach's, or adjust's
    return dict(lift_mm=L, measured="lift_mm" in c, busiest=arm.KEYS[j], per_count=per_count, step_mm=step_mm,
                tol_mm=2.5 * per_count, tilt_deg=tilt, tilt_joint=joint, base_span=span, base_need=wide,
                rise=m["up"], slide=slide, slant_deg=slant, geometric=geometric,
                max_clear=min(room_mm(arm, t, c) for t in corners), hover=min(HOVER_MM, room_mm(arm, wait0, c)))


def height_of(c, t, q):
    """How far pose q is above touch pose t along the lift, in mm, from the first five joints."""
    lift = np.array(c["lift"])[:5]
    d = np.asarray(q, dtype=float)[:5] - np.asarray(t, dtype=float)[:5]
    return float(np.dot(d, lift) / np.dot(lift, lift)) * lift_mm(c)


def find_surface(arm, dev, c, a, t, clear, zero):
    """
    Comes down from the waiting pose over touch pose t in one slow, smooth move, a.step mm at a time without
    stopping, reading the load cell after every step, and stops at the first touch. Moving like that my servos fall
    behind: at gain 48 on 11 Dec the encoders put the pad up to 2.9 mm above where it was told to be when the probe
    first touched, so that height was below where a press meets the pad, and every press after that check began
    touching. So from the first touch it goes back up REFINE_MM above it, and above where the encoders put the pad,
    and comes down again in press steps, each a goto that lets the arm settle as a press step does. The first of
    those that feels the probe gives the surface, and from there it presses on to the force limit, as a press would.
    If the very first press step feels it, the surface may sit higher still, so it goes up further and comes down
    again. If the smooth move feels nothing, the pad may never have got down there: it is a string of plain sends,
    and with those my shoulder and elbow stop short at gain 48, up to 11 mm on 12 Dec. On 17 and 18 Dec three checks
    felt nothing at one point each (E0, (0,2), and E0 again after adjust --turn), while every press of the dry runs
    around them, which nudge, found the pad. So it comes down once more from RETRY_MM in DROP_MM steps, each nudged until the encoders
    agree, reading the load cell after each, as a press's drop does, and only then reports nothing felt. Going back up is in whole steps, so an arm that keeps up gets the surface the smooth move found.
    A reading above F_TOUCH counts as a touch only when the next one, taken without moving further, is above it
    too: a jolt or a burst of noise has passed by then, a touch presses as hard or harder.
    Returns surface (mm above the taught touch, half a step above the press step that first felt the probe; None if
    nothing was felt down to SEARCH_MM below the taught touch), sag (how much lower than where it was told to be the
    encoders put the pad at the first touch on the way down, negative when the arm was behind and above it), forces
    (one per press step), why it stopped, stiff (newtons per mm while pressing, None with fewer than two readings),
    and jolts (readings above F_TOUCH that did not last).
    """
    def touched():
        """The second of two readings above F_TOUCH taken without moving in between, or None."""
        f = (float(dev.load_raw()) - zero) / c["hx_per_n"]
        if f <= F_TOUCH:
            return None
        again = (float(dev.load_raw()) - zero) / c["hx_per_n"]
        if again > F_TOUCH:
            return again
        r["jolts"].append(f)
        return None

    r = dict(surface=None, sag=None, forces=[], why="nothing felt", stiff=None, jolts=[], nudged=False)
    dt = DESCENT_DT
    spd = int(np.clip(np.abs(mm(c, a.step)).max() / arm.COUNT / dt * 1.3, 40, 1500))
    hit = None
    for i in range(1, int(np.ceil((clear + SEARCH_MM) / a.step)) + 1):
        h = clear - i * a.step
        arm.send(t + mm(c, h), spd=spd, acc=30)
        time.sleep(dt)
        if touched() is not None:
            hit = h
            break
    if hit is None:                                    # the smooth way down may have stopped short of the pad:
        hit, more = watch_down(arm, dev, c, t, min(clear, RETRY_MM), -SEARCH_MM, zero)   # again, nudged
        r["jolts"] += more
        r["nudged"] = hit is not None
    if hit is None:
        return r
    r["sag"] = hit - height_of(c, t, arm.read())
    rise = np.ceil((max(0.0, -r["sag"]) + REFINE_MM) / a.step - 1e-9) * a.step
    top, first = hit, None
    for _ in range(3):
        top = min(top + rise, clear)
        arm.goto(t + mm(c, top), seconds=0.5, fix=3)           # back up, off the probe
        for h in top - a.step * np.arange(1, int(np.ceil((top + SEARCH_MM) / a.step - 1e-9)) + 1):
            arm.goto(t + mm(c, h), seconds=0.15, fix=1)        # and down again as a press steps down
            time.sleep(a.hold)
            first = touched()
            if first is not None:
                break
        if first is None or h < top - 1.5 * a.step or top >= clear:
            break                                              # felt below the first press step, or not at all
    if first is None:
        r["why"] = "felt on the way down, not in press steps"
        return r
    r["surface"] = float(h) + 0.5 * a.step
    r["forces"], r["why"] = step_down(arm, dev, c, a, t + mm(c, h), zero)
    f = np.array([first] + r["forces"])
    r["stiff"] = float(np.polyfit(np.arange(len(f)) * a.step, f, 1)[0]) if len(f) >= 2 else None
    return r


def fit_surface(pts):
    """
    Fits a height over the window through the points where check found the surface: bilinear in u and v with four
    or more points, a plane with three. Returns the fitted height at E0, E2, E6 and E4, and each point's distance
    from the fit; (None, {}) with fewer than three points.
    """
    pts = [p for p in pts if p["surface"] is not None]
    if len(pts) < 3:
        return None, {}

    def basis(u, v):
        return [1.0, u, v, u * v] if len(pts) >= 4 else [1.0, u, v]

    coef = np.linalg.lstsq(np.array([basis(p["u"], p["v"]) for p in pts]), np.array([p["surface"] for p in pts]),
                           rcond=None)[0]
    corners = [float(np.dot(basis(u, v), coef)) for u, v in ((0, 0), (1, 0), (0, 1), (1, 1))]
    return corners, {p["name"]: float(p["surface"] - np.dot(basis(p["u"], p["v"]), coef)) for p in pts}


def raw_scale(gap, clear, surface0):
    """
    How many real mm one planned mm turned out to be, from the gap I measured at the first waiting pose: it sat clear
    planned mm above the taught touch, and the surface was surface0 planned mm above that. None without a usable gap.
    """
    above = clear - (surface0 if surface0 is not None else 0.0)
    return gap / above if gap and gap > 0 and above >= 2.0 else None


def scale_from_gap(gap, clear, surface0, lift):
    """
    raw_scale, or 1.0 when it is within 15% of the plan, or when it would make one lift (planned lift mm) a height
    no arm lifts, which means the gap was mistyped or measured to the wrong thing.
    """
    k = raw_scale(gap, clear, surface0)
    return k if k is not None and abs(k - 1.0) > 0.15 and 2.0 <= lift * k <= LIFT_MAX_MM else 1.0


def gap_scale(g, gap, clear, surface0):
    """scale_from_gap, except for a lift worked out from the arm's geometry, which the gap does not overrule."""
    return 1.0 if g.get("geometric") else scale_from_gap(gap, clear, surface0, g["lift_mm"])


def words(x):
    """A height against the taught touch, in words."""
    return f"{abs(x):.1f} mm {'above' if x >= 0 else 'below'} the taught touch"


def advise(g, clear, up, a, pts, answers):
    """
    Turns what check measured and what I answered into the changes to make.
    Each point in pts has: name, u, v, f_wait (newtons at the waiting pose, against the zero taken before the
    approach), surface (planned mm above the taught touch, None if never felt), stiff (newtons per planned mm),
    forces, why, clear_at_wait, landed (None, or where the probe met the pad instead), cradle (None, "across",
    "down" or "press"), dragged. answers may hold approach_ok, level, gap_mm.
    Returns (lines, new). new holds clear, up and max_steps for the next run; next, which is "check", or what to
    teach again ("corners"), or "straight" for adjust --straight; and lift_mm (real mm of one lift) and corners
    (planned mm to move each corner up along the lift) when saving should change them.
    """
    out, info = [], []
    new = dict(clear=clear, up=up, max_steps=a.max_steps, next="check")
    k = gap_scale(g, answers.get("gap_mm"), clear, pts[0]["surface"] if pts else None)
    raw = raw_scale(answers.get("gap_mm"), clear, pts[0]["surface"] if pts else None)

    def names(sel):
        return ", ".join(p["name"] for p in pts if sel(p))

    wrong = [p for p in pts if p.get("landed")]
    narrow = g["base_span"] < 0.5 * g["base_need"]
    if wrong or narrow:
        new["next"] = "corners"
        out.append(("The probe met the pad in the wrong place: " + ", ".join(f"{p['name']} at {p['landed']}" for p in wrong)
                    + ". " if wrong else "")
                   + (f"The four taught corners differ by only {g['base_span']:.1f} degrees at the base, but the window is "
                      f"{WIN_W:g} mm wide, about {g['base_need']:.0f} degrees at this reach: the corners across the window "
                      f"sit almost on top of the near ones. " if narrow else "")
                   + "Re-teach the corners with 'python collect.py teach', finding each one by the lead beside it; "
                     "teach shows each corner from above before it saves them.")
    if g["tilt_deg"] > TILT_DEG:
        new["next"] = "corners" if new["next"] == "corners" else "straight"
        out.append(f"The lift turns the {g['tilt_joint']} by {g['tilt_deg']:.0f} degrees as it rises, so the pad tilts and "
                   f"slides on the probe as it lifts off, and every move up or down swings it. Straighten it with "
                   f"'python collect.py adjust --straight': no re-teaching needed.")
    elif g["slant_deg"] > SLANT_DEG:
        new["next"] = "corners" if new["next"] == "corners" else "straight"
        out.append(f"The lift is {g['slant_deg']:.0f} degrees off vertical: by the arm's geometry it moves the pad "
                   f"{g['slide']:.1f} mm sideways or along the jaw for every {g['rise']:.1f} mm up, so the pad slides on the "
                   f"probe while it presses and as it lifts off. Straighten it with 'python collect.py adjust --straight': "
                   f"no re-teaching needed.")
    corners, resid = fit_surface(pts)
    if k != 1.0 and corners is None:
        out.append(f"The {answers['gap_mm']:g} mm gap at {pts[0]['name']} means one lift is about {g['lift_mm'] * k:.1f} mm, "
                   f"not {g['lift_mm']:g}, but with the surface found at fewer than three points I can't move the "
                   f"corners onto it, and I won't save the lift height on its own: the waiting height could then sit "
                   f"below the surface. Run check again.")
    elif k != 1.0:
        new["lift_mm"] = round(g["lift_mm"] * k, 1)
        out.append(f"The {answers['gap_mm']:g} mm gap at {pts[0]['name']} means one lift is about {new['lift_mm']:g} mm, "
                   f"not {g['lift_mm']:g}: every planned mm in this run was {k:.1f} real mm, so the pad waited "
                   f"{k * clear:.0f} mm up and stepped {k * a.step:.2f} mm at a time. The heights here are real mm. Saving "
                   f"stores {new['lift_mm']:g} mm together with the corner heights, and from then on --clear, --up and "
                   f"--step are real mm.")
    elif raw is not None and g.get("geometric") and abs(raw - 1.0) > 0.15:
        info.append(f"The {answers['gap_mm']:g} mm gap at {pts[0]['name']} would make one lift {g['lift_mm'] * raw:.1f} mm, "
                    f"but the arm's geometry makes it {g['lift_mm']:g} mm straight up, so I go by the geometry. The gap is "
                    f"from the pad to the probe tip; if that is what I measured, look for something loose.")
    elif raw is not None and not 2.0 <= g["lift_mm"] * raw <= LIFT_MAX_MM:
        out.append(f"The {answers['gap_mm']:g} mm gap at {pts[0]['name']} would make one lift {g['lift_mm'] * raw:.0f} mm, "
                   f"which can't be right, so I ignored it. Measure from the pad to the probe tip at the next check.")
    elif not g["measured"] and not answers.get("gap_mm"):
        info.append(f"This lift's height is not known, so these heights take it as {g['lift_mm']:g} mm. Give the gap at "
                    f"the first point next time and save, or run 'python collect.py adjust --straight' for a lift worked "
                    f"out from the arm's geometry.")

    def touching(p):                                           # the pad itself rests on something at the waiting pose
        return p["f_wait"] > F_TOUCH and p["surface"] is not None and p["surface"] > clear - 2 * COARSE_MM

    w = [p["f_wait"] for p in pts]
    if len(pts) > 1 and min(w) > F_TOUCH and max(w) - min(w) < 2 * F_TOUCH and not any(touching(p) for p in pts):
        out.append(f"The load cell reads {np.median(w):.2f} N at every waiting pose, the same everywhere, while the pad "
                   f"is still well above the surface. That is an offset, not the pad touching: the arm or a cable moved "
                   f"the cradle or its leads after the zero was taken. Keep the cables clear of the cradle and check again.")
    above = {p["name"]: k * (clear - (p["surface"] if p["surface"] is not None else 0.0)) for p in pts}
    low = [p for p in pts if touching(p) or not p["clear_at_wait"] or p["cradle"] == "across"]
    if low:
        where = ", ".join(p["name"] for p in low)
        worst = max(above[p["name"]] for p in low)
        if worst >= 15.0 and not any(touching(p) for p in low):
            out.append(f"Something touched at the waiting height or on the way across over {where}, although the pad was "
                       f"{min(above[p['name']] for p in low):.0f} mm or more above the surface there. That is not the pad's "
                       f"height: look at what touched, such as the open jaw, the carrier's edge or a cable.")
        elif worst < clear - 1.0:
            info.append(f"Something touched at the waiting height or on the way across over {where}, where the pad was only "
                        f"{worst:.0f} mm above the surface. Once the corners sit on the surface it waits {clear:g} mm above it.")
        else:
            new["clear"] = float(round(min(max(clear, worst) + 4.0, k * g["max_clear"])))
            out.append(f"Something touches at the waiting height or on the way across over {where}: raise --clear from "
                       f"{clear:g} to {new['clear']:g} mm. If the pad hangs at an angle there, straighten the lift "
                       f"with 'python collect.py adjust --straight'.")
    if corners is not None:
        real = [k * h for h in corners]
        if max(abs(x) for x in real) > FLAT_MM:
            new["corners"] = corners
            inside = [n for n, x in zip(CORNERS, real) if x > k * up]
            out.append("The surface is not where the corners were taught: it is "
                       + ", ".join(f"{words(x) if i == 0 else f'{abs(x):.1f} mm ' + ('above' if x >= 0 else 'below')} at {n}"
                                   for i, (n, x) in enumerate(zip(CORNERS, real))) + "."
                       + (f" A press starting {k * up:.1f} mm above the taught touch begins inside the surface at "
                          f"{', '.join(inside)}." if inside else "")
                       + " Saving moves the four corners onto the surface, so each press starts --up mm above it and "
                         "the pad waits --clear mm above it.")
        else:
            info.append(f"The taught corners are within {FLAT_MM:g} mm of the surface.")
        bumps = {n: k * x for n, x in resid.items() if abs(k * x) > BUMP_MM}
        if bumps:
            out.append("The surface is not flat: " + ", ".join(f"{n} is {x:+.1f} mm" for n, x in bumps.items())
                       + " off the best fit through the points. The probe may rock in the cradle, the pad may sit tilted on "
                         "the jaw, or the dummy is warped. Look, fix, and check again.")
    elif any(p["surface"] is not None for p in pts):
        out.append("Fewer than three points found the surface, too few to place the corners. See the point lines above.")
    sags = [k * p["sag"] for p in pts if p.get("sag") is not None]
    if sags and np.median(sags) > 2.0:
        info.append(f"When the probe first touched, the encoders put the pad about {np.median(sags):.0f} mm lower than the "
                    f"arm was told to go: with the motors on, the arm sags under its own weight at "
                    + (f"servo gain {g['gain']}" if g.get("gain", 0) > 16 else "the servos' own gain")
                    + ". That is why corners taught by hand, with the motors off, sit below where the arm meets the probe. "
                      "The corner heights saved here allow for that sag at this gain, so press with the same --pgain as "
                      "this check. A higher gain, for example --pgain 48 on both, sags less and presses stiffer.")
    if any(p["surface"] is None for p in pts):
        out.append(f"Nothing felt over {names(lambda p: p['surface'] is None)} down to {k * SEARCH_MM:.0f} mm below the "
                   f"taught touch: the probe may be missing or knocked over there, or that corner is taught far too "
                   f"high. Look, and re-teach the corners if the probe stands where it should.")
    if any(p["cradle"] == "down" for p in pts):
        out.append(f"The pad or carrier touched the cradle on the way down over {names(lambda p: p['cradle'] == 'down')}: "
                   f"the taught touch is not straight above the probe there, or the pad is tilted. Re-teach those "
                   f"corners with the probe tip under that corner of the pad, and check that the pad sits level.")
    if any(p["cradle"] == "press" for p in pts):
        deep = max(len(p["forces"]) for p in pts if p["cradle"] == "press") * k * a.step
        out.append(f"The carrier reached the cradle while pressing over {names(lambda p: p['cradle'] == 'press')}, after "
                   f"stepping {deep:.1f} mm. With the probe in the cradle that means the pad is pressed at an angle or "
                   f"well off the probe tip. Make the press stop sooner: lower --fmax from {a.fmax:g} N or --max-steps "
                   f"from {a.max_steps}, and check that the pad sits level over the probe.")
    if any(p["dragged"] for p in pts) or answers.get("level") is False:
        how = (f"dragged on the way up over {names(lambda p: p['dragged'])}" if any(p["dragged"] for p in pts)
               else "tilts as it rises")
        if g["tilt_deg"] > 0.5 or g["slant_deg"] > 2.0:
            out.append(f"The pad {how}: the lift is not straight up. Straighten it with 'python collect.py adjust --straight'.")
        else:
            out.append(f"The pad {how}, although the lift goes straight up by the arm's geometry. Watch what moves as it "
                       f"lifts off: the gel sticking to the probe tip and pulling it over, the probe rocking in the "
                       f"cradle, or the arm swaying as it starts to rise.")
    if answers.get("approach_ok") is False:
        out.append(f"The first move still came in low. It hovered {k * g['hover']:.0f} mm above the waiting pose"
                   + (", less than HOVER_MM because a joint is near its limit. Raise --clear instead."
                      if g["hover"] < HOVER_MM - 0.5
                      else ". Raise HOVER_MM in collect.py, or raise --clear."))
    st = [p["stiff"] / k for p in pts if p["stiff"]]
    if st and np.median(st) > 0.05:
        kn = float(np.median(st))
        info.append(f"After contact the force rises about {kn:.2f} N per mm; the arm gives way as much as the dummy does.")
        steps = (up + a.fmax / kn) / a.step
        if steps > a.max_steps:
            new["max_steps"] = int(np.ceil(steps * 1.25))
            out.append(f"A press starts {up:g} mm above the surface and needs about {a.fmax / kn:.1f} mm more to reach "
                       f"--fmax {a.fmax:g} N: {steps:.0f} steps of {a.step:g} mm, more than --max-steps {a.max_steps}. Use "
                       f"--max-steps {new['max_steps']}.")
    per = g["per_count"] * k
    if a.step < per:
        info.append(f"One encoder count of the {g['busiest']} joint moves the pad about {per:.2f} mm along this lift, more "
                    f"than a {a.step:g} mm step, so the arm moves one count every {per / a.step:.1f} steps and the force "
                    f"rises in small jumps. That is fine.")
    if not out:
        out.append(f"Nothing to change. Press with --clear {clear:g} --up {up:g}.")
    return out + info, new


def cmd_check(a):
    """
    Rehearses the press motion on the real arm, point by point, and tells me what to change.
    The rig is set up exactly as for a press run: cartridge or dummy on the jaw, probe standing in the cradle.
    At each point the pad waits, comes down until the load cell feels the probe, then comes down again from just
    above that in press steps, which gives the height of the surface there as a press meets it, and presses on to
    --fmax. I watch and answer a few questions. At the end it lists what to change, offers to save the corrected
    corner heights and the measured lift height, and writes a summary to notes.csv.
    """
    arm, dev, c = Arm(a.arm, skip=a.dev), Readout(a.dev), cfg_load()
    need(c, "hx_per_n", "run 'python collect.py scale' first")
    need(c, "touch", "run 'python collect.py teach' first")
    clear, up = press_heights(a, c, arm)
    gain = press_gain(a, c)
    g = geometry(c, arm, a.step, clear)
    g["gain"] = gain
    lift = np.array(c["lift"])
    print("lift per joint, degrees: " + "  ".join(f"{k} {np.degrees(x):+.1f}" for k, x in zip(arm.KEYS[:5], lift[:5])))
    print(f"I take that lift as {g['lift_mm']:g} mm" + ("" if g["measured"] else " (not measured: give the gap when asked)")
          + f". One encoder count of the {g['busiest']} joint is {g['per_count']:.2f} mm of it.")
    print(f"by the arm's geometry one lift moves the gripper {g['rise']:.1f} mm up and {g['slide']:.1f} mm sideways or "
          f"along the jaw: " + ("straight up" if g["slant_deg"] < 1.0 else f"{g['slant_deg']:.0f} degrees off vertical"))
    print(f"the corners turn the base by {g['base_span']:.1f} degrees; a {WIN_W:g} mm window needs about "
          f"{g['base_need']:.0f}")
    print(f"waiting {clear:g} mm up, coming down slowly to the first touch, then again from just above it in press "
          f"steps of {a.step:g} mm to find the surface and press on; the first move hovers {g['hover']:.0f} mm above "
          f"the waiting pose"
          + (f"; servo gain {gain}" if gain > 16 else ""))
    rest = np.array([dev.load_raw() for _ in range(10)], dtype=float)
    zero = float(np.median(rest))
    off = np.abs(rest - zero) / c["hx_per_n"]
    noise = 1.4826 * float(np.median(off))                     # the spread of the readings, past any jump
    jumps = off[off > F_TOUCH]
    print(f"load cell noise {1000 * noise:.1f} mN, contact threshold {1000 * F_TOUCH:.0f} mN"
          + (" (noisy: contact readings near the threshold may be wrong)" if 3 * noise > F_TOUCH else "")
          + (f"; {len(jumps)} of 10 readings with the arm standing still jumped, by up to {jumps.max():.2f} N"
             if len(jumps) else ""))

    def force(zero_at, n=3):
        return float(np.median([dev.load_raw() for _ in range(n)]) - zero_at) / c["hx_per_n"]

    points = [(f"({i},{j})", *grid_uv(i, j)) for i, j in GRID] if a.grid else POINTS
    answers, pts, k, stopped, jolts = {}, [], 1.0, None, []
    print("Hands clear: the arm goes up and over to the waiting pose over E0.")
    try:
        jolts += approach(arm, c, touch_pose(c, 0, 0) + mm(c, clear), dev)
        raise_gain(arm, gain)
        if not a.auto:
            answers["approach_ok"] = ask("Did the arm come in from above, without touching the rig?")
        for n, (name, u, v) in enumerate(points):
            t = touch_pose(c, u, v)
            wait = t + mm(c, clear)
            jolts += guarded(arm, dev, c, wait, 0.8, 8, f"on the way across to the waiting pose over {name}")
            time.sleep(0.3)
            p = dict(name=name, u=u, v=v, f_wait=force(zero), clear_at_wait=True, landed=None, cradle=None, dragged=False)
            zero_here = zero + p["f_wait"] * c["hx_per_n"]      # like press, which zeros again at every waiting pose
            if not a.auto:
                p["clear_at_wait"] = ask(f"{name}: is the pad clear of the cradle and the probe here?")
                if n == 0:
                    answers["gap_mm"] = ask_mm(f"{name}: gap between the pad and the probe tip, in mm")
            p.update(find_surface(arm, dev, c, a, t, clear, zero_here))
            jolts += p["jolts"]
            if not a.auto:
                p["landed"] = ask_where(name)
                p["cradle"] = ask_when(f"{name}: did the pad or carrier touch the cradle, or the side of the probe, "
                                       f"at any point from the waiting pose to here?")
            glide(arm, wait, seconds=1.0, steps=10, settle=False)
            if not a.auto:
                p["dragged"] = ask(f"{name}: did the pad drag or slip sideways on the way up?", "n")
                if n == 0:
                    answers["level"] = ask(f"{name}: did the pad stay level on the way up?")
            if n == 0:
                k = gap_scale(g, answers.get("gap_mm"), clear, p["surface"])
            print(f"{name}: {p['f_wait']:.2f} N at the waiting pose, surface "
                  + ("not found" if p["surface"] is None else words(k * p["surface"]))
                  + (" (found on a second, nudged way down: the smooth one felt nothing)" if p["nudged"] else "")
                  + (f" (on the way down the arm was {abs(k * p['sag']):.1f} mm {'above' if p['sag'] < 0 else 'below'} "
                     f"where it was told at the first touch)" if p["sag"] and abs(k * p["sag"]) > 1 else "")
                  + (f", {p['stiff'] / k:.2f} N/mm after contact" if p["stiff"] else "")
                  + f", stopped at {max(p['forces'], default=0.0):.2f} N after {len(p['forces'])} steps ({p['why']})")
            pts.append(p)
    except Blocked as e:
        stopped = str(e)
    finally:
        park(arm, c, clear, clear if stopped else 0.0)
        if gain > 16:
            arm.gain_reset()
    drift = force(zero, 5)
    arm.close()
    if jolts:
        print(jolt_words(jolts))
    if stopped:
        if drift > F_GUARD:
            after = (f"With the arm lifted well clear the load cell still reads {drift:.2f} N above its zero, so the pad "
                     f"may not have touched anything: something else presses on the cradle or pulls on it, such as a "
                     f"cable, or the cradle moved. Look at the cradle and its cables before anything else.")
        else:
            after = (f"With the arm lifted clear the load cell is back to {drift:.2f} N, so something the arm carries, the "
                     f"pad, the carrier or the open jaw, pressed on the probe or the cradle there. Look at what touched: if "
                     f"it was the pad on the probe, the corners sit below the surface; run check again with a higher "
                     f"--clear, for example --clear {clear + 20:g}, so it can find the surface from above.")
        print(f"\nStopped: {stopped}. The pad should move through air there. {after}")
        add_row("notes.csv", ["date", "finger", "text"],
                [now(), a.finger, f"check stopped: {stopped}; {drift:.2f} N once lifted clear (clear {clear:g} up {up:g}, "
                                  f"lift {g['lift_mm']:g} mm" + (f", {len(jolts)} jolts passed" if jolts else "") + ")"])
        return
    if abs(drift) > F_TOUCH:
        print(f"the load cell zero moved by {1000 * drift:.0f} mN during the check, so readings near the threshold are uncertain")
    lines, new = advise(g, clear, up, a, pts, answers)
    print("\nWhat to change:")
    for i, line in enumerate(lines, 1):
        print(f" {i}. {line}")
    pending = "corners" in new or "lift_mm" in new
    save = a.save or (pending and not a.auto and ask("\nSave the corrected corners and lift height to jelly_config.json?"))
    if save:
        saved = [f"clear {clear:g}", f"up {up:g}"] + ([f"pgain {gain}"] if gain > 16 else [])
        c["clear"], c["up"] = clear, up
        if gain > 16:
            c["pgain"] = gain
        else:
            c.pop("pgain", None)
        if "corners" in new:                                   # planned mm, so move them before lift_mm changes
            c.setdefault("touch_taught", c["touch"])
            c["touch"] = [(np.array(t) + mm(c, h)).tolist() for t, h in zip(c["touch"], new["corners"])]
            c.pop("touch_xyz", None)
            saved.append("corners moved onto the surface (the taught ones are kept as touch_taught)")
            if g["geometric"]:                                 # straight up where the corners are now: the old lift was
                c["lift"], c["lift_mm"] = vertical_lift(c["touch"]).tolist(), LIFT_MM   # worked out where they were
                saved.append(f"lift worked out again, {LIFT_MM:g} mm straight up over the moved corners")
        if "lift_mm" in new:
            c["lift_mm"] = new["lift_mm"]
            saved.append(f"lift_mm {new['lift_mm']:g}")
        heights = fit_surface(pts)[0]
        if heights is not None:                                # where the probe meets the pad, for adjust --straight
            c["contact"] = dict(lift=c["lift"], lift_mm=g["lift_mm"],
                                heights=[0.0] * 4 if "corners" in new else heights)
        cfg_save(c)
        print(f"saved to {CFG}: " + ", ".join(saved))
    elif fit_surface(pts)[0] is not None and not g["geometric"]:
        print("where the probe met the pad, should I straighten the lift: python collect.py adjust --straight --contact "
              + ",".join(f"{h:.2f}" for h in fit_surface(pts)[0]))
    surf = " ".join(f"{p['name']} " + (f"{k * p['surface']:+.1f}" if p["surface"] is not None else "none") for p in pts)
    st = [p["stiff"] / k for p in pts if p["stiff"]]
    flags = [f"{p['name']} landed at {p['landed']}" for p in pts if p["landed"]]
    flags += [f"cradle touched {p['name']} {p['cradle']}" for p in pts if p["cradle"]]
    flags += [f"drag {nm}" for nm in [", ".join(p["name"] for p in pts if p["dragged"])] if nm]
    add_row("notes.csv", ["date", "finger", "text"],
            [now(), a.finger, f"check: clear {clear:g} up {up:g} step {a.step:g}, lift {g['lift_mm']:g} mm"
             + (f" (gap says {new['lift_mm']:g})" if "lift_mm" in new else "")
             + f", base span {g['base_span']:.1f} deg, surface vs taught touch {surf} mm"
             + (f", {np.median(st):.2f} N/mm" if st else "")
             + (f", {len(jolts)} load cell jolts passed (up to {max(jolts):.2f} N)" if jolts else "")
             + ("; " + "; ".join(flags) if flags else "") + ("; saved" if save else "") + f". {lines[0]}"])
    teach = f"python collect.py teach --arm {a.arm}"
    opts = (f"--clear {new['clear']:g} --up {new['up']:g}" + (f" --max-steps {new['max_steps']}"
                                                             if new["max_steps"] != a.max_steps else "")
            + (f" --pgain {gain}" if gain > 16 else ""))
    run = f"python collect.py {{}} --arm {a.arm} --dev {a.dev} --finger {a.finger}"
    if new["next"] == "straight":
        print("Next: python collect.py adjust --straight, then " + run.format("check") + " " + opts)
    elif new["next"] != "check":
        print("Next: " + teach + ", then " + run.format("check") + " " + opts)
    elif not lines[0].startswith("Nothing"):
        print("Next: " + run.format("check") + " " + opts)
    else:
        print("Ready: " + run.format("press") + f" --stage {a.stage} --n 600 " + opts)


KEPT = ("touch", "lift", "lift_mm", "touch_xyz", "touch_taught", "contact")


def contact_heights(a, c):
    """
    How far above each corner (E0, E2, E6, E4) the probe meets the pad, in mm along the current lift: --contact, or
    what check --save recorded for this lift. Straightening the lift has to pivot there, or presses land elsewhere.
    """
    if a.contact is not None:
        h = [float(x) for x in a.contact.split(",")]
        if len(h) != 4:
            raise SystemExit("--contact takes four numbers, for E0,E2,E6,E4, for example --contact 5.9,4.9,5.9,6.9")
        return h
    rec = c.get("contact")
    if rec and np.allclose(rec["lift"], c["lift"]):
        return [h * lift_mm(c) / rec["lift_mm"] for h in rec["heights"]]
    raise SystemExit("I don't know where the probe meets the pad along this lift. Straightening the lift turns about "
                     "that point, so a wrong guess moves where every press lands. Run check first and save at the end, "
                     "or give --contact with the four numbers check printed.")


def cmd_adjust(a):
    """
    Changes the taught poses without the arm, and keeps the previous ones so --undo puts them back.
    --across MM moves E6 and E4 that much further from E0 and E2, and --along MM moves E2 and E4 that much further
    from E0 and E6, each along the direction it was taught in. --straight moves the corners up to where the probe
    meets the pad and replaces the lift with one that goes straight up, from the arm's geometry. --turn is for a
    carrier on the jaw turned round from the teach: it renames the corners, E0 with E4 and E2 with E6, so each
    point u, v becomes 1 - u, 1 - v and the arm presses the same 12 grid spots under their right names. On 18 Dec
    the first press of a check landed by the E4 lead, with the carrier's E0 towards the wrist, and I did not want to
    re-teach.
    """
    c = cfg_load()
    need(c, "touch", "run 'python collect.py teach' first")
    if a.undo:
        if "before_adjust" not in c:
            raise SystemExit("Nothing to undo: adjust has not changed these poses.")
        for k in KEPT:
            c.pop(k, None)
        c.update(c.pop("before_adjust"))
        cfg_save(c)
        print(f"put back the poses from before the last adjust in {CFG}")
        return
    if not (a.across or a.along or a.straight or a.turn):
        raise SystemExit("Say what to change: --across MM, --along MM, --straight and/or --turn. --undo puts the last "
                         "change back.")
    before = {k: copy.deepcopy(c[k]) for k in KEPT if k in c}
    done = []
    if a.turn:                                         # E0, E2, E6, E4 take the poses of E4, E6, E2, E0
        for k in ("touch", "touch_taught", "touch_xyz"):
            if k in c:
                c[k] = c[k][::-1]
        if "contact" in c:
            c["contact"]["heights"] = c["contact"]["heights"][::-1]
        done.append("corners renamed for a carrier turned round on the jaw: E0 with E4, E2 with E6 (the lift is unchanged)")
    t = np.array(c["touch"])
    if a.across:
        f = a.across / WIN_W
        t[2], t[3] = t[2] + f * (t[2] - t[0]), t[3] + f * (t[3] - t[1])
        done.append(f"E6 and E4 moved {a.across:g} mm {'further from' if a.across > 0 else 'nearer to'} E0 and E2")
    if a.along:
        f = a.along / WIN_L
        t[1], t[3] = t[1] + f * (t[1] - t[0]), t[3] + f * (t[3] - t[2])
        done.append(f"E2 and E4 moved {a.along:g} mm {'further from' if a.along > 0 else 'nearer to'} E0 and E6")
    if a.across or a.along:
        c["touch"] = t.tolist()
        c.pop("touch_xyz", None)                           # the arm's positions were for the old corners
    if a.straight:
        heights = contact_heights(a, c)
        t = np.array(c["touch"]) + np.array([mm(c, h) for h in heights])   # onto where the probe meets the pad
        was = lift_words(t.mean(axis=0), c["lift"])
        c["touch"] = t.tolist()
        c["lift"], c["lift_mm"] = vertical_lift(t).tolist(), LIFT_MM
        c.pop("contact", None)                             # measured along the old lift
        if any(abs(h) > 1e-9 for h in heights):
            c.pop("touch_xyz", None)
        done.append("the corners moved up to where the probe meets the pad ("
                    + ", ".join(f"{n} {h:+.1f}" for n, h in zip(CORNERS, heights)) + f" mm along the old lift); the "
                    f"lift went {was}, and now goes {LIFT_MM:g} mm straight up, from the arm's geometry")
    c["before_adjust"] = before
    cfg_save(c)
    print(f"saved to {CFG}: " + "; ".join(done) + ". 'python collect.py adjust --undo' puts the previous poses back.")
    span, wide = base_turn(c["touch"], None)
    print(f"the corners turn the base by {span:.1f} degrees; the gripper's angle against E0: "
          + ", ".join(f"{n} {x:+.1f}" for n, x in zip(CORNERS[1:], gripper_angles(c["touch"])[1:])) + " degrees")
    problem = corner_problem(c["touch"], c.get("touch_xyz"))
    if problem:
        print(problem)
    print("Next: run check" + ("" if "lift_mm" in c else ", give the gap between the pad and the probe tip at E0,")
          + " and save at the end.")


def cmd_drift(a):
    dev = Readout(a.dev)
    log = Log(a.out or f"drift_{a.finger}.csv")
    end = time.time() + a.hours * 3600
    n = 0
    print(f"logging one unloaded frame every {a.every:.0f} s for {a.hours} h into {log.f.name}. Ctrl+C stops it early, the rows stay.")
    while time.time() < end:
        _, raw = dev.frame()
        temp, rh = env(dev)
        log.row(raw, t=time.time(), finger=a.finger, stage="drift", press=0, step=0,
                force_n=0.0, temp_c=temp, rh=rh)
        n += 1
        print(f"{now()}  frame {n}  temp {temp:.1f} C  humidity {rh:.0f}%")
        time.sleep(a.every)


def cmd_grasp(a):
    """
    One trial: close the gripper in small steps and stop on the chosen signal.
      touch: stop when the fingertip signal leaves its resting noise band
      load:  stop when the gripper servo reports a load change
      blind: close by --close radians and stop
    I run it once with --empty and nothing between the jaws. That stores the angle at which the
    anvil first touches the bare pad, and later trials never close further than just past it.
    """
    mode = "touch" if a.empty else a.mode
    c = cfg_load()
    arm = Arm(a.arm, skip=a.dev)
    dev = Readout(a.dev) if mode == "touch" else None          # the other modes run with no fingertip wired
    if not a.empty and "g_touch" not in c:
        print("no pad limit stored yet: run once with --empty. Using a cautious limit for now.")
    limit = 2.85 if a.empty else c.get("g_touch", 2.50) + 0.03
    g_start = max(Arm.LO[5], c.get("g_touch", 2.60) - a.open)
    arm.grip(g_start, spd=600, acc=20)
    time.sleep(1.5)
    if not a.empty:
        input("Place the object between the pad and the anvil. Press Enter.")
    thr = f0 = None
    if dev is not None:
        _, raw0 = dev.frame(quick=True)
        f0 = feature_vector(raw0, QUICK_PAIRS)
        noise = [np.linalg.norm(feature_vector(dev.frame(quick=True)[1], QUICK_PAIRS) - f0) for _ in range(30)]
        thr = np.mean(noise) + a.k * np.std(noise)
        print(f"touch threshold {thr:.5f}")
    watch_load = mode == "load" or a.empty                     # --empty also stops on motor load, as a backstop
    load0 = arm.gripper_load() if watch_load else 0.0
    steps = int(round(a.close / a.grip_step)) if mode == "blind" else 100000
    g, n, why = g_start, 0, f"closed by {a.close} rad"
    while n < steps:
        if g + a.grip_step > limit:
            why = "reached the pad limit"
            break
        g += a.grip_step                                       # a larger angle closes this gripper
        n += 1
        arm.grip(g)
        time.sleep(a.dt)
        if mode == "touch":
            score = np.linalg.norm(feature_vector(dev.frame(quick=True)[1], QUICK_PAIRS) - f0)
            if score > thr:
                why = f"touch, score {score:.5f}"
                break
        if watch_load and abs(arm.gripper_load() - load0) > a.load_thr:
            why = "motor load threshold"
            break
    print(f"stopped at gripper angle {g:.3f} rad after {n} steps: {why}")
    if a.empty:
        if why.startswith("touch"):
            c["g_touch"] = g
            cfg_save(c)
            print(f"stored as the pad limit: {g:.3f} rad")
        else:
            print("no touch seen, nothing stored. Check that the fingertip is wired and the anvil is fitted.")
    else:
        if a.tilt:                                             # hold test: roll the wrist a quarter turn and back
            q = arm.read()
            q[5] = g                                           # keep the grip exactly where it stopped
            t = q.copy()
            t[4] += 1.57 if q[4] < 0 else -1.57
            arm.send(t, spd=500, acc=20)
            time.sleep(5.0)
            arm.send(q, spd=500, acc=20)
            time.sleep(2.0)
        if a.object:
            trials = [r for r in read_rows("grasp_trials.csv") if r["object"] == a.object and r["condition"] == str(a.condition)]
            print(f"Holding. This is trial {len(trials) + 1} for object '{a.object}', condition {a.condition}.")
            broken = ask_yn("Broken? Any visible crack, crumb or juice.")
            held = ask_yn("Held? The object stayed in the gripper through the tilt.")
            add_row("grasp_trials.csv",
                    ["date", "finger", "object", "condition", "mode", "anvil_mm", "trial", "steps", "g_stop_rad", "stop_reason", "broken", "held"],
                    [now(), a.finger, a.object, a.condition, mode, a.anvil, len(trials) + 1, n, f"{g:.3f}", why.split(",")[0], broken, held])
            print("added to grasp_trials.csv")
        else:
            input("Holding. No --object given, so this trial is not logged. Press Enter to release.")
    arm.grip(g_start, spd=600, acc=20)
    time.sleep(1.0)
    arm.close()


def parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["ports", "mass", "note", "scale", "hand", "drift", "arm", "teach", "check", "adjust", "press", "grasp"]:
        p = sub.add_parser(name)
        p.add_argument("--arm", default="auto"); p.add_argument("--dev"); p.add_argument("--out")
        p.add_argument("--finger", default="F01"); p.add_argument("--stage", default="fresh")
        p.add_argument("--grams", type=float, help="mass: the reading of the pocket scale")
        p.add_argument("--what", default="day", help="mass: tare (before casting), cast (after trimming) or day (every later weighing)")
        p.add_argument("--text", help="note: what to write down")
        p.add_argument("--object", help="grasp: name of the object, for example crisp. Trials are logged only when this is given")
        p.add_argument("--condition", type=int, default=0, help="grasp: condition number, 1 to 4")
        p.add_argument("--anvil", type=int, default=20, help="grasp: which anvil is fitted, 5 or 20")
        p.add_argument("--rounds", type=int, default=5, help="hand: one round is 12 presses, 6 in each template position")
        p.add_argument("--block", type=int, default=1, help="hand: rounds pressed in one template position before turning "
                       "it, for example 5. 1 turns it every round")
        p.add_argument("--timeout", type=float, default=20, help="hand: seconds to wait for one press")
        p.add_argument("--n", type=int, default=300); p.add_argument("--grid", action="store_true")
        p.add_argument("--step", type=float, default=STEP_MM, help=f"press, check: each press step, mm (default {STEP_MM:g})")
        p.add_argument("--max-steps", type=int, default=40); p.add_argument("--hold", type=float, default=0.25)
        p.add_argument("--fmax", type=float, default=1.0, help="stop pressing at this force, newtons")
        p.add_argument("--pgain", type=int, help="press, check: servo position gain, for example 48 (default: what check "
                                                   "--save stored, else the firmware's own). Use the same for check and press")
        p.add_argument("--hours", type=float, default=168); p.add_argument("--every", type=float, default=300)
        p.add_argument("--mode", default="touch", choices=["touch", "load", "blind"])
        p.add_argument("--empty", action="store_true", help="grasp: close on nothing and store the pad limit")
        p.add_argument("--open", type=float, default=0.5, help="grasp: start this many radians wider than the pad limit")
        p.add_argument("--close", type=float, default=0.3, help="grasp, blind mode: close by this many radians")
        p.add_argument("--tilt", action="store_true", help="grasp: after closing, roll the wrist a quarter turn for a few seconds")
        p.add_argument("--k", type=float, default=6.0); p.add_argument("--load-thr", type=float, default=60)
        p.add_argument("--grip-step", type=float, default=0.01, help="gripper move per step, radians")
        p.add_argument("--dt", type=float, default=0.05, help="grasp: pause after each gripper step, seconds")
        p.add_argument("--clear", type=float, help=f"press, check: how far above the probe the pad waits between presses, "
                                                   f"mm (default {CLEAR_MM:g}, or what check --save stored)")
        p.add_argument("--up", type=float, help=f"press, check: how far above the taught touch each press starts, mm "
                                                f"(default {UP_MM:g}, or what check --save stored)")
        p.add_argument("--auto", action="store_true", help="check: ask nothing, use the load cell only")
        p.add_argument("--across", type=float, default=0.0, help="adjust: move E6 and E4 this many mm further from E0 and E2")
        p.add_argument("--along", type=float, default=0.0, help="adjust: move E2 and E4 this many mm further from E0 and E6")
        p.add_argument("--straight", action="store_true", help="adjust: replace the lift with one straight up, from the "
                                                                "arm's geometry")
        p.add_argument("--turn", action="store_true", help="adjust: the carrier sits on the jaw turned round from the "
                                                            "teach, so rename the corners E0 with E4 and E2 with E6")
        p.add_argument("--undo", action="store_true", help="adjust: put back the poses from before the last adjust")
        p.add_argument("--show", type=float, default=SHOW_MM, help=f"teach: how far above each new corner the arm shows it, "
                                                                    f"mm (default {SHOW_MM:g})")
        p.add_argument("--contact", help="adjust: with --straight, where the probe meets the pad above E0,E2,E6,E4, in mm "
                                         "along the lift, as check prints it (check --save records it instead)")
        p.add_argument("--save", action="store_true",
                       help="check: store --clear, --up and the measured lift height in jelly_config.json as the defaults")
    return ap


COMMANDS = {"ports": cmd_ports, "mass": cmd_mass, "note": cmd_note, "scale": cmd_scale, "hand": cmd_hand, "drift": cmd_drift,
            "arm": cmd_arm, "teach": cmd_teach, "check": cmd_check, "adjust": cmd_adjust, "press": cmd_press,
            "grasp": cmd_grasp}

if __name__ == "__main__":
    a = parser().parse_args()
    COMMANDS[a.cmd](a)
