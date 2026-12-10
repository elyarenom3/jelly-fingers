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
  python collect.py hand  --dev PORT --finger F01 --stage fresh --rounds 20
  python collect.py drift --dev PORT --finger F04 --hours 168

With the arm (cartridge on the fixed jaw, probe standing in the cradle):
  python collect.py arm   --arm auto                        find the arm and print its joint angles
  python collect.py teach --arm auto                        store 5 poses by moving the limp arm by hand
  python collect.py teach --arm auto --lift-only            keep the four corners, teach only the lifted pose again
  python collect.py check --arm auto --dev PORT             rehearse the press motion point by point, get told what to change
  python collect.py press --arm auto --dev PORT --finger F01 --stage fresh --n 600 [--clear 12 --up 1]
  python collect.py grasp --arm auto --dev PORT --empty     store the angle where the anvil meets the bare pad
  python collect.py grasp --arm auto --dev PORT --mode touch|load|blind --tilt --object crisp --condition 4

Files this script writes, all in the folder I run it from:
  jelly_config.json    load cell calibration, taught arm poses, pad limit
  presses_<finger>.csv one row per frame: 12 label columns, then 224 raw numbers
  drift_<finger>.csv   same columns, unloaded frames only
  masses.csv           date, finger, what, grams
  notes.csv            date, finger, text
  grasp_trials.csv     one row per grasp trial with its two scores

--dev is the Arduino's serial port. --arm is the RoArm's serial port, or "auto" to search for it.
Arm positions are joint angles in radians, read from and sent to the arm's own firmware.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from jf_common import Log, QUICK_PAIRS, Readout, feature_vector

CFG = "jelly_config.json"
WIN_L, WIN_W = 28.0, 14.0        # membrane window in mm, same as jelly_finger.scad
G = 9.80665
G_OPEN = 1.60                    # gripper angle used while pressing: about 90 degrees open
LIFT_MM = 8.0                    # pose 5 of teach is about this far above pose 1 (a pencil); check can measure it better
CLEAR_MM = 12.0                  # press: the pad waits this far above the probe between presses, unless --clear says otherwise
UP_MM = 1.0                      # press: each press starts this far above the taught touch, unless --up says otherwise
HOVER_MM = 40.0                  # the first move of a run arrives this far above the waiting pose, if the joints allow it
F_TOUCH = 0.02                   # newtons: anything above this counts as contact
TILT_DEG = 3.0                   # a lifted pose that turns the wrist or roll by more than this is a tilt, not a lift
MARGIN = 0.03                    # radians kept between a planned pose and a joint limit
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
            ports = [p.device for p in list_ports.comports() if p.device != skip]
        else:
            ports = [port]
        self.ser = None
        for name in ports:
            s = serial.Serial()
            s.port, s.baudrate, s.timeout = name, 115200, 0.05
            s.rts = False                # raising RTS or DTR restarts the arm's controller
            s.dtr = False
            try:
                s.open()
                time.sleep(0.3)
                self.ser = s
                self.feedback(timeout=1.5)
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

    def send(self, q, spd=0, acc=10):
        """Sends six joint targets. spd is in encoder counts per second (0 means as fast as possible)."""
        q = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        cmd = {"T": 102}
        cmd.update({k: round(float(x), 4) for k, x in zip(self.KEYS, q)})
        cmd.update(spd=int(spd), acc=int(acc))
        self._tx(cmd)

    def goto(self, q, seconds=1.0, fix=3):
        """
        Moves to q and waits until the arm has stopped. Then nudges the command until the
        encoders agree with q, because these servos stop a few counts short under load.
        The gripper joint is sent but left out of the correction.
        """
        q = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        counts = np.abs(q - self.read()).max() / self.COUNT
        self.send(q, spd=int(np.clip(counts / max(seconds, 0.05), 60, 1500)), acc=30)
        end, prev, still = time.time() + 2 * seconds + 2.0, None, 0
        while time.time() < end:
            cur = self.read()
            if np.abs(cur - q)[:5].max() < 0.01:
                break
            still = still + 1 if prev is not None and np.abs(cur - prev).max() < 1.5 * self.COUNT else 0
            if still >= 3:
                break
            prev = cur
            time.sleep(0.03)
        cmd = q.copy()
        for _ in range(fix):
            time.sleep(0.12)
            err = (q - self.read())[:5]
            if np.abs(err).max() < 2.5 * self.COUNT:
                break
            cmd[:5] = np.clip(cmd[:5] + 0.8 * err, q[:5] - 0.08, q[:5] + 0.08)
            self.send(cmd, spd=200, acc=30)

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
        """Motors on, holding the pose the arm is in now."""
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
    """Text picture of the template seen from above, electrode E0 at the top left."""
    here = 0 if side == "A" else 1
    print("        E0 end" + " " * 13 + "E2 end")
    for jj in range(3):
        cells = ["X" if (ii, jj) == (i, j) else ("o" if (ii + jj) % 2 == here else ".") for ii in range(4)]
        left, right = ("<<", "  ") if side == "A" else ("  ", ">>")
        mark = left if jj == 1 else "  "
        tail = right if jj == 1 else "  "
        print(f"     {mark} |  " + "    ".join(cells) + f"  | {tail}")
    print("     X = press here, o = other holes in this position, arrows = the notched end of the template")


def cmd_hand(a):
    dev, c = Readout(a.dev), cfg_load()
    need(c, "hx_per_n", "run 'python collect.py scale' first")
    log = Log(a.out or f"presses_{a.finger}.csv")
    rng = np.random.default_rng()
    press = int(time.time())                                   # unique press ids across runs
    done = 0
    for rnd in range(a.rounds):
        for side in "AB":
            holes = [(i, j) for i, j in GRID if (i + j) % 2 == (0 if side == "A" else 1)]
            end_name = "E0, E7 and E6" if side == "A" else "E2, E3 and E4"
            input(f"\nRound {rnd + 1} of {a.rounds}, position {side}. Seat the template with its notch at the end "
                  f"with leads {end_name}. Press Enter.")
            temp, rh = env(dev)
            for k in rng.permutation(len(holes)):
                i, j = holes[k]
                u, v = grid_uv(i, j)
                show_hole(side, i, j)
                input("Stylus in hole X, tip clear of the skin. Press Enter, then push down slowly and lift off.")
                zero = np.mean([dev.load_raw() for _ in range(5)])             # re-zero every press
                meta = dict(finger=a.finger, stage=a.stage, press=press, u=u, v=v,
                            x_mm=u * WIN_L, y_mm=v * WIN_W, temp_c=temp, rh=rh)
                for _ in range(2):                                             # two unloaded frames per press
                    _, raw = dev.frame()
                    log.row(raw, t=time.time(), step=0, force_n=0.0, **meta)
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
                        log.row(raw, t=time.time(), step=n, force_n=f, **meta)
                    if peak > 0.3 * a.fmax and f < 0.02:                       # pressed and released
                        break
                press += 1
                done += 1
                note = "" if n >= 4 else "  (few frames: press more slowly next time)"
                print(f"\r   press {done}: peak {peak:.2f} N, {n} frames kept{note}" + " " * 20)
    print(f"\n{done} presses added.")
    file_summary(log.f.name, a.finger)


# ----------------------------------------------------------------------------- presses with the arm

def cmd_arm(a):
    arm = Arm(a.arm)
    fb = arm.feedback()
    print("found the arm on", arm.port)
    print("joint angles, rad:", "  ".join(f"{k} {float(fb[f]):+.3f}" for k, f in zip(Arm.KEYS, Arm.FB)))
    print("joint loads:      ", "  ".join(f"{k} {fb.get(k, '?')}" for k in ["tB", "tS", "tE", "tT", "tR", "tG"]))
    print(f"supply: {float(fb.get('v', 0)) / 100:.1f} V")
    if input("Type y and Enter to open and close the gripper a little as a motion test: ").strip().lower() == "y":
        g = float(fb["g"])
        arm.grip(max(Arm.LO[5], g - 0.3), spd=400, acc=20)
        time.sleep(1.2)
        arm.grip(g, spd=400, acc=20)
    arm.close()


LIFTED = ("LIFTED: straight up from the E0 corner, skin about 8 mm (a pencil) clear of the probe. Lift by the forearm, "
          "not by turning the gripper, so the pad stays level and the wrist does not turn")


def lift_tilt(lift):
    """How far a lift turns the wrist or the roll, in degrees, and which of the two. A straight lift turns neither."""
    j = 3 if abs(lift[3]) >= abs(lift[4]) else 4
    return abs(float(np.degrees(lift[j]))), ("wrist", "roll")[j - 3]


def cmd_teach(a):
    arm, c = Arm(a.arm), cfg_load()
    names = ["corner nearest E0 (u=0 v=0), probe just touching the skin",
             "corner nearest E2 (u=1 v=0), just touching",
             "corner nearest E6 (u=0 v=1), just touching",
             "corner nearest E4 (u=1 v=1), just touching"]
    if a.lift_only:
        need(c, "touch", "run teach without --lift-only first")
        poses, names = [np.array(t) for t in c["touch"]], []
    else:
        poses = []
    print("The arm may drive itself to its start pose before the motors let go. Keep hands and the rig clear,")
    print("then catch the forearm as soon as it stops.")
    input("Press Enter to switch the motors off.")
    arm.limp()
    for nm in names:
        input(f"Move the arm by hand to: {nm}. Hold it still and press Enter.")
        poses.append(np.mean([arm.read() for _ in range(3)], axis=0))
    while True:
        input(f"Move the arm by hand to: {LIFTED}. Hold it still and press Enter.")
        lifted = np.mean([arm.read() for _ in range(3)], axis=0)
        lift = lifted - poses[0]
        print("lift per joint, degrees: " + "  ".join(f"{k} {np.degrees(x):+.1f}" for k, x in zip(arm.keys[:5], lift[:5])))
        tilt, joint = lift_tilt(lift)
        if tilt <= TILT_DEG:
            break
        print(f"That turns the {joint} by {tilt:.0f} degrees: it is a tilt, not a lift. Every move up along it would tilt "
              f"the pad and swing it sideways, and 'up' at the start of a press would not be up.")
        if not ask("Try the lifted pose again?"):
            break
    input("Keep holding the arm in the lifted pose. Press Enter and the motors lock again.")
    arm.stiff()
    p = np.array(poses + [lifted])
    p[:, 5] = G_OPEN                                           # the gripper stays wide open in every press pose
    c["touch"], c["lift"], c["keys"] = p[:4].tolist(), (p[4] - p[0]).tolist(), arm.keys
    cfg_save(c)
    print(("saved the lifted pose to " if a.lift_only else "saved 5 poses to ") + CFG)
    along = np.abs(p[1] - p[0])[:5].max()
    across = np.abs(p[2] - p[0])[:5].max()
    up = np.abs(p[4] - p[0])[:5].max()
    print(f"largest joint change: E0 to E2 corner {along:.3f} rad, E0 to E6 corner {across:.3f} rad, touch to lift {up:.3f} rad")
    if min(along, across, up) < 0.005:
        print("WARNING: one of these is close to zero. Two poses are the same. Run teach again and move the arm between prompts.")
    arm.close()


def touch_pose(c, u, v):
    t = np.array(c["touch"])
    return (1 - u) * (1 - v) * t[0] + u * (1 - v) * t[1] + (1 - u) * v * t[2] + u * v * t[3]


def lift_mm(c):
    """How far pose 5 of teach is above pose 1, in mm: LIFT_MM, unless check measured it and saved lift_mm."""
    return float(c.get("lift_mm", LIFT_MM))


def mm(c, x):
    """The joint move for x mm along the taught lift."""
    return np.array(c["lift"]) * (x / lift_mm(c))


def room_mm(arm, q, c):
    """How far the arm can go from q along the lift, in mm, before a joint comes within MARGIN of its limit."""
    lift = np.array(c["lift"])
    room = np.inf
    for j in np.flatnonzero(np.abs(lift[:5]) > 1e-6):
        edge = arm.HI[j] - MARGIN if lift[j] > 0 else arm.LO[j] + MARGIN
        room = min(room, max((edge - q[j]) / lift[j], 0.0) * lift_mm(c))
    return float(room)


def glide(arm, q, seconds=3.0, steps=30, settle=True):
    """
    Moves to q in small steps along a straight line in joint space, so every joint arrives together.
    One big move command runs every servo at the same speed, so the joints with small changes finish
    early, and the last ones to finish swing the pad in from the side or drag it across the rig.
    settle=True ends with a goto, which corrects the last few counts. The press steps correct themselves.
    """
    q = np.clip(np.asarray(q, dtype=float), arm.LO, arm.HI)
    q0 = arm.read()
    dt = seconds / steps
    spd = np.abs(q - q0).max() / steps / arm.COUNT / dt * 1.3          # counts per second for the busiest joint
    for k in range(1, steps + 1):
        arm.send(q0 + (q - q0) * k / steps, spd=int(np.clip(spd, 40, 1500)), acc=30)
        time.sleep(dt)
    if settle:
        arm.goto(q, seconds=0.5)


def approach(arm, c, wait):
    """From wherever the arm is: up and over to HOVER_MM above the waiting pose over E0, then down along the lift."""
    hover = min(HOVER_MM, room_mm(arm, wait, c))
    if hover < HOVER_MM - 0.5:
        print(f"approach: hovering {hover:.0f} mm above the waiting pose instead of {HOVER_MM:.0f}, a joint is near its limit")
    glide(arm, wait + mm(c, hover), seconds=4.0, steps=40)
    glide(arm, wait, seconds=1.5, steps=15)


def park(arm, c, clear):
    """Straight up along the lift from wherever the arm stopped, then across to wait over E0."""
    glide(arm, arm.read() + mm(c, clear), seconds=0.6, steps=8, settle=False)
    glide(arm, touch_pose(c, 0, 0) + mm(c, clear), seconds=1.0, steps=10)


def press_heights(a, c, arm):
    """The waiting and starting heights for this run, mm above the taught touch, checked against the joint limits."""
    clear = a.clear if a.clear is not None else float(c.get("clear", CLEAR_MM))
    up = a.up if a.up is not None else float(c.get("up", UP_MM))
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


def step_down(arm, dev, c, a, start, zero, on_frame=None):
    """
    Steps down from start, a.step of the lift at a time, until the force limit or a.max_steps.
    Returns the force after each step, in newtons, and why it stopped.
    """
    lift = np.array(c["lift"])
    forces, f = [], 0.0
    for step in range(1, a.max_steps + 1):
        arm.goto(start - step * a.step * lift, seconds=0.15, fix=1)
        time.sleep(a.hold)
        hx, raw = dev.frame()
        last, f = f, (hx - zero) / c["hx_per_n"]
        forces.append(f)
        if on_frame is not None:
            on_frame(step, f, raw)
        if f + max(0.0, f - last) >= a.fmax:           # stop if this step, or one more like it, passes the limit
            return forces, "force limit"
    return forces, "max steps"


def cmd_press(a):
    arm, dev, c = Arm(a.arm, skip=a.dev), Readout(a.dev), cfg_load()
    need(c, "hx_per_n", "run 'python collect.py scale' first")
    need(c, "touch", "run 'python collect.py teach' first")
    clear, up = press_heights(a, c, arm)
    print(f"waiting {clear:g} mm above the probe between presses, each press starts {up:g} mm above the taught touch "
          f"and steps down {a.step * lift_mm(c):.2f} mm at a time")
    log = Log(a.out or f"presses_{a.finger}.csv")
    rng = np.random.default_rng()
    approach(arm, c, touch_pose(c, 0, 0) + mm(c, clear))       # up and over the rig, then down along the lift
    for p in list(range(32, a.pgain, 16)) + ([a.pgain] if a.pgain > 16 else []):
        arm.gain(p)                                            # raise the gain in stages, a jump can trip the current limit
        time.sleep(0.3)
    try:
        press0 = int(time.time())                              # unique press ids across runs
        for n in range(a.n):
            if a.grid:                                         # the same 12 points as the hand template
                u, v = grid_uv(*GRID[n % len(GRID)])
            else:
                u, v = rng.random(2)
            t = touch_pose(c, u, v)
            wait, start = t + mm(c, clear), t + mm(c, up)
            glide(arm, wait, seconds=0.8, steps=8)             # across at the waiting height, every joint together
            time.sleep(0.3)
            zero = np.mean([dev.load_raw() for _ in range(5)])                 # re-zero every press
            temp, rh = env(dev)
            meta = dict(finger=a.finger, stage=a.stage, press=press0 + n, u=u, v=v,
                        x_mm=u * WIN_L, y_mm=v * WIN_W, temp_c=temp, rh=rh)
            for _ in range(2):                                 # two unloaded frames per press
                _, raw = dev.frame()
                log.row(raw, t=time.time(), step=0, force_n=0.0, **meta)
            glide(arm, start, seconds=0.3 + 0.03 * (clear - up), steps=8, settle=False)   # down to the start, together
            kept = []

            def keep(step, f, raw, meta=meta):
                if f > F_TOUCH:                                # only log frames with real contact
                    kept.append(step)
                    log.row(raw, t=time.time(), step=step, force_n=f, **meta)

            forces, why = step_down(arm, dev, c, a, start, zero, keep)
            glide(arm, wait, seconds=0.6, steps=8, settle=False)               # straight back up along the lift
            print(f"press {n + 1}/{a.n}  u={u:.2f} v={v:.2f}  peak {max(forces, default=0.0):.2f} N  "
                  f"{len(forces)} steps  {len(kept)} frames kept")
    finally:
        park(arm, c, clear)                                    # up first, then across to wait over E0
        if a.pgain > 16:
            arm.gain_reset()
        arm.close()
        file_summary(log.f.name, a.finger)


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


def geometry(c, arm, step_frac, clear):
    """What the taught poses imply for the press motion: resolution, room before the joint limits, how the lift is made up."""
    lift = np.array(c["lift"])
    L = lift_mm(c)
    counts = np.abs(lift[:5]) / arm.COUNT                      # encoder counts per lift on each joint
    j = int(np.argmax(counts))
    per_count = L / counts[j] if counts[j] > 0 else np.inf      # mm along the lift per count of the busiest joint
    corners = np.array(c["touch"])
    wait0 = touch_pose(c, 0, 0) + mm(c, clear)
    tilt, joint = lift_tilt(lift)
    return dict(lift_mm=L, busiest=arm.KEYS[j], per_count=per_count, step_mm=step_frac * L, tol_mm=2.5 * per_count,
                tilt_deg=tilt, tilt_joint=joint,
                max_clear=min(room_mm(arm, t, c) for t in corners), hover=min(HOVER_MM, room_mm(arm, wait0, c)))


def advise(g, clear, up, a, pts, answers):
    """
    Turns what check measured and what I answered into the changes to make, and the settings to try next.
    Each point in pts has: name, f_wait (newtons at the waiting pose, against the zero taken before the approach),
    f_start (newtons more at the start of the press than at the waiting pose), k_first (first step with contact:
    0 at the start, None if none), forces (one per step, against the waiting pose), why, clear_at_wait, cradle
    (None, or "across", "down" or "press" for when the pad or carrier touched the cradle), dragged.
    answers may hold approach_ok, level, gap_mm. Returns (lines, new) where new holds clear, up, step and maybe lift_mm.
    """
    out, info, new = [], [], dict(clear=clear, up=up, step=a.step)
    s = g["step_mm"]

    def names(sel):
        return ", ".join(p["name"] for p in pts if sel(p))

    if g["tilt_deg"] > TILT_DEG:
        out.append(f"Pose 5 turns the {g['tilt_joint']} by {g['tilt_deg']:.0f} degrees: that is a tilt, not a lift. Every "
                   f"move up along it tilts the pad and swings it sideways, and 'up' at the start of a press is not up. "
                   f"Re-teach pose 5 with 'python collect.py teach --lift-only', lifting by the forearm with the pad level, "
                   f"then run check again.")
    w = [p["f_wait"] for p in pts]
    steady = (len(pts) > 1 and np.median(w) > F_TOUCH and max(w) - min(w) < 2 * F_TOUCH
              and all(p["f_start"] < F_TOUCH for p in pts))
    if steady:
        out.append(f"The load cell reads {np.median(w):.2f} N at every waiting pose, the same everywhere, and nothing more "
                   f"on the way down to the start. That looks like an offset rather than the pad touching: the arm or a "
                   f"cable moved the cradle or its leads after the zero was taken. Check by eye that the pad is in the air "
                   f"at the waiting pose; if it is, keep the cables clear of the cradle and run check again.")
    low = names(lambda p: (p["f_wait"] > F_TOUCH and not steady) or not p["clear_at_wait"] or p["cradle"] == "across")
    if low:
        want = min(clear + 4.0, g["max_clear"])
        new["clear"] = round(want, 1)
        out.append(f"Something touches at the waiting height or on the way across over {low}. Raise --clear from "
                   f"{clear:g} to {new['clear']:g} mm" + (" (the most these poses allow)" if want < clear + 4.0 else "")
                   + ". If the pad hangs at an angle there, re-teach pose 5 by lifting straight up with the pad level.")
    if any(p["cradle"] == "down" for p in pts):
        out.append(f"The pad or carrier touched the cradle on the way down to the start over "
                   f"{names(lambda p: p['cradle'] == 'down')}: the taught touch is not straight above the probe there, or "
                   f"the pad is tilted. Re-teach those corners with the probe tip in the middle of the pad, and check that "
                   f"the pad sits level at the start pose.")
    hit = [p for p in pts if p["k_first"] is not None]
    if any(p["k_first"] == 0 for p in pts):
        new["up"] = round(up + 1.0, 1)
        out.append(f"The press is already in contact at its start over {names(lambda p: p['k_first'] == 0)}: the taught "
                   f"touch is below the surface there. Raise --up from {up:g} to {new['up']:g} mm and run check again.")
    elif hit:
        lo, hi = min(hit, key=lambda p: p["k_first"]), max(hit, key=lambda p: p["k_first"])
        kmin, kmax = lo["k_first"], hi["k_first"]
        if kmin < 2:
            new["up"] = round(up + (3 - kmin) * s, 1)
            out.append(f"Contact comes at step {kmin} over {lo['name']}, with nothing to spare. Raise --up from {up:g} "
                       f"to {new['up']:g} mm.")
        elif kmin > 8:
            new["up"] = round(max(0.0, up - (kmin - 4) * s), 1)
            out.append(f"Every press spends at least {kmin} steps in the air before touching. Lower --up from {up:g} "
                       f"to {new['up']:g} mm to save about {kmin - 4} steps a press.")
        if (kmax - kmin) * s > 1.0:
            out.append(f"The taught touch plane is uneven: contact comes {(kmax - kmin) * s:.1f} mm later over {hi['name']} "
                       f"than over {lo['name']}. Re-teach the four corners with the probe just touching at each: the "
                       f"{hi['name']} side is taught too high, or the {lo['name']} side too low. Until then keep --up high "
                       f"enough for {lo['name']}.")
    if any(p["k_first"] is None for p in pts):
        out.append(f"No contact within {a.max_steps} steps ({a.max_steps * s:.1f} mm) over "
                   f"{names(lambda p: p['k_first'] is None)}: the taught touch is far above the surface there, or pose 5 "
                   f"is less than {g['lift_mm']:g} mm up. Re-teach those corners, or lower --up.")
    if any(p["cradle"] == "press" for p in pts):
        deep = max(len(p["forces"]) for p in pts if p["cradle"] == "press") * s
        out.append(f"The carrier reached the cradle while pressing over {names(lambda p: p['cradle'] == 'press')}, after "
                   f"going up to {deep:.1f} mm below the start. With the probe in the cradle that means the pad is pressed "
                   f"at an angle or well off the probe tip. Make the press stop sooner: lower --fmax from {a.fmax:g} N or "
                   f"--max-steps from {a.max_steps}, and check that the pad sits level over the probe at the start pose.")
    if any(p["dragged"] for p in pts) or answers.get("level") is False:
        how = (f"dragged on the way up over {names(lambda p: p['dragged'])}" if any(p["dragged"] for p in pts)
               else "tilts as it rises")
        out.append(f"The pad {how}: the taught lift is not straight up. Re-teach pose 5 with 'python collect.py teach "
                   f"--lift-only', lifting by the forearm with the pad level.")
    if answers.get("approach_ok") is False:
        out.append(f"The first move still came in low. It hovered {g['hover']:.0f} mm above the waiting pose"
                   + (", less than HOVER_MM because a joint is near its limit. Re-teach pose 5 with more shoulder and "
                      "less wrist so the joints have room." if g["hover"] < HOVER_MM - 0.5
                      else ". Raise HOVER_MM in collect.py, or raise --clear."))
    if s < g["per_count"]:
        new["step"] = float(np.ceil(g["per_count"] / g["lift_mm"] / 0.005) * 0.005)
        out.append(f"A step of {s:.2f} mm is less than one encoder count of the {g['busiest']} joint, {g['per_count']:.2f} mm "
                   f"along this lift, so the arm moves in single-count jumps every {g['per_count'] / s:.1f} steps. "
                   f"--step {new['step']:g} makes every step one count.")
    sudden = [p for p in hit if p["why"] == "force limit" and len(p["forces"]) == p["k_first"]]
    if hit and len(sudden) == len(hit):
        info.append("The force jumps from nothing to more than half of --fmax within one step over every point. That is "
                    "a rigid surface, as the dummy should be; a gel skin ramps up more gently. Nothing to change for this.")
    gap = answers.get("gap_mm")
    if gap is not None and gap > 0:
        est = gap / clear * g["lift_mm"]
        if abs(est - g["lift_mm"]) > 1.0:
            new["lift_mm"] = round(est, 1)
            out.append(f"A gap of {gap:g} mm where I planned {clear:g} means pose 5 is about {est:.1f} mm up, not "
                       f"{g['lift_mm']:g}. check --save stores that as lift_mm, so --clear and --up become true millimetres.")
    if not out:
        out.append(f"Nothing to change. Press with --clear {clear:g} --up {up:g}.")
    return out + info, new


def cmd_check(a):
    """
    Rehearses the press motion on the real arm, point by point, and tells me what to change.
    The rig is set up exactly as for a press run: cartridge or dummy on the jaw, probe standing in the cradle.
    I watch the arm and answer a few questions; it watches the load cell, where anything that touches the
    cradle or the probe shows up. At the end it lists the settings to change and the poses to re-teach,
    and writes a summary to notes.csv.
    """
    arm, dev, c = Arm(a.arm, skip=a.dev), Readout(a.dev), cfg_load()
    need(c, "hx_per_n", "run 'python collect.py scale' first")
    need(c, "touch", "run 'python collect.py teach' first")
    clear, up = press_heights(a, c, arm)
    g = geometry(c, arm, a.step, clear)
    lift = np.array(c["lift"])
    print("taught lift per joint, degrees: " + "  ".join(f"{k} {np.degrees(x):+.1f}" for k, x in zip(arm.KEYS[:5], lift[:5])))
    print(f"I take that lift as {g['lift_mm']:g} mm. One encoder count of the {g['busiest']} joint is {g['per_count']:.2f} mm "
          f"of it, so the arm places the pad to about {g['tol_mm']:.1f} mm.")
    print(f"waiting {clear:g} mm up (at most {g['max_clear']:.0f} mm with these poses), pressing from {up:g} mm up in steps "
          f"of {g['step_mm']:.2f} mm, first move hovers {g['hover']:.0f} mm above the waiting pose")
    zero = np.array([dev.load_raw() for _ in range(10)], dtype=float)
    noise = zero.std() / c["hx_per_n"]
    zero = zero.mean()
    print(f"load cell noise {1000 * noise:.1f} mN, contact threshold {1000 * F_TOUCH:.0f} mN"
          + (" (noisy: contact readings near the threshold may be wrong)" if 3 * noise > F_TOUCH else ""))

    def force(zero_at, n=3):
        return float(np.mean([dev.load_raw() for _ in range(n)]) - zero_at) / c["hx_per_n"]

    points = [(f"({i},{j})", *grid_uv(i, j)) for i, j in GRID] if a.grid else POINTS
    answers, pts = {}, []
    print("Hands clear: the arm goes up and over to the waiting pose over E0.")
    approach(arm, c, touch_pose(c, 0, 0) + mm(c, clear))
    if not a.auto:
        answers["approach_ok"] = ask("Did the arm come in from above, without touching the rig?")
    try:
        for n, (name, u, v) in enumerate(points):
            t = touch_pose(c, u, v)
            wait, start = t + mm(c, clear), t + mm(c, up)
            glide(arm, wait, seconds=0.8, steps=8)
            time.sleep(0.3)
            p = dict(name=name, f_wait=force(zero), clear_at_wait=True, cradle=None, dragged=False)
            zero_here = zero + p["f_wait"] * c["hx_per_n"]      # like press, which zeros again at every waiting pose
            if not a.auto:
                p["clear_at_wait"] = ask(f"{name}: is the pad clear of the cradle and the probe here?")
                if n == 0:
                    answers["gap_mm"] = ask_mm(f"{name}: gap between the pad and the probe tip, in mm")
            glide(arm, start, seconds=0.3 + 0.03 * (clear - up), steps=8, settle=False)
            time.sleep(0.3)
            p["f_start"] = force(zero_here)
            p["forces"], p["why"] = step_down(arm, dev, c, a, start, zero_here)
            k = [i + 1 for i, f in enumerate(p["forces"]) if f > F_TOUCH]
            p["k_first"] = 0 if p["f_start"] > F_TOUCH else (k[0] if k else None)
            if not a.auto:
                p["cradle"] = ask_when(f"{name}: did the pad or carrier touch the cradle, or the side of the probe, "
                                       f"at any point from the waiting pose to here?")
            glide(arm, wait, seconds=0.6, steps=8, settle=False)
            if not a.auto:
                p["dragged"] = ask(f"{name}: did the pad drag or slip sideways on the way up?", "n")
                if n == 0:
                    answers["level"] = ask(f"{name}: did the pad stay level on the way up?")
            where = ("at the start" if p["k_first"] == 0 else
                     f"step {p['k_first']} ({p['k_first'] * g['step_mm']:.1f} mm down)" if p["k_first"] else "none")
            print(f"{name}: {p['f_wait']:.2f} N at the waiting pose, {p['f_start']:+.2f} N more at the start, first contact "
                  f"{where}, stopped after {len(p['forces'])} steps at {max(p['forces'], default=0.0):.2f} N ({p['why']})")
            pts.append(p)
    finally:
        park(arm, c, clear)
    drift = force(zero, 5)
    arm.close()
    if abs(drift) > F_TOUCH:
        print(f"the load cell zero moved by {1000 * drift:.0f} mN during the check, so readings near the threshold are uncertain")
    lines, new = advise(g, clear, up, a, pts, answers)
    print("\nWhat to change:")
    for i, line in enumerate(lines, 1):
        print(f" {i}. {line}")
    contact = " ".join(f"{p['name']} w{p['f_wait']:.2f} s{p['f_start']:+.2f} "
                       + ("start" if p["k_first"] == 0 else f"s{p['k_first']}" if p["k_first"] else "none") for p in pts)
    flags = [f"cradle touched {p['name']} {p['cradle']}" for p in pts if p["cradle"]]
    flags += [f"drag {names}" for names in [", ".join(p["name"] for p in pts if p["dragged"])] if names]
    add_row("notes.csv", ["date", "finger", "text"],
            [now(), a.finger, f"check: clear {clear:g} up {up:g} step {g['step_mm']:.2f} mm, first contact {contact}"
             + ("; " + "; ".join(flags) if flags else "") + f". {lines[0]}"])
    if a.save:
        c["clear"], c["up"] = clear, up
        if "lift_mm" in new:
            c["lift_mm"] = new["lift_mm"]
        cfg_save(c)
        print(f"saved to {CFG}: clear {clear:g}, up {up:g}" + (f", lift_mm {new['lift_mm']:g}" if "lift_mm" in new else ""))
    opts = f"--clear {new['clear']:g} --up {new['up']:g}" + (f" --step {new['step']:g}" if new["step"] != a.step else "")
    base = f"python collect.py {{}} --arm {a.arm} --dev {a.dev} --finger {a.finger}"
    if new["clear"] != clear or new["up"] != up or new["step"] != a.step or not lines[0].startswith("Nothing"):
        print("Next: " + base.format("check") + " " + opts)
    else:
        print("Ready: " + base.format("press") + f" --stage {a.stage} --n 600 " + opts)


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
    for name in ["ports", "mass", "note", "scale", "hand", "drift", "arm", "teach", "check", "press", "grasp"]:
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
        p.add_argument("--timeout", type=float, default=20, help="hand: seconds to wait for one press")
        p.add_argument("--n", type=int, default=300); p.add_argument("--grid", action="store_true")
        p.add_argument("--step", type=float, default=0.03, help="press step as a fraction of the lift move")
        p.add_argument("--max-steps", type=int, default=40); p.add_argument("--hold", type=float, default=0.25)
        p.add_argument("--fmax", type=float, default=1.0, help="stop pressing at this force, newtons")
        p.add_argument("--pgain", type=int, default=0, help="press: servo position gain while pressing, for example 48. 0 leaves the firmware value")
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
        p.add_argument("--lift-only", action="store_true", help="teach: keep the four corners, teach only the lifted pose again")
        p.add_argument("--save", action="store_true",
                       help="check: store --clear, --up and the measured lift height in jelly_config.json as the defaults")
    return ap


COMMANDS = {"ports": cmd_ports, "mass": cmd_mass, "note": cmd_note, "scale": cmd_scale, "hand": cmd_hand, "drift": cmd_drift,
            "arm": cmd_arm, "teach": cmd_teach, "check": cmd_check, "press": cmd_press, "grasp": cmd_grasp}

if __name__ == "__main__":
    a = parser().parse_args()
    COMMANDS[a.cmd](a)
