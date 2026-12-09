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
  python collect.py press --arm auto --dev PORT --finger F01 --stage fresh --n 600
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
HOVER = 5                        # how far above the lift pose the first move of a press run arrives, in lift heights
                                 # (5 x 8 mm, about 4 cm); approach() uses less if a joint would pass its limit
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


def cmd_teach(a):
    arm, c = Arm(a.arm), cfg_load()
    names = ["corner nearest E0 (u=0 v=0), probe just touching the skin",
             "corner nearest E2 (u=1 v=0), just touching",
             "corner nearest E6 (u=0 v=1), just touching",
             "corner nearest E4 (u=1 v=1), just touching",
             "LIFTED: back over the E0 corner, skin about 8 mm clear of the probe"]
    print("The arm may drive itself to its start pose before the motors let go. Keep hands and the rig clear,")
    print("then catch the forearm as soon as it stops.")
    input("Press Enter to switch the motors off.")
    arm.limp()
    poses = []
    for nm in names:
        input(f"Move the arm by hand to: {nm}. Hold it still and press Enter.")
        poses.append(np.mean([arm.read() for _ in range(3)], axis=0))
    input("Keep holding the arm in the lifted pose. Press Enter and the motors lock again.")
    arm.stiff()
    p = np.array(poses)
    p[:, 5] = G_OPEN                                           # the gripper stays wide open in every press pose
    c["touch"], c["lift"], c["keys"] = p[:4].tolist(), (p[4] - p[0]).tolist(), arm.keys
    cfg_save(c)
    print("saved 5 poses to", CFG)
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


def glide(arm, q, seconds=3.0, steps=30):
    """
    Moves to q in small steps along a straight line in joint space, so every joint arrives together.
    One big move command runs every servo at the same speed, so the joints with small changes finish
    early, and the last ones to finish swing the gripper in from below.
    """
    q = np.clip(np.asarray(q, dtype=float), arm.LO, arm.HI)
    q0 = arm.read()
    dt = seconds / steps
    spd = np.abs(q - q0).max() / steps / arm.COUNT / dt * 1.3          # counts per second for the busiest joint
    for k in range(1, steps + 1):
        arm.send(q0 + (q - q0) * k / steps, spd=int(np.clip(spd, 40, 1500)), acc=30)
        time.sleep(dt)
    arm.goto(q, seconds=0.5)                                               # settle and correct, as before


def approach(arm, c, lift):
    """
    From wherever the arm is: up and over to a hover pose above the lift pose over E0, then down onto it.
    The hover pose carries on along the taught lift for HOVER more lift heights, or fewer if that would push
    a joint past its limit. glide would clip that joint and the last move down would no longer follow the lift.
    """
    over = touch_pose(c, 0, 0) + lift
    k, limited = float(HOVER), None
    for j in np.flatnonzero(np.abs(lift) > 1e-4):
        edge = arm.HI[j] - 0.03 if lift[j] > 0 else arm.LO[j] + 0.03       # stop 0.03 rad short of the limit
        kj = (edge - over[j]) / lift[j]
        if kj < k:
            k, limited = max(kj, 0.0), arm.KEYS[j]
    if limited:
        print(f"approach: hovering {k:.1f} lift heights above the lift pose instead of {HOVER}, "
              f"the {limited} joint is near its limit")
    glide(arm, over + k * lift, seconds=4.0, steps=40)
    glide(arm, over, seconds=1.5, steps=15)


def cmd_press(a):
    arm, dev, c = Arm(a.arm, skip=a.dev), Readout(a.dev), cfg_load()
    need(c, "hx_per_n", "run 'python collect.py scale' first")
    need(c, "touch", "run 'python collect.py teach' first")
    lift = np.array(c["lift"])
    log = Log(a.out or f"presses_{a.finger}.csv")
    rng = np.random.default_rng()
    approach(arm, c, lift)                                     # up and over the rig, then down along the lift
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
            q = touch_pose(c, u, v)
            arm.goto(q + lift, seconds=0.8)
            time.sleep(0.3)
            zero = np.mean([dev.load_raw() for _ in range(5)])                 # re-zero every press
            temp, rh = env(dev)
            meta = dict(finger=a.finger, stage=a.stage, press=press0 + n, u=u, v=v,
                        x_mm=u * WIN_L, y_mm=v * WIN_W, temp_c=temp, rh=rh)
            for _ in range(2):                                 # two unloaded frames per press
                _, raw = dev.frame()
                log.row(raw, t=time.time(), step=0, force_n=0.0, **meta)
            f = last = 0.0
            kept = 0
            for step in range(1, a.max_steps + 1):
                arm.goto(q - step * a.step * lift, seconds=0.15, fix=1)
                time.sleep(a.hold)
                hx, raw = dev.frame()
                last, f = f, (hx - zero) / c["hx_per_n"]
                if f > 0.02:                                   # only log frames with real contact
                    kept += 1
                    log.row(raw, t=time.time(), step=step, force_n=f, **meta)
                if f + max(0.0, f - last) >= a.fmax:           # stop if this step, or one more like it, passes the limit
                    break
            arm.goto(q + lift, seconds=0.5, fix=0)
            print(f"press {n + 1}/{a.n}  u={u:.2f} v={v:.2f}  peak {f:.2f} N  {step} steps  {kept} frames kept")
    finally:
        arm.goto(touch_pose(c, 0, 0) + lift, seconds=1.0)
        if a.pgain > 16:
            arm.gain_reset()
        arm.close()
        file_summary(log.f.name, a.finger)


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["ports", "mass", "note", "scale", "hand", "drift", "arm", "teach", "press", "grasp"]:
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
    a = ap.parse_args()
    {"ports": cmd_ports, "mass": cmd_mass, "note": cmd_note, "scale": cmd_scale, "hand": cmd_hand, "drift": cmd_drift,
     "arm": cmd_arm, "teach": cmd_teach, "press": cmd_press, "grasp": cmd_grasp}[a.cmd](a)
