"""
test_press.py  -  checks teach, press and check in collect.py against a stand-in arm and rig, no hardware needed.

    python test_press.py           runs everything in a few seconds
    python test_press.py -v        names each test as it runs

The stand-in arm goes exactly where it is sent, within the joint limits, remembers every command, and reports
x, y, z like the RoArm firmware (or not, to test firmware without them). The stand-in rig has its own true
geometry, which can differ from what the config believes: a lift that is really 28 mm, corners taught 8 mm
low, a tilted or bumpy surface, an offset on the load cell. Its force grows with how far the pad goes below
the surface. press, check and teach run against them with time.sleep and input() replaced, and the tests look
at the poses the arm was sent, what was saved, and what check advised.
"""
import argparse
import contextlib
import copy
import io
import json
import os
import re
import unittest
from unittest import mock

import numpy as np

import collect

HOME = np.array([0.0, 0.0, 1.5708, 0.0, 0.0, 3.14])          # where the arm's firmware parks it at power-up
REACH = 270.0                                                  # mm from the base axis to the E0 corner, as on my rig
PRESS = ["press", "--dev", "fake", "--finger", "DUMMY", "--stage", "trial", "--grid", "--n", "3"]
CHECK = ["check", "--dev", "fake", "--finger", "DUMMY"]


def synthetic_config():
    """
    Poses like my rig's: along the window (E0 to E2) the shoulder and elbow move, across it (E0 to E6) the base
    turns, 14 mm at 270 mm reach, and the lift is the one teach works out from the arm's geometry, 8 mm straight up.
    """
    t0 = np.array([-0.9, 0.55, 2.4, -1.3, 1.7, 1.6])
    du = np.array([0.0, 0.08, -0.15, 0.0, 0.0, 0.0])
    dv = np.array([-collect.WIN_W / REACH, 0.0, 0.0, 0.0, 0.0, 0.0])
    touch = [t0, t0 + du, t0 + dv, t0 + du + dv]
    return dict(hx_zero=0.0, hx_per_n=100000.0, keys=list(collect.Arm.KEYS), lift=collect.vertical_lift(touch).tolist(),
                touch=[t.tolist() for t in touch])


MY_POSES = [  # joint angles of my taught corners and the x, y, z the arm's firmware reported for each
    ([-0.901980703, 0.559902988, 2.446699357, -1.299281727, 1.644427405], [210.1065185, -265.8471704, 4.623515707]),
    ([-0.908116626, 0.595184546, 2.284097393, -1.22565065, 1.644427405], [224.5804505, -287.7732525, 11.88321771]),
    ([-0.874369049, 0.60438843, 2.465107126, -1.389786594, 1.647495366], [217.3553415, -259.9324639, 1.435907584]),
    ([-0.872835068, 0.627398142, 2.265689624, -1.228718611, 1.645961385], [236.8110998, -282.3181875, 4.386457837]),
    ([-0.872835068, 0.54609716, 2.425223626, -1.259398227, 1.589204096], [219.2438478, -261.3751036, 6.69455439]),
    ([-0.872835068, 0.612058334, 2.27796147, -1.260932208, 1.590738077], [235.9632005, -281.3073507, 12.98308316]),
    ([-0.908116626, 0.610524354, 2.457437222, -1.452679806, 1.590738077], [210.3288326, -269.5114918, 11.42971292]),
    ([-0.905048665, 0.605922411, 2.282563412, -1.216446765, 1.590738077], [225.5170073, -287.1525932, 6.718024238]),
]
EVENING = [q + [1.6] for q, _ in MY_POSES[:4]]     # my teach at 17:30 on 11 Dec: E0, E2, E6, E4
MORNING = [q + [1.6] for q, _ in MY_POSES[4:]]     # my teach earlier on 11 Dec, turned the other way at the base


def where(c, q, residual=False):
    """
    (u, v, height in mm above the taught touch) of a joint pose, from the first five joints: the inverse of
    touch_pose(c, u, v) + mm(c, height), which blends the four corners bilinearly, as taught corners never form
    an exact parallelogram. With residual=True it also returns how far the pose is from that family of press
    poses, in rad squared: about zero over the rig, large when the arm is somewhere else, like its power-up pose.
    """
    t = np.array(c["touch"], dtype=float)[:, :5]
    a, b, w = t[1] - t[0], t[2] - t[0], t[3] - t[2] - t[1] + t[0]
    up = (np.array(c["lift"]) / collect.lift_mm(c))[:5]
    d = (np.asarray(q, dtype=float)[:5] - t[0])

    def miss(x):
        return d - (x[0] * a + x[1] * b + x[0] * x[1] * w + x[2] * up)

    x = np.linalg.lstsq(np.stack([a, b, up], axis=1), d, rcond=None)[0]
    for _ in range(30):                                        # Gauss-Newton from the parallelogram's answer
        dx = np.linalg.lstsq(np.stack([a + x[1] * w, b + x[0] * w, up], axis=1), miss(x), rcond=None)[0]
        x = x + dx
        if np.abs(dx).max() < 1e-13:
            break
    return (x, float(np.sum(miss(x) ** 2))) if residual else x


class FakeArm(collect.Arm):
    """
    The arm's own send and goto, with the serial port replaced. q is what the servos are told, bias included. With
    the motors on the arm sits sag below that, which the encoders see and goto corrects, and hidden further below,
    which they don't see, as if the arm bent between its encoders and the pad. On a run of sends, which never wait
    for it, it trails up to lag behind along the lift, on the side it came from, as my arm did coming down in check
    at gain 48, and the encoders see that; a goto waits for it to catch up. path is every pose it really reached
    with the motors on, whether or not anything read the load cell there.
    """

    def __init__(self, start=HOME, fk=None, sag=None, hidden=None, lag=None):
        self.q = np.array(start, dtype=float)                  # where the servos are told to be
        self.moves = []                                        # (kind, pose as planned, speed for a send or seconds for a goto)
        self.gotos = []                                        # (pose as planned, seconds, fix, learn) for every goto
        self.gains, self.closed, self.port, self.keys = [], False, "fake", list(self.KEYS)
        self.fk = fk                                           # pose -> x, y, z in mm; None for firmware without them
        self.sag = np.zeros(6) if sag is None else np.asarray(sag, dtype=float)
        self.hidden = np.zeros(6) if hidden is None else np.asarray(hidden, dtype=float)
        self.lag = np.zeros(6) if lag is None else np.asarray(lag, dtype=float)
        self.behind, self.settling = 0.0, False                # how far it trails, in lags up the lift; inside a goto
        self.limp_now = False
        self.target, self.bias = None, np.zeros(6)
        self.path = []

    def actual(self):
        """Where the arm really is: where it was told, less the sag, which only shows with the motors on, and any trail."""
        return self.q.copy() if self.limp_now else self.q - self.sag - self.hidden + self.behind * self.lag

    def read(self):
        return self.q.copy() if self.limp_now else self.q - self.sag + self.behind * self.lag

    def feedback(self):
        q = self.read()
        fb = dict(zip(self.FB, (float(x) for x in q)))
        if self.fk is not None:
            fb.update(zip(("x", "y", "z"), (float(x) for x in self.fk(q))))
        return fb

    def _tx(self, cmd):
        pass

    def _drive(self, q, spd, acc):
        new = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        if self.settling or not self.lag.any():
            self.behind = 0.0
        else:                                                  # told further down, it trails further above
            down = -float(np.dot(new - self.q, self.lag) / np.dot(self.lag, self.lag))
            self.behind = float(np.clip(self.behind + down, -1.0, 1.0))
        self.q = new
        self.path.append(self.actual())

    def send(self, q, spd=0, acc=10):
        super().send(q, spd, acc)
        self.moves.append(("send", self.target.copy(), spd))

    def goto(self, q, seconds=1.0, fix=3, learn=False):
        self.moves.append(("goto", np.clip(np.asarray(q, dtype=float), self.LO, self.HI), seconds))
        self.gotos.append((self.moves[-1][1], seconds, fix, learn))
        self.settling = True                                  # it waits until the arm has caught up
        try:
            super().goto(q, seconds, fix, learn)
        finally:
            self.settling = False

    def limp(self):
        self.limp_now = True
        self.moves.append(("limp", self.q.copy(), 0))

    def stiff(self):
        self.moves.append(("stiff", self.q.copy(), 0))
        self.target = self.q.copy()                            # where I let go of it
        self.q = np.clip(self.q + self.bias, self.LO, self.HI)
        self.limp_now, self.behind = False, 0.0
        self.path.append(self.actual())                        # it drops as soon as the motors take its weight

    def gain(self, p):
        self.gains.append(p)

    def gain_reset(self):
        self.gains.append(0)

    def close(self):
        self.closed = True


class FakeRig:
    """
    The load cell and the electrodes. truth is the real geometry, scale the real mm in one of its mm, and
    surface(u, v) the real height of the probe tip in mm above truth's touch. The force is stiffness newtons for
    every real mm the pad goes below it, plus offset whenever the arm is over the rig, plus jolt(n) on the n-th
    reading, for a load cell that jumps now and then while the arm moves. shake (newtons, mm) adds its newtons to
    the first reading after the pad went up or down more than its mm in one move, as when my arm caught up at once.
    """

    def __init__(self, arm, truth, surface, stiffness, interrupt_at, offset, scale, per_n, stick=(0.0, 0.0), jolt=None,
                 shake=(0.0, 0.0)):
        self.arm, self.truth, self.surface, self.k = arm, truth, surface, stiffness
        self.interrupt_at, self.offset, self.scale, self.per_n = interrupt_at, offset, scale, per_n
        self.stick, self.stuck = stick, False                  # (newtons, mm): stays loaded until the pad rises that far
        self.jolt, self.readings = jolt, 0
        self.shake, self.seen = shake, 0                       # seen: how much of the arm's path the last reading followed
        self.frames, self.trace = 0, []                        # trace: (u, v, real height, force) per reading

    def real(self, q):
        """(u, v, real mm above truth's touch, whether the pad is over the rig) of a joint pose."""
        (u, v, h), res = where(self.truth, q, residual=True)
        return u, v, h * self.scale, res < 1e-4 and -0.5 <= u <= 1.5 and -0.5 <= v <= 1.5

    def force(self):
        u, v, h, over = self.real(self.arm.actual())
        f = self.k * max(0.0, self.surface(u, v) - h) + self.offset if over else 0.0
        if over and f > self.offset:
            self.stuck = True
        elif self.stuck and (not over or h > self.surface(u, v) + self.stick[1]):
            self.stuck = False
        if self.stuck and over:
            f = max(f, self.offset + self.stick[0])
        self.trace.append((u, v, h, f))
        return f

    def load_raw(self):
        self.readings += 1
        jolt = self.jolt(self.readings) if self.jolt else 0.0
        if self.shake[0]:
            hs = [self.real(q) for q in self.arm.path[max(self.seen - 1, 0):]]   # from where the last reading was
            if any(a[3] and b[3] and abs(b[2] - a[2]) > self.shake[1] for a, b in zip(hs, hs[1:])):
                jolt += self.shake[0]
            self.seen = len(self.arm.path)
        return -473338.5 + (self.force() + jolt) * self.per_n  # any zero offset; check and press measure their own

    def frame(self, quick=False):
        self.frames += 1
        if self.interrupt_at is not None and self.frames >= self.interrupt_at:
            raise KeyboardInterrupt                            # Ctrl+C in the middle of a press
        return self.load_raw(), np.zeros((28, 8))

    def close(self):
        pass


class FakeLog:
    def __init__(self, path):
        self.f, self.rows = argparse.Namespace(name=path), []

    def row(self, raw, **meta):
        self.rows.append(meta)


class Bench:
    """One stand-in arm and rig, and a way to run a collect command against them."""

    def __init__(self, c=None, truth=None, surface=lambda u, v: 0.0, stiffness=10.0, answers=None, start=HOME,
                 interrupt_at=None, offset=0.0, scale=1.0, xyz=True, sag=0.0, hidden=0.0, stick=(0.0, 0.0), jolt=None,
                 lag=0.0, shake=(0.0, 0.0)):
        self.c = c or synthetic_config()
        self.truth = copy.deepcopy(truth or self.c)
        per_mm = np.array(self.truth["lift"]) / scale / collect.lift_mm(self.truth)   # one real mm up the lift

        def fk(q):                                             # what the firmware would report: radial, sideways, up
            u, v, h = where(self.truth, q)                     # the arm reaches out 28 mm from E0 to E2 on my carrier
            return REACH + u * collect.WIN_L, v * collect.WIN_W, 100.0 + h * scale

        self.arm = FakeArm(start, fk if xyz else None, sag * per_mm, hidden * per_mm, lag * per_mm)
        self.rig = FakeRig(self.arm, self.truth, surface, stiffness, interrupt_at, offset, scale,
                           self.c.get("hx_per_n", 100000.0), stick, jolt, shake)
        self.answers, self.asked, self.log, self.saved, self.notes, self.out = answers or {}, [], None, None, [], ""

    def answer(self, prompt):
        """Answers a question by a fragment of its text, or presses Enter for the default."""
        self.asked.append(prompt)
        for key, value in self.answers.items():
            if key in prompt:
                return value
        return ""

    def run(self, *argv):
        a = collect.parser().parse_args(list(argv))
        self.log = FakeLog("fake.csv")
        self.arm.bias, self.arm.target = np.zeros(6), None     # a new run of collect.py knows nothing of the last one's
        out = io.StringIO()
        with (mock.patch.multiple(collect, Arm=lambda port, skip=None: self.arm, Readout=lambda port: self.rig,
                                  cfg_load=lambda: copy.deepcopy(self.c), cfg_save=lambda c: setattr(self, "saved", copy.deepcopy(c)),
                                  Log=lambda path: self.log, env=lambda dev: (24.0, 50.0), file_summary=lambda *x: None,
                                  add_row=lambda path, header, row: self.notes.append(row)),
              mock.patch.object(collect.time, "sleep", lambda s: None),
              mock.patch("builtins.input", lambda prompt="": self.answer(prompt)), contextlib.redirect_stdout(out)):
            try:
                collect.COMMANDS[a.cmd](a)
            finally:
                self.out = out.getvalue()
        return self.out

    def again(self, *argv):
        """Runs again with what the last run saved, on the same rig."""
        self.c, self.saved, self.notes = self.saved, None, []
        return self.run(*argv)

    def lowest(self):
        """The lowest the pad really went over the rig with the motors on, in real mm above truth's touch."""
        return min((h for u, v, h, over in map(self.rig.real, self.arm.path) if over), default=np.inf)

    def step_heights(self, real=False):
        """Heights of the press steps (the 0.15 s gotos), one list per press: in the config's mm, or real mm."""
        presses, cur = [], []
        for kind, q, x in self.arm.moves:
            if kind == "goto" and x == 0.15:
                cur.append(self.rig.real(q)[2] if real else where(self.c, q)[2])
            elif cur:
                presses.append(cur)
                cur = []
        return presses + ([cur] if cur else [])


class Geometry(unittest.TestCase):
    def setUp(self):
        self.c, self.arm = synthetic_config(), FakeArm()

    def test_mm_scales_the_taught_lift(self):
        np.testing.assert_allclose(collect.mm(self.c, 4.0), 0.5 * np.array(self.c["lift"]))
        self.c["lift_mm"] = 10.0                               # measured as 10 mm
        np.testing.assert_allclose(collect.mm(self.c, 5.0), 0.5 * np.array(self.c["lift"]))

    def test_room_stops_short_of_the_nearest_limit(self):
        q = np.array(self.c["touch"][0])
        q[1] = -1.43                                           # shoulder 0.14 rad from its limit, 0.03 kept back
        per_mm = abs(self.c["lift"][1]) / 8.0                  # the lift lowers the shoulder this much per mm
        self.assertAlmostEqual(collect.room_mm(self.arm, q, self.c), 0.11 / per_mm)

    def test_press_heights_defaults_and_refusals(self):
        a = collect.parser().parse_args(PRESS)
        self.assertEqual(collect.press_heights(a, self.c, self.arm), (collect.CLEAR_MM, collect.UP_MM))
        self.assertEqual(a.step, collect.STEP_MM)
        self.c["clear"], self.c["up"] = 15.0, 2.0              # what check --save stores
        self.assertEqual(collect.press_heights(a, self.c, self.arm), (15.0, 2.0))
        self.assertEqual(collect.press_heights(collect.parser().parse_args(PRESS + ["--clear", "9", "--up", "0.5"]),
                                               self.c, self.arm), (9.0, 0.5))
        for bad in (["--clear", "2.5", "--up", "1"], ["--clear", "500"], ["--up", "-1"], ["--step", "0.03"],
                    ["--step", "3"]):
            with self.assertRaises(SystemExit):
                collect.press_heights(collect.parser().parse_args(PRESS + bad), self.c, self.arm)

    def test_geometry_reports_resolution_room_and_base_turn(self):
        g = collect.geometry(self.c, self.arm, 0.24, 12.0)
        self.assertEqual(g["busiest"], "wrist")                 # it turns back what the shoulder and elbow turn
        self.assertAlmostEqual(g["tilt_deg"], 0.0)              # a straight lift turns nothing
        self.assertAlmostEqual(g["rise"], 8.0, places=6)
        self.assertAlmostEqual(g["slant_deg"], 0.0, places=4)
        self.assertAlmostEqual(g["step_mm"], 0.24)
        self.assertAlmostEqual(g["base_span"], np.degrees(collect.WIN_W / REACH))
        self.assertAlmostEqual(g["base_need"], np.degrees(collect.WIN_W / collect.R_GUESS_MM))
        self.assertFalse(g["measured"])
        self.assertEqual(g["hover"], collect.HOVER_MM)

    def test_fit_surface_finds_corners_and_bumps(self):
        pts = [dict(name=n, u=u, v=v, surface=2.0 + 1.0 * u - 0.5 * v) for n, u, v in collect.POINTS]
        corners, resid = collect.fit_surface(pts)
        np.testing.assert_allclose(corners, [2.0, 3.0, 1.5, 2.5])
        self.assertLess(max(abs(x) for x in resid.values()), 1e-9)
        pts[-1]["surface"] += 2.0                              # a bump in the middle
        corners, resid = collect.fit_surface(pts)
        self.assertAlmostEqual(resid["centre"], 1.6)
        self.assertIsNone(collect.fit_surface(pts[:2])[0])

    def test_scale_from_gap(self):
        self.assertEqual(collect.scale_from_gap(None, 12.0, 0.0, 8.0), 1.0)
        self.assertEqual(collect.scale_from_gap(13.0, 12.0, 0.0, 8.0), 1.0)           # within 15%
        self.assertAlmostEqual(collect.scale_from_gap(35.0, 12.0, 2.0, 8.0), 3.5)     # surface 2 planned mm up
        self.assertEqual(collect.scale_from_gap(35.0, 12.0, 11.0, 8.0), 1.0)          # too little left to measure
        self.assertEqual(collect.scale_from_gap(340.0, 12.0, 2.0, 8.0), 1.0)          # a typo: one lift 272 mm

    def test_my_arms_geometry_gives_the_x_y_z_its_firmware_reports(self):
        for q, xyz in MY_POSES:
            np.testing.assert_allclose(collect.gripper_xyz(q), xyz, atol=1e-4)

    def test_straight_up_raises_the_gripper_without_turning_it(self):
        for q, _ in MY_POSES:
            for height in (0.24, 8.0, 30.0):
                d = collect.straight_up(np.array(q + [1.6]), height)
                m = collect.lift_motion(np.array(q + [1.6]), d)
                self.assertAlmostEqual(m["up"], height, places=6)
                self.assertAlmostEqual(m["out"], 0.0, places=6)
                self.assertEqual((d[0], d[4], d[5]), (0.0, 0.0, 0.0))   # base, roll and hand stay still
                self.assertAlmostEqual(m["turn"], 0.0, places=9)
        lift = collect.vertical_lift(MORNING)                  # one vector for the window, worked out in its middle
        for q in MORNING:
            m = collect.lift_motion(q, lift)
            self.assertLess(abs(m["out"]), 0.3)                # straight up at every corner, within 0.3 mm in 8
            self.assertTrue(7.0 < m["up"] < 9.0)

    def test_my_lifts_were_not_straight_up(self):
        e0 = np.array(EVENING[0])
        raw = np.radians([0.9, -4.4, -1.8, -1.0, -1.4, 0])     # taught on 11 Dec: the gripper turns 7.2 degrees
        self.assertAlmostEqual(collect.lift_tilt(raw)[0], 7.2, places=6)
        self.assertEqual(collect.lift_tilt(raw)[1], "gripper's angle")
        self.assertGreater(collect.lift_motion(e0, raw)["up"], 30.0)            # and was 4 times the 8 mm I took it as
        evening = [0.0, -0.047553405, 0.012271846, 0.035281559, 0.0, 0.0]        # at 17:30, the wrist already held level
        self.assertIn("8.3 mm up, 3.7 mm in toward the base", collect.lift_words(np.mean(EVENING, axis=0), evening))

    def test_corner_problem(self):
        self.assertIsNone(collect.corner_problem(self.c["touch"], None))
        narrow = copy.deepcopy(self.c["touch"])
        narrow[2][0] = narrow[3][0] = narrow[0][0] + 0.003     # my teach: E6 and E4 turned 0.2 degrees, not 3
        self.assertIn("differ by only 0.2 degrees at the base", collect.corner_problem(narrow, None))
        spots = [[REACH, 0, 100], [REACH + 4, 0, 100], [REACH, 14, 100], [REACH + 4, 14, 100]]
        self.assertIn("E0 to E2 at 4.0 mm (window 28)", collect.corner_problem(self.c["touch"], spots))
        right = [[REACH, 0, 100], [REACH + 28, 0, 100], [REACH, 14, 100], [REACH + 28, 14, 100]]
        self.assertIsNone(collect.corner_problem(self.c["touch"], right))
        mine = [[REACH, 0, 100], [REACH + 22.6, 0, 100], [REACH, 9.1, 100], [REACH + 22.6, 9.1, 100]]   # my teach, 11 Dec
        self.assertIsNone(collect.corner_problem(self.c["touch"], mine))
        sideways = [[REACH, 0, 100], [REACH, 28, 100], [REACH + 14, 0, 100], [REACH + 14, 28, 100]]
        self.assertIn("but it moves 1 mm: E2 is 28 mm along the jaw from E0",
                      collect.corner_problem(self.c["touch"], sideways))
        for order in ([0, 3, 2, 1], [0, 1, 3, 2], [1, 0, 2, 3]):                   # E2 with E4, E6 with E4, E0 with E2
            crossed = [right[i] for i in order]
            self.assertIn("do not run round the window but cross over it", collect.corner_problem(self.c["touch"], crossed))

    def test_which_way_round_is_never_judged(self):
        """Only I can see which way round the window is, so every mirror and turn of it passes."""
        right = [[REACH, 0, 100], [REACH + 28, 0, 100], [REACH, 14, 100], [REACH + 28, 14, 100]]
        for order in ([2, 3, 0, 1], [1, 0, 3, 2], [3, 2, 1, 0]):                   # across, along, and turned round
            self.assertIsNone(collect.corner_problem([self.c["touch"][i] for i in order], [right[i] for i in order]))
        spots = [xyz for _, xyz in MY_POSES]
        self.assertIsNone(collect.corner_problem(EVENING, spots[:4]))              # both of my teaches on 11 Dec
        self.assertIsNone(collect.corner_problem(MORNING, spots[4:]))
        self.assertFalse(hasattr(collect, "ACROSS"))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            collect.parser().parse_args(["adjust", "--mirror"])


class Motion(unittest.TestCase):
    def setUp(self):
        self.c, self.arm = synthetic_config(), FakeArm()
        p = mock.patch.object(collect.time, "sleep", lambda s: None)
        p.start()
        self.addCleanup(p.stop)

    def test_glide_moves_every_joint_together(self):
        target = np.array(self.c["touch"][0])
        collect.glide(self.arm, target, seconds=3.0, steps=30)
        sends = [m for m in self.arm.moves if m[0] == "send"]
        self.assertEqual(len(sends), 30)
        for k, (_, q, spd) in enumerate(sends, 1):
            np.testing.assert_allclose(q, HOME + (target - HOME) * k / 30, atol=1e-9)
            self.assertTrue(40 <= spd <= 1500)
        self.assertEqual(self.arm.moves[-1][0], "goto")        # settles at the end
        np.testing.assert_allclose(self.arm.q, target)

    def test_glide_without_settle_sends_no_goto(self):
        collect.glide(self.arm, self.c["touch"][0], seconds=1.0, steps=5, settle=False)
        self.assertEqual([m[0] for m in self.arm.moves], ["send"] * 5)

    def test_approach_comes_down_from_above(self):
        wait = collect.touch_pose(self.c, 0, 0) + collect.mm(self.c, 12.0)
        with contextlib.redirect_stdout(io.StringIO()):
            collect.approach(self.arm, self.c, wait)
        h = [where(self.c, q)[2] for kind, q, _ in self.arm.moves]
        self.assertAlmostEqual(h[39], 12.0 + collect.HOVER_MM)   # the first glide ends at the hover
        self.assertAlmostEqual(max(h[39:]), 12.0 + collect.HOVER_MM)            # the power-up pose is off the rig
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(h[40:], h[41:])))   # from there it only goes down
        np.testing.assert_allclose(self.arm.q, wait)

    def test_approach_hover_is_capped_by_a_joint_limit(self):
        for t in self.c["touch"]:
            t[1] = -1.45                                       # shoulder close to its limit
        wait = collect.touch_pose(self.c, 0, 0) + collect.mm(self.c, 4.0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            collect.approach(self.arm, self.c, wait)
        self.assertLess(max(where(self.c, q)[2] for kind, q, _ in self.arm.moves), 4.0 + collect.HOVER_MM)
        self.assertGreaterEqual(min(q[1] for _, q, _ in self.arm.moves), collect.Arm.LO[1] + collect.MARGIN - 1e-9)
        self.assertIn("near its limit", out.getvalue())
        np.testing.assert_allclose(self.arm.q, wait)

    def test_park_rises_before_moving_across(self):
        self.arm.q = collect.touch_pose(self.c, 1, 1) - collect.mm(self.c, 0.5)      # stopped mid-press over E4
        collect.park(self.arm, self.c, 12.0)
        uvh = [where(self.c, q) for kind, q, _ in self.arm.moves]
        for u, v, h in uvh[:8]:                                # the first glide: up along the lift and nothing else
            self.assertAlmostEqual(u, 1.0)
            self.assertAlmostEqual(v, 1.0)
        self.assertAlmostEqual(uvh[7][2], 11.5)
        np.testing.assert_allclose(where(self.c, self.arm.q), [0.0, 0.0, collect.PARK_MM], atol=1e-9)


class Press(unittest.TestCase):
    def test_stops_when_something_touches_on_the_way_across(self):
        b = Bench(surface=lambda u, v: 13.0 if u > 0.6 else 0.0)              # the third grid point is at u = 0.625
        with self.assertRaises(SystemExit) as stop:
            b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertIn("Stopped: the load cell felt", str(stop.exception))
        self.assertIn("on the way across to u=0.62", str(stop.exception))
        self.assertEqual(len(b.step_heights()), 2)             # the two presses before it, none after
        self.assertEqual(sum(f > collect.F_GUARD for u, v, h, f in b.rig.trace if u > 0.6), 2)   # felt, then standing still
        self.assertTrue(b.arm.closed)

    def test_comes_down_to_each_press_a_mm_at_a_time(self):
        b = Bench()
        b.run(*PRESS, "--clear", "42", "--up", "3")
        hs = [b.rig.real(q)[2] for kind, q, x in b.arm.moves                  # the sends, and the drop's nudged last
              if (kind == "send" or (kind == "goto" and x == 0.3)) and b.rig.real(q)[3]]   # steps
        drops = [h0 - h1 for h0, h1 in zip(hs, hs[1:]) if h1 < h0 - 1e-9 and h0 <= 42.0 + 1e-9]   # below the waiting pose
        self.assertEqual(len(drops), 3 * 39)                   # 39 mm down to each of three presses
        self.assertLessEqual(max(drops), collect.DROP_MM + 1e-9)   # 5 mm jumps bounced stiff servos onto the dummy
        for s in b.step_heights():
            self.assertAlmostEqual(s[0], 2.76)                 # the steps still begin at --up

    def test_a_pad_higher_than_the_corners_is_felt_on_the_way_down(self):
        b = Bench(surface=lambda u, v: 2.5, stiffness=2.0)     # the pad really sits 2.5 mm above the corners
        out = b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertEqual(out.count("(felt the pad on the way down, 2 to 3 mm up)"), 3)
        self.assertIn("3 of 3 presses felt the pad on the way down, up to 3 mm above the taught touch", out)
        self.assertGreaterEqual(b.lowest(), 2.5 - collect.DROP_MM)          # never pushed in more than one drop step
        for s in b.step_heights(real=True):                    # each press starts above the pad ...
            self.assertGreater(s[0], 2.5)
        firsts = {}
        for r in b.log.rows:                                   # ... and records it coming on
            if r["step"] > 0:
                firsts.setdefault(r["press"], r["force_n"])
        self.assertEqual(len(firsts), 3)
        self.assertTrue(all(f < 0.5 for f in firsts.values()), firsts)

    def test_the_drop_catches_up_on_its_first_watched_step(self):
        """
        Told where to go and left alone, my arm stopped up to 11 mm above a press's start on 12 Dec (gain 48), and the
        first press step's nudge made all of that up in one lurch that hit the pad. The drop's watched steps are
        nudged until the encoders agree, so the catch-up comes at the first of them, well above the pad.
        """
        b = Bench(lag=2.5, shake=(0.15, 2.0))                  # 2.5 mm behind; a jump over 2 mm jolts the next reading
        out = b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertEqual([r["step"] for r in b.log.rows if r["step"] > 0], [5, 5, 5])   # 0.76 to 0.04 mm up is air
        lurches = []                                           # down by more than 2 mm at once, below the waiting pose
        for p, q in zip(b.arm.path, b.arm.path[1:]):
            (_, _, h0, over0), (_, _, h1, over1) = b.rig.real(p), b.rig.real(q)
            if over0 and over1 and h0 - h1 > 2.0 and h1 < 12.0 - 1e-6:
                lurches.append(h1)
        np.testing.assert_allclose(lurches, [6.0] * 3)         # each at the first watched step, 5 mm above the start
        self.assertIn("The load cell jumped 3 times while the arm moved, up to 0.15 N", out)   # read there, gone a
        self.assertNotIn("the load cell read up to", out)      # moment later, and nothing at the starts
        self.assertNotIn("felt the pad", out)

    def test_a_pad_above_the_start_is_felt_on_the_way_down_though_the_arm_trails(self):
        b = Bench(lag=2.5, surface=lambda u, v: 1.8, stiffness=1.0)   # 0.8 mm above the start, and the arm 2.5 mm
        out = b.run(*PRESS, "--clear", "12", "--up", "1")            # behind on the sends of the drop
        self.assertEqual(out.count("(felt the pad on the way down, 1 to 2 mm up)"), 3)
        self.assertIn("3 of 3 presses felt the pad on the way down, up to 2 mm above the taught touch", out)
        self.assertIn("The surface sits higher than the corners say. Run check and save before the next run.", out)
        self.assertNotIn("felt the pad at its start", out)
        for s in b.step_heights(real=True):                    # each press starts above the pad ...
            self.assertAlmostEqual(s[0], 2.76)
        firsts = {}
        for r in b.log.rows:                                   # ... and records it coming on
            if r["step"] > 0:
                firsts.setdefault(r["press"], r["force_n"])
        self.assertEqual(len(firsts), 3)
        self.assertTrue(all(f < 0.3 for f in firsts.values()), firsts)

    def test_a_touch_at_the_start_is_lifted_off_with_nudged_moves(self):
        """
        Rising by plain sends at u=0.38 v=0.8 on 12 Dec, my arm's shoulder stayed put while the wrist followed, and the
        pad pressed harder. Each rise after a touch at the start is a goto nudged until the encoders agree, for as long
        as the start still feels the pad, and the press begins where it no longer does.
        """
        b = Bench(surface=lambda u, v: 3.4, stiffness=1.0)    # 2.4 mm above the start
        real = collect.watch_down

        def blind(arm, dev, c, t, top, bottom, zero):          # a drop whose readings all came too soon to feel it
            return real(arm, argparse.Namespace(load_raw=lambda: zero), c, t, top, bottom, zero)

        with mock.patch.object(collect, "watch_down", blind):
            out = b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertEqual(out.count("(felt the pad at its start, 1 mm up at 2.40 N and 3 mm up at 0.40 N, once the arm "
                                   "stood still there, and pressed from 5 mm up)"), 3)
        self.assertIn("3 of 3 presses felt the pad only once the arm stood still at their start, as high as 3 mm above "
                      "the taught touch, and pressed from higher up instead.", out)
        rises = [(round(where(b.c, q)[2], 6), fix) for q, s, fix, learn in b.arm.gotos if s == 0.5 and not learn]
        self.assertEqual(rises, [(3.0, 3), (5.0, 3)] * 3)
        moves = b.arm.moves
        first = [k for k, m in enumerate(moves) if m[0] == "goto" and m[2] == 0.15
                 and not (moves[k - 1][0] == "goto" and moves[k - 1][2] == 0.15)]
        for k in first:                                        # the drop's last step and two rises, no plain sends
            self.assertEqual([(m[0], m[2]) for m in moves[k - 3:k]], [("goto", 0.3), ("goto", 0.5), ("goto", 0.5)])
        for s in b.step_heights(real=True):                    # and the press begins from 5 mm up
            self.assertAlmostEqual(s[0], 4.76)

    def test_a_press_that_starts_higher_still_reaches_the_force_limit(self):
        """
        In dryrun13 (12 Dec) two presses felt the pad on the way down, started 4 and 9 mm higher, and ran out of steps
        at 0.54 N and 0.14 N. A press that starts higher gets the steps to come down as deep as one from --up, no deeper.
        """
        b = Bench(surface=lambda u, v: 2.5, stiffness=0.5)     # felt 2 mm up on the way down, so pressed from 4 mm up
        out = b.run(*PRESS, "--clear", "12", "--up", "1", "--max-steps", "10")
        self.assertEqual(out.count("(felt the pad on the way down, 2 to 3 mm up)"), 3)
        for s in b.step_heights():
            self.assertAlmostEqual(s[0], 3.76)
            self.assertGreater(len(s), 10)                     # more than --max-steps
        peaks = {}
        for r in b.log.rows:
            peaks[r["press"]] = max(peaks.get(r["press"], 0.0), r["force_n"])
        self.assertEqual(len(peaks), 3)
        self.assertTrue(all(p > 0.8 for p in peaks.values()), peaks)   # every press reached the 1 N limit
        soft = Bench(surface=lambda u, v: 2.5, stiffness=0.05)  # one that never gets there stops no deeper than a
        soft.run(*PRESS, "--clear", "12", "--up", "1", "--max-steps", "10")   # press from --up would
        for s in soft.step_heights():
            self.assertAlmostEqual(s[0], 3.76)
            self.assertGreaterEqual(min(s), 1.0 - 10 * 0.24 - 1e-9)
            self.assertLess(min(s), 1.0 - 9 * 0.24)

    def test_waits_at_clear_and_starts_at_up(self):
        b = Bench()
        b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertIn("waiting 12 mm above the probe", b.out)
        self.assertIn("steps down 0.24 mm at a time", b.out)
        self.assertIn("the last 6 mm of each drop step down in moves nudged until the encoders agree, reading the load "
                      "cell after each", b.out)
        self.assertNotIn("felt the pad", b.out)                # the pad is where the corners say
        moves = b.arm.moves
        first = [k for k, m in enumerate(moves) if m[0] == "goto" and m[2] == 0.15
                 and not (moves[k - 1][0] == "goto" and moves[k - 1][2] == 0.15)]
        self.assertEqual(len(first), 3)
        for k in first:                                        # sends down to 7 mm up, then nudged steps down to
            self.assertEqual(moves[k - 7][0], "send")          # 1 mm up, then the steps begin with the arm unmoved
            self.assertAlmostEqual(where(b.c, moves[k - 7][1])[2], 7.0)
            self.assertEqual([(m[0], m[2]) for m in moves[k - 6:k]], [("goto", 0.3)] * 6)
            np.testing.assert_allclose([where(b.c, m[1])[2] for m in moves[k - 6:k]], [6, 5, 4, 3, 2, 1], atol=1e-9)
        self.assertEqual({fix for q, s, fix, learn in b.arm.gotos if s == 0.3}, {3})
        quiet = [(h, f) for u, v, h, f in b.rig.trace if h > 1.0 + collect.WATCH_MM + 0.5]   # above the watched drop
        self.assertTrue(all(f == 0.0 for h, f in quiet))       # nothing touched in the air
        self.assertGreaterEqual(sum(abs(h - 12.0) < 1e-6 for h, f in quiet), 21)   # 5 zero readings, 2 frames a press
        self.assertAlmostEqual(min(h for h, f in quiet), 12.0)                     # never below the waiting height
        for s in b.step_heights():
            np.testing.assert_allclose(np.diff(s), -0.24, atol=1e-9)
            self.assertAlmostEqual(s[0], 0.76)
        np.testing.assert_allclose(where(b.c, b.arm.q), [0.0, 0.0, collect.PARK_MM], atol=1e-9)
        self.assertTrue(b.arm.closed)

    def test_steps_do_not_grow_with_clear(self):
        b1, b2 = Bench(), Bench()
        b1.run(*PRESS, "--clear", "12", "--up", "1")
        b2.run(*PRESS, "--clear", "20", "--up", "1")
        np.testing.assert_allclose(b1.step_heights(), b2.step_heights())
        self.assertAlmostEqual(min(h for u, v, h, f in b2.rig.trace if h > 15), 20.0)   # waits 20 mm up

    def test_steps_stay_the_same_size_whatever_height_pose_5_was_taught_at(self):
        tall = synthetic_config()
        tall["lift"] = (3.5 * np.array(tall["lift"])).tolist()
        tall["lift_mm"] = 28.0                                 # a lift taught 28 mm up, and measured
        b1, b2 = Bench(), Bench(c=tall)
        b1.run(*PRESS, "--clear", "12", "--up", "1")
        b2.run(*PRESS, "--clear", "12", "--up", "1")
        np.testing.assert_allclose(b1.step_heights(real=True), b2.step_heights(real=True), atol=1e-9)
        for s in b2.step_heights(real=True):
            np.testing.assert_allclose(np.diff(s), -0.24, atol=1e-9)

    def test_stops_at_the_force_limit_and_logs_contact_only(self):
        dummy = Bench(stiffness=10.0)
        dummy.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertEqual(len([r for r in dummy.log.rows if r["step"] == 0]), 6)
        loaded = [r for r in dummy.log.rows if r["step"] > 0]
        self.assertTrue(loaded and all(r["force_n"] > collect.F_TOUCH for r in loaded))
        self.assertTrue(all(len(s) <= 7 for s in dummy.step_heights()))       # 1 mm of air, then one or two hard steps
        gel = Bench(stiffness=0.5)
        gel.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertTrue(all(len(s) > 7 for s in gel.step_heights()))
        self.assertLess(max(r["force_n"] for r in gel.log.rows), 1.0)

    def test_jolts_do_not_stop_a_press_run(self):
        b = Bench(jolt=lambda n: 0.4 if n % 11 == 0 else 0.0)
        out = b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertEqual(len(b.step_heights()), 3)
        self.assertIn("The load cell jumped", out)

    def test_ctrl_c_rises_before_anything_else(self):
        b = Bench(stiffness=0.5, interrupt_at=10)              # the tenth frame is step 8 of the first press, in contact
        with self.assertRaises(KeyboardInterrupt):
            b.run(*PRESS, "--clear", "12", "--up", "1")
        moves = b.arm.moves
        i = max(k for k, m in enumerate(moves) if m[0] == "goto" and m[2] == 0.15)
        u0, v0, h0 = where(b.c, moves[i][1])
        self.assertLess(h0, 0.0)
        for kind, q, _ in moves[i + 1:i + 9]:                  # straight up along the lift, 8 steps
            u, v, h = where(b.c, q)
            self.assertEqual(kind, "send")
            self.assertAlmostEqual(u, u0)
            self.assertAlmostEqual(v, v0)
            self.assertGreater(h, h0)
            h0 = h
        self.assertAlmostEqual(h0, where(b.c, moves[i][1])[2] + 12.0)
        np.testing.assert_allclose(where(b.c, b.arm.q), [0.0, 0.0, collect.PARK_MM], atol=1e-9)
        self.assertTrue(b.arm.closed)


class Check(unittest.TestCase):
    def test_flat_dummy_needs_no_change(self):
        b = Bench()                                            # Enter to every question
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("E0: 0.00 N at the waiting pose, surface 0.1 mm below the taught touch", out)
        self.assertIn("1. Nothing to change", out)
        self.assertIn("within 0.3 mm of the surface", out)
        self.assertIn("Ready: python collect.py press", out)
        self.assertNotIn("Save the corrected", " ".join(b.asked))
        self.assertTrue(b.notes[0][2].startswith("check: clear 12 up 1 step 0.24, lift 8 mm, base span 3.0 deg, "
                                                 "surface vs taught touch E0 -0.1 E2 -0.1"))
        self.assertIsNone(b.saved)

    def test_never_goes_far_into_the_surface_while_searching(self):
        b = Bench(surface=lambda u, v: 6.0, stiffness=0.4)    # the corners taught 6 mm low, a soft arm
        b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertLessEqual(max(f for u, v, h, f in b.rig.trace), 1.0 + 0.4 * 0.24 + 1e-9)

    def test_corners_taught_too_low_are_moved_onto_the_surface(self):
        b = Bench(surface=lambda u, v: 6.0, answers={"Save the corrected": "y"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("surface 5.9 mm above the taught touch", out)
        self.assertIn("The surface is not where the corners were taught: it is 5.9 mm above the taught touch at E0, "
                      "5.9 mm above at E2, 5.9 mm above at E6, 5.9 mm above at E4. A press starting 1.0 mm above the "
                      "taught touch begins inside the surface at E0, E2, E6, E4.", out)
        self.assertIn("corners moved onto the surface", out)
        self.assertEqual(b.saved["touch_taught"], b.c["touch"])
        for t, (u, v) in zip(b.saved["touch"], ((0, 0), (1, 0), (0, 1), (1, 1))):
            np.testing.assert_allclose(where(b.c, t), [u, v, 5.88], atol=1e-9)
        out = b.again(*CHECK, "--clear", "12", "--up", "1")   # the corners now sit on the surface
        self.assertIn("1. Nothing to change", out)
        b.arm.moves, b.rig.trace = [], []                     # look at the press run only
        b.run(*PRESS, "--clear", "12", "--up", "1")
        for s in b.step_heights(real=True):                    # presses now start 1 mm above the real surface
            self.assertAlmostEqual(s[0], 6.0 + 1.0 - 0.24 - 0.12, delta=0.13)

    def test_uneven_surface_corrects_each_corner(self):
        b = Bench(surface=lambda u, v: 1.5 * u, answers={"Save the corrected": "y"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("1.6 mm above at E2", out)
        self.assertIn("1.6 mm above at E4", out)
        out = b.again(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("1. Nothing to change", out)

    def test_a_bump_in_the_middle_means_not_flat(self):
        b = Bench(surface=lambda u, v: 1.5 if abs(u - 0.5) < 0.2 and abs(v - 0.5) < 0.2 else 0.0)
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("The surface is not flat: centre is +1.3 mm off the best fit", out)
        self.assertNotIn("not where the corners were taught", out)

    def test_my_rig_today(self):
        """
        My check on 10 Dec: the taught lift really about 28 mm up but taken as 8, the surface 8 mm above the taught
        corners, and E6 and E4 taught almost on top of E0 and E2, so I saw the probe meet the pad there.
        """
        truth = synthetic_config()
        c = copy.deepcopy(truth)
        for i in (2, 3):                                       # E6 and E4 taught with the base turned 0.2 degrees, not 3
            c["touch"][i] = (np.array(c["touch"][i - 2]) + np.array([0.003, 0, 0, 0, 0, 0])).tolist()
        b = Bench(c=c, truth=truth, surface=lambda u, v: 8.0, scale=3.5, stiffness=0.4,
                  answers={"gap between the pad": "34", "E6: where did": "e0", "E4: where did": "e2"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("1. The probe met the pad in the wrong place: E6 at E0, E4 at E2. The four taught corners differ "
                      "by only 0.2 degrees at the base", out)
        self.assertIn("Re-teach the corners with 'python collect.py teach', finding each one by the lead beside it", out)
        self.assertIn("one lift is about 28 mm, not 8", out)
        self.assertIn("not where the corners were taught", out)                # heights still corrected where they are
        self.assertIn("Next: python collect.py teach --arm auto, then", out)
        self.assertIn("Save the corrected", " ".join(b.asked))                # Enter there means yes
        self.assertAlmostEqual(b.saved["lift_mm"], 28.0, delta=1.5)
        self.assertNotEqual(b.saved["touch"], c["touch"])                      # never the lift height without the corners

    def test_my_rig_after_re_teaching_the_corners(self):
        """The same rig once the corners span the window: the gap scales the run, and saving fixes both."""
        b = Bench(surface=lambda u, v: 8.0, scale=3.5, stiffness=0.4,
                  answers={"gap between the pad": "34", "Save the corrected": "y"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("The 34 mm gap at E0 means one lift is about 28 mm, not 8", out)
        self.assertIn("8.0 mm above the taught touch at E0", out)
        self.assertAlmostEqual(b.saved["lift_mm"], 28.0, delta=1.0)
        b.answers = {"Save the corrected": "y"}                # no gap this time: the scale is known now
        for _ in range(3):                                     # in real mm now, each run corrects what is left
            out = b.again(*CHECK, "--clear", "12", "--up", "1")
            if "1. Nothing to change" in out:
                break
        self.assertIn("1. Nothing to change", out)
        b.arm.moves, b.rig.trace = [], []                     # look at the press run only
        b.run(*PRESS, "--clear", "12", "--up", "1")
        for s in b.step_heights(real=True):                    # real mm now: 0.24 mm steps from 1 mm above the surface
            np.testing.assert_allclose(np.diff(s), -0.24, atol=0.01)
            self.assertAlmostEqual(s[0], 8.0 + 1.0 - 0.24, delta=0.6)
        waits = [h for u, v, h, f in b.rig.trace if h > 15]
        self.assertAlmostEqual(min(waits), 8.0 + 12.0, delta=0.6)

    def test_an_impossible_gap_is_ignored(self):
        b = Bench(answers={"gap between the pad": "340"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("The 340 mm gap at E0 would make one lift 224 mm, which can't be right, so I ignored it", out)
        self.assertIsNone(b.saved)

    def test_a_steady_offset_is_not_called_contact(self):
        b = Bench(offset=0.3)                                  # a cable leaning on the cradle once the arm is over it
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("E0: 0.30 N at the waiting pose, surface 0.1 mm below the taught touch", out)
        self.assertIn("That is an offset", out)
        self.assertNotIn("raise --clear", out)
        self.assertIn("Next: python collect.py check", out)

    def test_the_arm_stops_when_the_pad_meets_something_on_the_way_down(self):
        b = Bench(surface=lambda u, v: 13.0)                   # the surface is above the waiting pose
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("Stopped: the load cell felt", out)
        self.assertIn("on the way down to the waiting pose over E0", out)
        self.assertIn("felt 10.00 N on the way down to the waiting pose over E0, and still 10.00 N with the arm standing "
                      "still", out)
        self.assertIn("With the arm lifted clear the load cell is back to 0.00 N, so something the arm carries", out)
        self.assertIn("--clear 32", out)
        self.assertEqual(sum(f > collect.F_GUARD for u, v, h, f in b.rig.trace), 2)   # stopped at the first touch
        self.assertTrue(b.notes[0][2].startswith("check stopped:"))
        self.assertGreater(where(b.c, b.arm.q)[2], 12.0)                       # and lifted away again

    def test_the_arm_stops_when_something_touches_on_the_way_across(self):
        b = Bench(surface=lambda u, v: 13.0 if u > 0.6 else 0.0)              # something tall at the E2 end
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("on the way across to the waiting pose over E2", out)
        self.assertEqual(sum(f > collect.F_GUARD for u, v, h, f in b.rig.trace if u > 0.6), 2)   # stopped at the first

    def test_load_cell_jolts_neither_stop_the_arm_nor_pass_for_the_surface(self):
        clean = Bench()
        clean.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        b = Bench(jolt=lambda n: 0.4 if n % 7 == 0 else 0.0)  # every 7th reading jumps 0.4 N, moving or not
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertNotIn("Stopped", out)
        self.assertIn("1. Nothing to change", out)
        self.assertIn("load cell noise 0.0 mN, contact threshold 20 mN; 1 of 10 readings with the arm standing still "
                      "jumped, by up to 0.40 N", out)                  # the 7th, before the arm moves
        self.assertRegex(out, r"The load cell jumped \d+ times while the arm moved, up to 0.4\d N, and read normally again")
        for line in ("E0: 0.00 N at the waiting pose, surface 0.1 mm below the taught touch",
                     "centre: 0.00 N at the waiting pose, surface 0.1 mm below the taught touch"):
            self.assertIn(line, clean.out)
            self.assertIn(line, out)
        self.assertIn("load cell jolts passed (up to 0.4", b.notes[0][2])

    def test_a_stop_says_whether_the_load_cell_came_back_once_lifted(self):
        b = Bench(surface=lambda u, v: 13.0, offset=0.3)       # the pad meets the probe, and a cable leans on the cradle
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("With the arm lifted well clear the load cell still reads 0.30 N above its zero", out)
        self.assertIn("0.30 N once lifted clear", b.notes[0][2])

    def test_touches_the_probe_on_the_smooth_way_down_and_again_in_press_steps(self):
        b = Bench(surface=lambda u, v: 6.5, stiffness=0.4, stick=(0.05, 1.2))   # the pad sticks until 1.2 mm up
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        touching = [f > collect.F_TOUCH for u, v, h, f in b.rig.trace]
        self.assertEqual(sum(1 for was, now in zip([False] + touching, touching) if now and not was), 10)  # comes free
        self.assertIn("E0: 0.00 N at the waiting pose, surface 6.6 mm above the taught touch", out)
        downs = [m for m in b.arm.moves if m[0] == "send"]
        self.assertGreater(len(downs), 20)                     # the way down is one run of small sends, no stops

    def test_an_arm_behind_on_the_way_down_is_not_taken_for_the_surface(self):
        """
        My check at 21:33 on 11 Dec at gain 48: coming down without stopping, the arm was 1.7 to 2.9 mm above where it
        was told to be when the probe first touched at E0, E6 and E4, and check took where it was told for the
        surface. It saved those corners that much too low, and every press of the dry run after it touched at its
        first step.
        """
        b = Bench(lag=2.5, answers={"Save the corrected": "y"})   # taught on the surface, 2.5 mm behind on a smooth move
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("E0: 0.00 N at the waiting pose, surface 0.1 mm below the taught touch (on the way down the arm "
                      "was 2.5 mm above where it was told at the first touch)", out)
        self.assertIn("1. Nothing to change", out)
        self.assertIsNone(b.saved)
        b.arm.moves, b.rig.trace = [], []
        b.run(*PRESS, "--clear", "12", "--up", "1")
        for s in b.step_heights(real=True):                    # each press steps down from 1 mm above the surface
            self.assertAlmostEqual(s[0], 1.0 - 0.24, delta=0.2)

    def test_a_first_press_step_that_touches_goes_up_further(self):
        b = Bench(lag=2.5)                                     # 2.5 mm behind on the way down, and the encoders miss it,
        b.arm.read = lambda: b.arm.q - b.arm.sag               # so going back up 2 mm from them leaves the pad touching
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("E0: 0.00 N at the waiting pose, surface 0.1 mm below the taught touch,", out)
        self.assertIn("1. Nothing to change", out)

    def test_a_sag_the_encoders_see_is_held_up(self):
        b = Bench(sag=25.0)                                    # taught at the surface, sags 25 mm with the motors on
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertNotIn("Stopped", out)
        self.assertIn("E0: 0.00 N at the waiting pose, surface 0.1 mm above the taught touch", out)
        self.assertIn("1. Nothing to change", out)
        self.assertTrue(all(f == 0.0 for u, v, h, f in b.rig.trace if h > 2.0))       # never low in the air
        b.arm.moves, b.rig.trace = [], []
        b.run(*PRESS, "--clear", "12", "--up", "1")
        quiet = [h for u, v, h, f in b.rig.trace if h > 1.0 + collect.WATCH_MM + 0.5]   # above the watched drop
        count_mm = 2.5 * collect.Arm.COUNT / np.abs(collect.mm(b.c, 1.0)[:5]).max()   # what goto corrects down to
        self.assertAlmostEqual(min(quiet), 12.0, delta=count_mm)   # it really waits 12 mm up, not 25 mm lower
        self.assertEqual(len(b.step_heights()), 3)
        self.assertTrue(all(len(s) <= 7 for s in b.step_heights()))   # each press meets the surface after 1 mm

    def test_glide_starts_from_where_the_arm_was_told_to_be(self):
        c = synthetic_config()
        up = collect.touch_pose(c, 0, 0)
        for drop in (6.0, 25.0):                               # its weight holds it that far down, as the encoders see
            arm = FakeArm(sag=collect.mm(c, drop))
            with mock.patch.object(collect.time, "sleep", lambda s: None):
                collect.glide(arm, up, steps=4)
                np.testing.assert_allclose(arm.bias, collect.mm(c, drop), atol=2 * arm.COUNT)    # learned at the end
                np.testing.assert_allclose(arm.actual(), up, atol=2 * arm.COUNT)
                collect.glide(arm, up + collect.mm(c, 4.0), steps=4, settle=False)
                np.testing.assert_allclose(arm.moves[-4][1], up + collect.mm(c, 1.0))   # from where it was told, not below
                np.testing.assert_allclose(arm.actual(), up + collect.mm(c, 4.0), atol=2 * arm.COUNT)   # and it gets there
        held = FakeArm(sag=-collect.mm(c, 6.0))               # held 6 mm up, as by the probe: not learned
        with mock.patch.object(collect.time, "sleep", lambda s: None):
            collect.glide(held, up, steps=4)
        self.assertEqual(held.bias.tolist(), [0.0] * 6)
        self.assertGreater(min(collect.gripper_rz(q)[1] for q in held.path[-7:]),          # and never pushed down on
                           collect.gripper_rz(up - collect.mm(c, 6.0))[1] - 1.0)

    def test_a_drop_the_encoders_cannot_see_is_measured_and_allowed_for(self):
        b = Bench(hidden=6.0, answers={"Save the corrected": "y"})             # taught at the surface, 6 mm lower when on
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("surface 5.9 mm above the taught touch,", out)
        self.assertNotIn("on the way down the arm was", out)
        out = b.again(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("1. Nothing to change", out)
        b.arm.moves, b.rig.trace = [], []
        b.run(*PRESS, "--clear", "12", "--up", "1")
        for s in b.step_heights(real=True):                    # told 0.76 mm above the corrected corner, really just above
            self.assertAlmostEqual(s[0] - 6.0, 0.76, delta=0.2)                 # where the pad really is: just above

    def test_the_lift_height_is_never_saved_without_the_corners(self):
        b = Bench(surface=lambda u, v: 0.0 if u < 0.3 else -15.0, answers={"gap between the pad": "30"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("I won't save the lift height on its own", out)
        self.assertNotIn("Save the corrected", " ".join(b.asked))
        self.assertIsNone(b.saved)

    def test_nothing_felt_within_the_search(self):
        b = Bench(surface=lambda u, v: -15.0)
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("Nothing felt over E0, E2, E6, E4, centre down to 10 mm below the taught touch", out)

    def test_my_answers_count(self):
        b = Bench(answers={"drag or slip": "y", "touch the cradle": "p", "come in from above": "n",
                           "clear of the cradle": "n"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("dragged on the way up over E0, E2, E6, E4, centre", out)
        self.assertIn("although the lift goes straight up by the arm's geometry", out)
        self.assertIn("carrier reached the cradle while pressing over E0, E2, E6, E4, centre", out)
        self.assertIn("--fmax", out)
        self.assertIn("first move still came in low", out)
        self.assertIn("on the way across over E0, E2, E6, E4, centre: raise --clear from 12 to 16 mm", out)
        self.assertIn("; cradle touched E0 press; ", b.notes[0][2])
        self.assertIn("; drag E0, E2, E6, E4, centre.", b.notes[0][2])

    def test_cradle_touched_on_the_way_across_means_more_clearance(self):
        b = Bench(answers={"touch the cradle": "a"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("raise --clear from 12 to 16 mm", out)
        self.assertNotIn("while pressing", out)
        self.assertIn("--clear 16", out.splitlines()[-1])

    def test_a_touch_well_above_the_surface_is_not_the_pad(self):
        b = Bench(answers={"E6: did the pad or carrier": "a"})
        out = b.run(*CHECK, "--clear", "20", "--up", "1")
        self.assertIn("although the pad was 20 mm or more above the surface there. That is not the pad's height", out)
        self.assertIn("--clear 20", out.splitlines()[-1])

    def test_cradle_touched_on_the_way_down_means_re_teaching(self):
        b = Bench(answers={"touch the cradle": "d"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("touched the cradle on the way down over E0, E2, E6, E4, centre", out)
        self.assertIn("--clear 12 --up 1", out.splitlines()[-1])

    def test_unclear_answers_are_asked_again(self):
        replies = {"touch the cradle": iter(["y"]), "where did the probe": iter(["x"])}
        b = Bench()
        b.answer = lambda prompt: next(next((r for f, r in replies.items() if f in prompt), iter([])), "")
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("Enter for no, or a, d or p", out)
        self.assertIn("out if it missed the window", out)
        self.assertIn("Nothing to change", out)

    def test_off_centre_is_not_taken_as_missing_the_window(self):
        replies = iter(["off", ""])
        b = Bench()
        b.answer = lambda prompt: next(replies, "") if "centre: where did" in prompt else ""
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("Enter if it met the pad at centre or a few mm off it", out)
        self.assertIn("1. Nothing to change", out)
        b = Bench(answers={"centre: where did": "out"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("centre at outside the window", out)

    def test_check_and_press_use_the_same_gain(self):
        b = Bench()
        out = b.run(*CHECK, "--clear", "12", "--up", "1", "--pgain", "48", "--save")
        self.assertEqual(b.arm.gains, [32, 48, 0])             # raised in stages, back to the firmware's at the end
        self.assertEqual(b.saved["pgain"], 48)
        self.assertIn("--pgain 48", out.splitlines()[-1])
        b.c, b.arm.gains = b.saved, []
        out = b.run(*PRESS, "--clear", "12", "--up", "1")      # no --pgain: the saved one
        self.assertIn("servo gain 48", out)
        self.assertEqual(b.arm.gains, [32, 48, 0])

    def test_naming_the_right_spot_counts_as_right(self):
        b = Bench(answers={"E2: where did": "E2"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("1. Nothing to change", out)

    def test_save_without_changes_keeps_the_heights_only(self):
        b = Bench()
        b.run(*CHECK, "--clear", "14", "--up", "1.5", "--save")
        self.assertEqual((b.saved["clear"], b.saved["up"]), (14.0, 1.5))
        self.assertEqual(b.saved["touch"], b.c["touch"])
        self.assertNotIn("lift_mm", b.saved)
        self.assertNotIn("touch_taught", b.saved)

    def test_saying_no_to_saving_saves_nothing(self):
        b = Bench(surface=lambda u, v: 6.0, answers={"Save the corrected": "n"})
        b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIsNone(b.saved)

    def test_auto_asks_nothing(self):
        b = Bench(surface=lambda u, v: 6.0)
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertEqual(b.asked, [])
        self.assertIn("not where the corners were taught", out)
        self.assertIsNone(b.saved)

    def test_a_soft_surface_needs_more_steps(self):
        out = Bench(stiffness=0.1).run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("about 0.10 N per mm", out)
        self.assertIn("more than --max-steps 40. Use --max-steps 58", out)
        self.assertIn("--max-steps 58", out.splitlines()[-1])

    def test_a_gap_does_not_overrule_the_arms_geometry(self):
        c = dict(synthetic_config(), lift_mm=8.0)              # as teach saves it now
        b = Bench(c=c, answers={"gap between": "20", "Save the corrected": "y"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("would make one lift 13.2 mm, but the arm's geometry makes it 8 mm straight up", out)
        self.assertNotIn("means one lift is about", out)
        self.assertIsNone(b.saved)                             # nothing to save: the corners sit on the surface
        self.assertNotIn("should I straighten the lift", out)  # it is straight already
        self.assertIn("by the arm's geometry one lift moves the gripper 8.0 mm up and 0.0 mm sideways or along the "
                      "jaw: straight up", out)

    def test_a_slanted_lift_is_named_as_the_cause(self):
        c = synthetic_config()
        c["touch"] = [list(q) for q in MORNING]
        c["lift"] = [0.0, -0.047553405, 0.012271846, 0.035281559, 0.0, 0.0]     # what teach saved at 17:30 on 11 Dec
        out = Bench(c=c).run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("1. The lift is 24 degrees off vertical: by the arm's geometry it moves the pad 3.7 mm sideways or "
                      "along the jaw for every 8.3 mm up", out)
        self.assertIn("Next: python collect.py adjust --straight, then", out)

    def test_a_step_under_one_encoder_count_is_only_mentioned(self):
        c = synthetic_config()
        c["lift"] = (0.4 * np.array(c["lift"])).tolist()      # busiest joint 0.021 rad: one count is 0.59 mm, a step 0.24
        out = Bench(c=c).run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("One encoder count of the wrist joint moves the pad about 0.59 mm", out)
        self.assertIn("1. Nothing to change", out)

    def test_a_tilted_lift_is_named_as_the_cause(self):
        c = synthetic_config()
        c["lift"] = [-0.0015, 0.0153, 0.0951, -0.1897, -0.0015, 0.0]     # my third teach: the wrist turned 11 degrees
        out = Bench(c=c).run(*CHECK, "--auto", "--clear", "8", "--up", "1")
        self.assertIn("1. The lift turns the gripper's angle by 5 degrees as it rises", out)
        self.assertIn("Next: python collect.py adjust --straight, then", out)

    def test_grid_rehearses_the_twelve_template_points(self):
        out = Bench().run(*CHECK, "--auto", "--grid")
        self.assertEqual(sum("at the waiting pose" in line for line in out.splitlines()), 12)
        self.assertIn("Nothing to change", out)

    def test_my_own_taught_poses_if_present(self):
        if not os.path.exists("jelly_config.json"):
            self.skipTest("no jelly_config.json here")
        with open("jelly_config.json") as f:
            c = json.load(f)
        if "touch" not in c or "hx_per_n" not in c:
            self.skipTest("jelly_config.json has no taught poses yet")
        out = Bench(c=c).run(*CHECK, "--auto")
        self.assertTrue("Next:" in out or "Ready:" in out, out)


class Adjust(unittest.TestCase):
    def test_across_moves_e6_and_e4_further_out(self):
        b = Bench()
        out = b.run("adjust", "--across", "2")
        t = b.saved["touch"]
        np.testing.assert_allclose(t[:2], b.c["touch"][:2])                          # E0 and E2 stay
        np.testing.assert_allclose(where(b.c, t[2]), [0, 1 + 2 / 14, 0], atol=1e-9)   # E6 2 mm further across
        np.testing.assert_allclose(where(b.c, t[3]), [1, 1 + 2 / 14, 0], atol=1e-9)   # E4 too
        self.assertIn("E6 and E4 moved 2 mm further from E0 and E2", out)
        self.assertIn("adjust --undo", out)
        self.assertEqual(b.saved["before_adjust"]["touch"], b.c["touch"])

    def test_along_moves_e2_and_e4_further_out(self):
        b = Bench()
        b.run("adjust", "--along", "-1")
        np.testing.assert_allclose(where(b.c, b.saved["touch"][1]), [1 - 1 / 28, 0, 0], atol=1e-9)
        np.testing.assert_allclose(where(b.c, b.saved["touch"][3]), [1 - 1 / 28, 1, 0], atol=1e-9)

    def test_straight_pivots_where_the_probe_meets_the_pad_and_undo(self):
        c = synthetic_config()
        c["lift"] = np.radians([0.9, -4.4, -1.8, -1.0, -1.4, 0]).tolist()             # my lift on 11 Dec
        b = Bench(c=c)
        out = b.run("adjust", "--straight", "--across", "2", "--contact", "5.88,4.87,5.88,6.87")
        self.assertIn("turning the gripper -7.2 degrees, and now goes 8 mm straight up, from the arm's geometry", out)
        np.testing.assert_allclose(b.saved["lift"], collect.vertical_lift(b.saved["touch"]))
        self.assertEqual(b.saved["lift_mm"], 8.0)
        old = np.array(c["lift"]) / 8.0                        # one mm along the old lift
        t0 = np.array(c["touch"])
        np.testing.assert_allclose(b.saved["touch"][0], t0[0] + 5.88 * old)          # E0: where the probe met it
        np.testing.assert_allclose(b.saved["touch"][1], t0[1] + 4.87 * old)          # E2 likewise, nothing else
        np.testing.assert_allclose(b.saved["touch"][2], t0[2] + 2 / 14 * (t0[2] - t0[0]) + 5.88 * old)
        b.c = b.saved
        b.run("adjust", "--undo")
        self.assertEqual((b.saved["touch"], b.saved["lift"]), (c["touch"], c["lift"]))
        self.assertNotIn("before_adjust", b.saved)
        self.assertNotIn("lift_mm", b.saved)                   # put back as it was: never measured

    def test_straight_uses_what_check_saved(self):
        c = synthetic_config()
        c["lift"] = np.radians([0.9, -4.4, -1.8, -1.0, -1.4, 0]).tolist()
        c["contact"] = dict(lift=c["lift"], lift_mm=8.0, heights=[2.0, 2.0, 2.0, 2.0])
        c["lift_mm"] = 16.0                                    # saved since: the same joints are now 16 mm
        b = Bench(c=c)
        b.run("adjust", "--straight")
        np.testing.assert_allclose(b.saved["touch"][0], np.array(c["touch"][0]) + 2.0 / 8.0 * np.array(c["lift"]))
        self.assertNotIn("contact", b.saved)

    def test_check_records_or_prints_where_the_probe_met_the_pad(self):
        b = Bench(surface=lambda u, v: 6.0, answers={"Save the corrected": "y"})
        b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertEqual(b.saved["contact"]["heights"], [0.0] * 4)                    # the corners moved onto it
        b = Bench(surface=lambda u, v: 6.0, answers={"Save the corrected": "n"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("adjust --straight --contact 5.88,5.88,5.88,5.88", out)
        self.assertIsNone(b.saved)

    def test_refusals(self):
        for argv, c in ((["adjust"], synthetic_config()), (["adjust", "--undo"], synthetic_config()),
                        (["adjust", "--straight"], synthetic_config()),                  # nothing says where the probe meets
                        (["adjust", "--straight", "--contact", "1,2,3"], synthetic_config())):
            with self.assertRaises(SystemExit):
                Bench(c=c).run(*argv)


class Template(unittest.TestCase):
    def test_the_picture_has_the_e0_row_at_the_bottom(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            collect.show_hole("A", 0, 0)                       # nearest the E0 end and the E0 E1 E2 bolts
        lines = out.getvalue().splitlines()
        self.assertEqual(lines[0].split(), ["bolts", "E6", "E5", "E4"])
        self.assertIn("X", lines[4])
        self.assertEqual(lines[4].split("|")[1].split()[0], "X")
        self.assertEqual(lines[5].split(), ["bolts", "E0", "E1", "E2"])

    def test_it_matches_the_template_in_the_scad(self):
        with open("jelly_finger.scad") as f:
            scad = f.read()
        self.assertIn("[-win_l/2 + (i + 0.5) * win_l/4, -win_w/2 + (0.2 + 0.3 * j) * win_w]", scad)   # j = 0 on the -y side
        self.assertIn("function bolts() = [[-bolt_x,-bolt_y],[0,-bolt_y],[bolt_x,-bolt_y]", scad)       # E0 E1 E2 on -y
        self.assertIn("translate([-ol/2, 0, top - 1])", scad)                                            # notch at the E0 end


def run_teach(b, poses, *flags, again="y"):
    """
    Runs teach, moving the arm to poses[key] whenever a prompt names key. A list is used up in order. It says
    again to the first three offers to try again and no after that, so a wrong pose fails instead of looping.
    When the arm shows a corner, it answers by where the pad really is over the probe, as I would by looking.
    """
    tries = []

    def answer(prompt):
        b.asked.append(prompt)
        for key, q in poses.items():
            if key in prompt:
                q = q.pop(0) if isinstance(q, list) else q
                b.arm.q = np.array(q, dtype=float)
                b.arm.q[5] = 2.0                           # the gripper reads whatever it was holding
                return ""
        if "Lift the arm about 5 cm" in prompt:
            b.arm.q = b.arm.q + collect.mm(b.truth, 50.0)  # as I do, before the motors lock
            return ""
        if "is the probe tip right under" in prompt:
            u0, v0 = collect.CORNER_UV[collect.CORNERS.index(prompt.split(":")[0])]
            u, v, h, over = b.rig.real(b.arm.actual())
            return "y" if over and abs(u - u0) < 0.1 and abs(v - v0) < 0.15 and h > 0 else "n"
        if "again" in prompt:
            tries.append(prompt)
            return again if len(tries) <= 3 else "n"
        return ""

    b.answer = answer
    return b.run("teach", "--arm", "fake", *flags)



class Retrain(unittest.TestCase):
    """
    Teaching four corners from scratch with the arm's own lift, then check, on a rig like mine: real corners, which
    never form a parallelogram, an arm that drops 25 mm once its motors are on, and a load cell that jumps now and
    then. A waiting height under that drop puts the pad on the probe before check can find the surface.
    """

    def retrain(self, poses, sag=0.0, hidden=0.0):
        truth = dict(hx_zero=0.0, hx_per_n=100000.0, touch=[list(q) for q in poses], lift_mm=8.0,
                     lift=collect.vertical_lift(poses).tolist())
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=truth, sag=sag, hidden=hidden, stiffness=2.0,
                  jolt=lambda n: 0.4 if n % 9 == 0 else 0.0, answers={"Save the corrected": "y"})
        run_teach(b, dict(zip(("nearest E0", "nearest E2", "nearest E6", "nearest E4"), (np.array(q) for q in poses))))
        np.testing.assert_allclose(b.saved["touch"], poses)
        del b.answer                                           # from here on, the answers above
        b.c, b.saved, b.arm.moves, b.rig.trace = b.saved, None, [], []
        out = b.run(*CHECK, "--clear", "40", "--up", "1")
        self.assertNotIn("Stopped", out)
        self.assertNotIn("on the way down the arm was", out)   # a sag they see is held up
        for name in collect.CORNERS:                           # a drop they can't see puts the surface that far up
            m = re.search(name + r": 0.00 N at the waiting pose, surface (\d+\.\d) mm (above|below)", out)
            self.assertIsNotNone(m, name)
            self.assertAlmostEqual(float(m.group(1)) * (1 if m.group(2) == "above" else -1), hidden, delta=0.3)
        if hidden:
            self.assertIn("Saving moves the four corners onto the surface", out)
            self.assertIsNotNone(b.saved)
            out = b.again(*CHECK, "--clear", "40", "--up", "1")
        self.assertIn("1. Nothing to change", out)
        b.arm.moves, b.rig.trace = [], []
        b.c = b.c if b.saved is None else b.saved
        b.run(*PRESS, "--clear", "12", "--up", "1")
        for s in b.step_heights(real=True):                    # each press starts 1 mm above where the pad really is
            self.assertAlmostEqual(s[0] - hidden, 1.0 - 0.24, delta=0.2)
        self.assertTrue(all(f == 0.0 for u, v, h, f in b.rig.trace if h > 5.0))   # nothing touched in the air

    def test_my_morning_corners_with_a_sag_the_encoders_see(self):
        self.retrain(MORNING, sag=25.0)

    def test_my_evening_corners_with_a_sag_the_encoders_see(self):
        self.retrain(EVENING, sag=25.0)

    def test_my_morning_corners_with_a_drop_the_encoders_cannot_see(self):
        self.retrain(MORNING, hidden=25.0)

    def test_my_evening_corners_with_both(self):
        self.retrain(EVENING, sag=15.0, hidden=10.0)

    def test_waiting_lower_than_a_hidden_drop_stops_on_the_way_down(self):
        truth = dict(hx_zero=0.0, hx_per_n=100000.0, touch=[list(q) for q in MORNING], lift_mm=8.0,
                     lift=collect.vertical_lift(MORNING).tolist())
        b = Bench(c=copy.deepcopy(truth), hidden=25.0, stiffness=2.0)
        out = b.run(*CHECK, "--auto", "--clear", "20", "--up", "1")
        self.assertIn("Stopped: the load cell felt", out)
        self.assertIn("on the way down to the waiting pose over E0", out)
        self.assertIn("--clear 40", out)
        b = Bench(c=copy.deepcopy(truth), sag=25.0, stiffness=2.0)                   # one the encoders see is held up
        self.assertNotIn("Stopped", b.run(*CHECK, "--auto", "--clear", "20", "--up", "1"))


class Teach(unittest.TestCase):
    def teach(self, b, poses, *flags, again="y"):
        return run_teach(b, poses, *flags, again=again)

    def setUp(self):
        self.truth = synthetic_config()
        self.corners = [np.array(t) for t in self.truth["touch"]]
        self.poses = {"nearest E0": self.corners[0], "nearest E2": self.corners[1], "nearest E6": self.corners[2],
                      "nearest E4": self.corners[3]}

    def taught_again(self, first):
        """Poses where the first teach puts each corner at first[n], and the second where it belongs."""
        for n, key in enumerate(("nearest E0", "nearest E2", "nearest E6", "nearest E4")):
            self.poses[key] = [self.corners[first[n]], self.corners[n]]

    def test_stores_the_corners_and_works_out_the_lift(self):
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
        out = self.teach(b, self.poses)
        self.assertEqual([m[0] for m in b.arm.moves][:2], ["limp", "stiff"])
        self.assertNotIn("limp", [m[0] for m in b.arm.moves][2:])
        np.testing.assert_allclose(b.saved["touch"], [q.tolist() for q in self.corners])   # hand set to G_OPEN
        np.testing.assert_allclose(b.saved["lift"], collect.vertical_lift(self.corners))
        self.assertEqual(b.saved["lift_mm"], 8.0)
        self.assertEqual(len(b.saved["touch_xyz"]), 4)
        self.assertEqual(sum("nearest E" in p for p in b.asked), 4)
        self.assertEqual(sum("is the probe tip right under" in p for p in b.asked), 4)
        self.assertIn("Lift the arm about 5 cm above the probe", " ".join(b.asked))
        self.assertIn("the lift goes 8 mm straight up, from the arm's geometry", out)
        self.assertIn("from the arm, roughly: E0 to E2 28.0 mm (window 28), E0 to E6 14.0 mm (window 14)", out)
        self.assertIn("the gripper's angle against E0: E2 -4.0, E6 +0.0, E4 -4.0 degrees", out)
        self.assertIn("the corners turn the base by 3.0 degrees", out)
        self.assertIn("Find each corner by its lead, not by left and right", out)   # shown before the corners
        self.assertIn("saved the four corners", out)
        np.testing.assert_allclose(where(b.saved, b.arm.q), [1.0, 1.0, collect.SHOW_MM + 20], atol=1e-9)   # above E4

    def test_the_corners_are_shown_from_above_before_saving(self):
        for flags, height in (((), collect.SHOW_MM), (("--show", "25"), 25.0)):
            b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
            self.teach(b, self.poses, *flags)
            shown = [b.arm.moves[k][1] for k in range(len(b.arm.moves) - 1)
                     if b.arm.moves[k][0] == "goto" and b.arm.moves[k + 1][0] != "goto"]   # each glide settles there
            stops = [where(b.saved, q) for q in shown if b.rig.real(q)[3]]
            stops = [x for x in stops if abs(x[2] - height) < 1e-6]
            self.assertEqual(len(stops), 4)
            for (u, v), stop in zip(collect.CORNER_UV, stops):
                np.testing.assert_allclose(stop, [u, v, height], atol=1e-9)
            stiff = [k for k, m in enumerate(b.arm.moves) if m[0] == "stiff"][0]
            heights = [b.rig.real(q)[2] for kind, q, _ in b.arm.moves[stiff + 1:] if b.rig.real(q)[3]]
            self.assertAlmostEqual(min(heights), height)                  # never lower than that over the rig
            self.assertIn(f"about {height:g} mm below the pad", " ".join(b.asked))
            self.assertAlmostEqual(b.lowest(), height)                    # where the pad really went, too

    def test_an_arm_that_drops_does_not_land_on_the_corners(self):
        """
        My arm drops about 25 mm once its motors are on. Where the encoders see it, the arm learns how far and holds
        itself up; where they don't, a show from 10 mm lands on the corner and one from 40 doesn't.
        """
        for sag, hidden in ((25.0, 0.0), (0.0, 25.0), (15.0, 10.0)):
            b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth, sag=sag, hidden=hidden)
            self.teach(b, self.poses)
            self.assertAlmostEqual(b.lowest(), min(50.0 - sag - hidden, collect.SHOW_MM - hidden), delta=0.2)
            self.assertIsNotNone(b.saved)
        low = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth, hidden=25.0)
        with self.assertRaises(SystemExit):                    # I say no each time: it sits on the probe
            self.teach(low, {k: [q] * 4 for k, q in self.poses.items()}, "--show", "10")
        self.assertAlmostEqual(low.lowest(), 10.0 - 25.0, delta=0.2)
        self.assertAlmostEqual(where(self.truth, low.arm.q)[2], collect.PARK_MM)   # it still ends high enough for check
        for bad in ("9", "0"):
            with self.assertRaises(SystemExit) as stop:
                Bench().run("teach", "--arm", "fake", "--show", bad)
            self.assertIn("at least 10", str(stop.exception))

    def test_a_mirrored_teach_is_seen_and_taught_again(self):
        self.taught_again([2, 3, 0, 1])                                   # each corner where the one across from it is
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
        out = self.teach(b, self.poses)
        self.assertIn("The probe was not under E0, E2, E6, E4, so these corners are not saved", out)
        self.assertEqual([m[0] for m in b.arm.moves].count("limp"), 2)    # motors off again for the second teach
        np.testing.assert_allclose(b.saved["touch"], [q.tolist() for q in self.corners])

    def test_nothing_is_saved_unless_the_probe_was_under_every_corner(self):
        self.taught_again([1, 0, 3, 2])                                   # E0 and E2 swapped, E6 and E4 too
        c = synthetic_config()
        b = Bench(c=c, truth=self.truth)
        with self.assertRaises(SystemExit) as stop:
            self.teach(b, self.poses, again="n")
        self.assertIn("Nothing saved", str(stop.exception))
        self.assertIsNone(b.saved)
        self.assertTrue(b.arm.closed)

    def test_teach_forgets_what_belonged_to_older_corners(self):
        c = synthetic_config()
        c.update(lift_mm=28.0, touch_taught=c["touch"], contact=dict(lift=c["lift"], lift_mm=28.0, heights=[1] * 4),
                 before_adjust=dict(touch=c["touch"]), clear=20.0, up=2.0, touch_xyz=[[0, 0, 0]] * 4)
        b = Bench(c=c, truth=self.truth, xyz=False)            # and firmware without x, y, z
        self.teach(b, self.poses)
        for k in ("touch_taught", "contact", "before_adjust", "touch_xyz"):
            self.assertNotIn(k, b.saved)
        self.assertEqual((b.saved["lift_mm"], b.saved["clear"], b.saved["up"]), (8.0, 20.0, 2.0))

    def test_corners_that_do_not_cross_the_window_are_taught_again(self):
        bad = [self.corners[0] + np.array([-0.003, 0, 0, 0, 0, 0]),            # E6 and E4 on top of E0 and E2
               self.corners[1] + np.array([-0.003, 0, 0, 0, 0, 0])]
        self.poses["nearest E6"], self.poses["nearest E4"] = [bad[0], self.corners[2]], [bad[1], self.corners[3]]
        self.poses["nearest E0"], self.poses["nearest E2"] = [self.corners[0]] * 2, [self.corners[1]] * 2
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
        out = self.teach(b, self.poses)
        self.assertIn("The four corners differ by only 0.2 degrees at the base", out)
        self.assertIn("E0 to E6 at", out)
        self.assertEqual(sum("Teach the four corners again" in p for p in b.asked), 1)
        np.testing.assert_allclose(b.saved["touch"], [q.tolist() for q in self.corners])

    def test_corners_taught_crossed_over_are_taught_again(self):
        self.taught_again([0, 3, 2, 1])                                   # E2 taught where E4 is, E4 where E2 is
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
        out = self.teach(b, self.poses)
        self.assertIn("do not run round the window but cross over it", out)
        self.assertEqual(sum("is the probe tip right under" in p for p in b.asked), 4)   # shown once, when right
        np.testing.assert_allclose(b.saved["touch"], [q.tolist() for q in self.corners])

    def test_my_teach_on_11_dec_is_accepted(self):
        mine = np.radians([[-50.0, 31.3, 139.0, -72.2, 91.1, 0], [-50.0, 35.1, 130.5, -72.2, 91.1, 0],
                           [-52.0, 35.0, 140.8, -83.2, 91.1, 0], [-51.9, 34.7, 130.8, -69.7, 91.1, 0]])
        spots = [[219.2, -261.4, 6.7], [236.0, -281.3, 13.0], [210.3, -269.5, 11.4], [225.5, -287.2, 6.7]]
        self.assertIsNone(collect.corner_problem(mine, spots))
        np.testing.assert_allclose(collect.gripper_angles(mine), [0, -4.7, -5.6, -2.3], atol=0.15)

    def test_a_wrist_turned_far_between_corners_is_taught_again(self):
        self.poses["nearest E6"] = [self.corners[2] + np.radians([0, 0, 0, -12, 0, 0]), self.corners[2]]
        for key in ("nearest E0", "nearest E2", "nearest E4"):
            self.poses[key] = [self.poses[key]] * 2
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
        out = self.teach(b, self.poses)
        self.assertIn("The gripper points 12 degrees differently between corners (E6 -12 against E0)", out)
        np.testing.assert_allclose(b.saved["touch"], [q.tolist() for q in self.corners])

    def test_the_old_lift_flags_are_gone(self):
        for flag in ("--lift-only", "--corners-only"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                collect.parser().parse_args(["teach", flag])


if __name__ == "__main__":
    unittest.main()
