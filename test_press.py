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
    turns clockwise seen from above, 14 mm at 270 mm reach, and the lift is the one teach works out from the arm's
    geometry, 8 mm straight up.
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
EVENING = [q + [1.6] for q, _ in MY_POSES[:4]]     # my teach at 17:30 on 11 Dec: E0, E2, E6, E4, read mirrored
MORNING = [q + [1.6] for q, _ in MY_POSES[4:]]     # my teach earlier on 11 Dec, which check showed was the right way round


def where(c, q, residual=False):
    """
    (u, v, height in mm above the taught touch) of a joint pose, from the first five joints.
    With residual=True it also returns how far the pose is from the family of press poses, in rad squared:
    about zero over the rig, large when the arm is somewhere else, like its power-up pose.
    """
    t = np.array(c["touch"])
    A = np.stack([t[1] - t[0], t[2] - t[0], np.array(c["lift"]) / collect.lift_mm(c)], axis=1)[:5]
    x, res, *_ = np.linalg.lstsq(A, (np.asarray(q, dtype=float) - t[0])[:5], rcond=None)
    return (x, float(res[0]) if len(res) else 0.0) if residual else x


class FakeArm:
    LO, HI, COUNT, KEYS, FB = collect.Arm.LO, collect.Arm.HI, collect.Arm.COUNT, collect.Arm.KEYS, collect.Arm.FB

    def __init__(self, start=HOME, fk=None, sag=None):
        self.q = np.array(start, dtype=float)                  # where the arm was last told to go
        self.moves = []                                        # (kind, pose, speed for a send or seconds for a goto)
        self.gains, self.closed, self.port, self.keys = [], False, "fake", list(self.KEYS)
        self.fk = fk                                           # pose -> x, y, z in mm; None for firmware without them
        self.sag = np.zeros(6) if sag is None else np.asarray(sag, dtype=float)   # how far below that it really sits
        self.limp_now = False

    def actual(self):
        """Where the arm really is: where it was told, less the sag, which only shows with the motors on."""
        return self.q.copy() if self.limp_now else self.q - self.sag

    def read(self):
        return self.actual()

    def feedback(self):
        q = self.actual()
        fb = dict(zip(self.FB, (float(x) for x in q)))
        if self.fk is not None:
            fb.update(zip(("x", "y", "z"), (float(x) for x in self.fk(q))))
        return fb

    def send(self, q, spd=0, acc=10):
        self.q = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        self.moves.append(("send", self.q.copy(), spd))

    def goto(self, q, seconds=1.0, fix=3):
        self.q = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        self.moves.append(("goto", self.q.copy(), seconds))

    def limp(self):
        self.limp_now = True
        self.moves.append(("limp", self.q.copy(), 0))

    def stiff(self):
        self.limp_now = False
        self.moves.append(("stiff", self.q.copy(), 0))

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
    every real mm the pad goes below it, plus offset whenever the arm is over the rig.
    """

    def __init__(self, arm, truth, surface, stiffness, interrupt_at, offset, scale, per_n, stick=(0.0, 0.0)):
        self.arm, self.truth, self.surface, self.k = arm, truth, surface, stiffness
        self.interrupt_at, self.offset, self.scale, self.per_n = interrupt_at, offset, scale, per_n
        self.stick, self.stuck = stick, False                  # (newtons, mm): stays loaded until the pad rises that far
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
        return -473338.5 + self.force() * self.per_n          # any zero offset; check and press measure their own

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
                 interrupt_at=None, offset=0.0, scale=1.0, xyz=True, sag=0.0, stick=(0.0, 0.0)):
        self.c = c or synthetic_config()
        self.truth = copy.deepcopy(truth or self.c)
        sag_q = np.array(self.truth["lift"]) * (sag / scale / collect.lift_mm(self.truth))   # sag real mm down the lift

        def fk(q):                                             # what the firmware would report: radial, sideways, up
            u, v, h = where(self.truth, q)                     # the arm reaches out 28 mm from E0 to E2 on my carrier
            return REACH + u * collect.WIN_L, v * collect.WIN_W, 100.0 + h * scale

        self.arm = FakeArm(start, fk if xyz else None, sag_q)
        self.rig = FakeRig(self.arm, self.truth, surface, stiffness, interrupt_at, offset, scale,
                           self.c.get("hx_per_n", 100000.0), stick)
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
        swapped = [right[1], right[0], right[3], right[2]]                          # E0 taught where E2 is
        self.assertIn("The arm reaches 28 mm further out for E0 and E6 than for E2 and E4",
                      collect.corner_problem(self.c["touch"], swapped))
        sideways = [[REACH, 0, 100], [REACH, 28, 100], [REACH + 14, 0, 100], [REACH + 14, 28, 100]]
        self.assertIn("but it moves 1 mm out", collect.corner_problem(self.c["touch"], sideways))
        mirrored = [self.c["touch"][i] for i in collect.ACROSS]                     # E0 taught where E6 is
        self.assertIn("E6 and E4 are on the wrong side of E0 and E2", collect.corner_problem(mirrored, right))

    def test_my_mirrored_teach_is_caught(self):
        spots = [xyz for _, xyz in MY_POSES]
        self.assertIn("the arm turned 1.8 degrees anticlockwise", collect.corner_problem(EVENING, spots[:4]))
        self.assertIsNone(collect.corner_problem(MORNING, spots[4:]))
        swapped = [EVENING[i] for i in collect.ACROSS]
        self.assertIsNone(collect.corner_problem(swapped, [spots[i] for i in collect.ACROSS]))
        for a, b in zip(swapped, MORNING):                     # and then they sit where the morning's were, within 4 mm
            self.assertLess(np.linalg.norm((collect.gripper_xyz(a) - collect.gripper_xyz(b))[:2]), 4.0)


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
        np.testing.assert_allclose(where(self.c, self.arm.q), [0.0, 0.0, 12.0], atol=1e-9)


class Press(unittest.TestCase):
    def test_stops_when_something_touches_on_the_way_across(self):
        b = Bench(surface=lambda u, v: 13.0 if u > 0.6 else 0.0)              # the third grid point is at u = 0.625
        with self.assertRaises(SystemExit) as stop:
            b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertIn("Stopped: the load cell felt", str(stop.exception))
        self.assertIn("on the way across to u=0.62", str(stop.exception))
        self.assertEqual(len(b.step_heights()), 2)             # the two presses before it, none after
        self.assertEqual(sum(f > collect.F_GUARD for u, v, h, f in b.rig.trace if u > 0.6), 1)
        self.assertTrue(b.arm.closed)

    def test_waits_at_clear_and_starts_at_up(self):
        b = Bench()
        b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertIn("waiting 12 mm above the probe", b.out)
        self.assertIn("steps down 0.24 mm at a time", b.out)
        moves = b.arm.moves
        first = [k for k, m in enumerate(moves) if m[0] == "goto" and m[2] == 0.15
                 and not (moves[k - 1][0] == "goto" and moves[k - 1][2] == 0.15)]
        self.assertEqual(len(first), 3)
        for k in first:                                        # the glide down ends 1 mm up, then the steps begin
            self.assertEqual(moves[k - 1][0], "send")
            self.assertAlmostEqual(where(b.c, moves[k - 1][1])[2], 1.0)
        quiet = [(h, f) for u, v, h, f in b.rig.trace if h > 5]
        self.assertTrue(all(f == 0.0 for h, f in quiet))       # nothing touched in the air
        self.assertGreaterEqual(sum(abs(h - 12.0) < 1e-6 for h, f in quiet), 21)   # 5 zero readings, 2 frames a press
        self.assertAlmostEqual(min(h for h, f in quiet), 12.0)                     # never below the waiting height
        for s in b.step_heights():
            np.testing.assert_allclose(np.diff(s), -0.24, atol=1e-9)
            self.assertAlmostEqual(s[0], 0.76)
        np.testing.assert_allclose(where(b.c, b.arm.q), [0.0, 0.0, 12.0], atol=1e-9)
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
        np.testing.assert_allclose(where(b.c, b.arm.q), [0.0, 0.0, 12.0], atol=1e-9)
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
        self.assertIn("Re-teach the corners with 'python collect.py teach', turning the arm clockwise", out)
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
        self.assertIn("--clear 32", out)
        self.assertEqual(sum(f > collect.F_GUARD for u, v, h, f in b.rig.trace), 1)   # stopped at the first touch
        self.assertTrue(b.notes[0][2].startswith("check stopped:"))
        self.assertGreater(where(b.c, b.arm.q)[2], 12.0)                       # and lifted away again

    def test_the_arm_stops_when_something_touches_on_the_way_across(self):
        b = Bench(surface=lambda u, v: 13.0 if u > 0.6 else 0.0)              # something tall at the E2 end
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("on the way across to the waiting pose over E2", out)
        self.assertEqual(sum(f > collect.F_GUARD for u, v, h, f in b.rig.trace if u > 0.6), 1)   # stopped at the first

    def test_touches_the_probe_once_per_point(self):
        b = Bench(surface=lambda u, v: 6.5, stiffness=0.4, stick=(0.05, 1.2))
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        touching = [f > collect.F_TOUCH for u, v, h, f in b.rig.trace]
        self.assertEqual(sum(1 for was, now in zip([False] + touching, touching) if now and not was), 5)
        self.assertIn("E0: 0.00 N at the waiting pose, surface 6.6 mm above the taught touch", out)
        downs = [m for m in b.arm.moves if m[0] == "send"]
        self.assertGreater(len(downs), 20)                     # the way down is one run of small sends, no stops

    def test_a_sagging_arm_is_measured_and_allowed_for(self):
        b = Bench(sag=6.0, answers={"Save the corrected": "y"})                # taught at the surface, sags 6 mm when on
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("surface 5.9 mm above the taught touch (the encoders put the pad 6.0 mm lower)", out)
        self.assertIn("the encoders put the pad about 6 mm lower than the arm was told to go", out)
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

    def test_mirror_swaps_the_corners_across_and_undo(self):
        c = synthetic_config()
        c["touch"] = [c["touch"][i] for i in collect.ACROSS]  # taught mirrored, as I did at 17:30 on 11 Dec
        right = [[REACH, 0, 100], [REACH + 28, 0, 100], [REACH, 14, 100], [REACH + 28, 14, 100]]
        c["touch_xyz"] = [right[i] for i in collect.ACROSS]
        c["contact"] = dict(lift=c["lift"], lift_mm=8.0, heights=[1.0, 2.0, 3.0, 4.0])
        b = Bench(c=c)
        out = b.run("adjust", "--mirror")
        self.assertIn("each corner swapped with the one across the window: E0 with E6, E2 with E4", out)
        self.assertNotIn("wrong side", out)
        self.assertEqual(b.saved["touch"], synthetic_config()["touch"])
        self.assertEqual(b.saved["touch_xyz"], right)
        self.assertEqual(b.saved["contact"]["heights"], [3.0, 4.0, 1.0, 2.0])
        np.testing.assert_allclose(b.saved["lift"], c["lift"])  # the middle of the window is the same
        b.c = b.saved
        b.run("adjust", "--undo")
        self.assertEqual(b.saved["touch"], c["touch"])

    def test_my_config_mirrored_and_straightened(self):
        c = synthetic_config()
        c["touch"] = [list(q) for q in EVENING]
        c["touch_xyz"] = [xyz for _, xyz in MY_POSES[:4]]
        c["lift"] = [0.0, -0.047553405, 0.012271846, 0.035281559, 0.0, 0.0]     # what teach saved at 17:30
        b = Bench(c=c)
        out = b.run("adjust", "--mirror", "--straight", "--contact", "0,0,0,0")
        self.assertIn("the lift went 8.3 mm up, 3.7 mm in toward the base", out)
        self.assertEqual(b.saved["touch"], [EVENING[i] for i in collect.ACROSS])
        self.assertEqual(b.saved["touch_xyz"], [MY_POSES[i][1] for i in collect.ACROSS])   # nothing moved but names
        self.assertEqual(b.saved["lift_mm"], 8.0)
        m = collect.lift_motion(np.mean(EVENING, axis=0), b.saved["lift"])
        self.assertAlmostEqual(m["up"], 8.0, places=6)
        self.assertAlmostEqual(m["out"], 0.0, places=6)
        self.assertIsNone(collect.corner_problem(b.saved["touch"], b.saved["touch_xyz"]))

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
                        (["adjust", "--straight", "--contact", "1,2,3"], synthetic_config()),
                        (["adjust", "--mirror", "--across", "2"], synthetic_config())):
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


class Teach(unittest.TestCase):
    def teach(self, b, poses, *flags, again="y"):
        """
        Runs teach, moving the arm to poses[key] whenever a prompt names key. A list is used up in order. It says
        again to the first three offers to try again and no after that, so a wrong pose fails instead of looping.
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
            if "again" in prompt:
                tries.append(prompt)
                return again if len(tries) <= 3 else "n"
            return ""

        b.answer = answer
        return b.run("teach", "--arm", "fake", *flags)

    def setUp(self):
        self.truth = synthetic_config()
        self.corners = [np.array(t) for t in self.truth["touch"]]
        self.poses = {"nearest E0": self.corners[0], "nearest E2": self.corners[1], "nearest E6": self.corners[2],
                      "nearest E4": self.corners[3]}

    def test_stores_the_corners_and_works_out_the_lift(self):
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
        out = self.teach(b, self.poses)
        self.assertEqual([m[0] for m in b.arm.moves], ["limp", "stiff"])
        np.testing.assert_allclose(b.saved["touch"], [q.tolist() for q in self.corners])   # hand set to G_OPEN
        np.testing.assert_allclose(b.saved["lift"], collect.vertical_lift(self.corners))
        self.assertEqual(b.saved["lift_mm"], 8.0)
        self.assertEqual(len(b.saved["touch_xyz"]), 4)
        self.assertEqual(sum("nearest E" in p for p in b.asked), 4)
        self.assertIn("Lift the arm clear of the probe", " ".join(b.asked))
        self.assertIn("the lift goes 8 mm straight up, from the arm's geometry", out)
        self.assertIn("from the arm, roughly: E0 to E2 28.0 mm (window 28), E0 to E6 14.0 mm (window 14)", out)
        self.assertIn("the gripper's angle against E0: E2 -4.0, E6 +0.0, E4 -4.0 degrees", out)
        self.assertIn("the corners turn the base by 3.0 degrees", out)
        self.assertIn("E6 ●──────● E0    jaw-tip end", out)                   # my carrier, shown before the corners
        self.assertIn("left and right swap", out)
        self.assertIn("saved the four corners", out)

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

    def test_a_mirrored_teach_is_taught_again(self):
        for n, key in enumerate(("nearest E0", "nearest E2", "nearest E6", "nearest E4")):
            self.poses[key] = [self.corners[collect.ACROSS[n]], self.corners[n]]   # first read from the gel side
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
        out = self.teach(b, self.poses)
        self.assertIn("E6 and E4 are on the wrong side of E0 and E2", out)
        self.assertIn("adjust --mirror", out)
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

    def test_corners_taught_the_wrong_way_round_are_taught_again(self):
        flipped = [self.corners[1], self.corners[0], self.corners[3], self.corners[2]]   # E0 and E2 swapped, E6 and E4
        for key, wrong, right in zip(("nearest E0", "nearest E2", "nearest E6", "nearest E4"), flipped, self.corners):
            self.poses[key] = [wrong, right]
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0), truth=self.truth)
        out = self.teach(b, self.poses)
        self.assertIn("further out for E0 and E6 than for E2 and E4", out)
        np.testing.assert_allclose(b.saved["touch"], [q.tolist() for q in self.corners])

    def test_the_old_lift_flags_are_gone(self):
        for flag in ("--lift-only", "--corners-only"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                collect.parser().parse_args(["teach", flag])


if __name__ == "__main__":
    unittest.main()
