"""
test_press.py  -  checks the press motion of collect.py against a stand-in arm and rig, no hardware needed.

    python test_press.py           runs everything in a few seconds
    python test_press.py -v        names each test as it runs

The stand-in arm goes exactly where it is sent, within the joint limits, and remembers every command.
The stand-in rig pushes back with a force that grows with how far the pad has gone below a surface I
choose, so one line gives me a rigid dummy, a soft gel, a tilted touch plane or an obstacle at the
waiting height. press and check run against them with time.sleep and input() replaced, and the tests
look at the poses the arm was sent and at what check advised.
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
PRESS = ["press", "--dev", "fake", "--finger", "DUMMY", "--stage", "trial", "--grid", "--n", "3"]
CHECK = ["check", "--dev", "fake", "--finger", "DUMMY"]


def synthetic_config():
    """Poses like my rig's, with a lift of 0.1 rad on the busiest joint, so one encoder count is 0.12 mm."""
    t0 = np.array([-0.9, 0.55, 2.4, -1.3, 1.7, 1.6])
    du = np.array([0.0, 0.08, -0.15, 0.0, 0.0, 0.0])          # E0 corner to E2 corner
    dv = np.array([0.0, 0.01, 0.0, -0.005, 0.0, 0.0])         # E0 corner to E6 corner
    lift = np.array([0.0, -0.1, 0.05, -0.02, 0.01, 0.0])      # pose 5 minus pose 1, about 8 mm up, from the shoulder
    return dict(hx_zero=0.0, hx_per_n=100000.0, keys=list(collect.Arm.KEYS), lift=lift.tolist(),
                touch=[t0.tolist(), (t0 + du).tolist(), (t0 + dv).tolist(), (t0 + du + dv).tolist()])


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

    def __init__(self, start=HOME):
        self.q = np.array(start, dtype=float)
        self.moves = []                                        # (kind, pose, speed for a send or seconds for a goto)
        self.gains, self.closed, self.port, self.keys = [], False, "fake", list(self.KEYS)

    def read(self):
        return self.q.copy()

    def limp(self):
        self.moves.append(("limp", self.q.copy(), 0))

    def stiff(self):
        self.moves.append(("stiff", self.q.copy(), 0))

    def send(self, q, spd=0, acc=10):
        self.q = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        self.moves.append(("send", self.q.copy(), spd))

    def goto(self, q, seconds=1.0, fix=3):
        self.q = np.clip(np.asarray(q, dtype=float), self.LO, self.HI)
        self.moves.append(("goto", self.q.copy(), seconds))

    def gain(self, p):
        self.gains.append(p)

    def gain_reset(self):
        self.gains.append(0)

    def close(self):
        self.closed = True


class FakeRig:
    """
    The load cell and the electrodes. surface(u, v) is a height in mm above the taught touch, and the force is
    stiffness newtons for every mm the pad goes below it: a rigid dummy is about 10 N/mm, a gel more like 0.5.
    """

    def __init__(self, arm, c, surface=lambda u, v: 0.0, stiffness=10.0, interrupt_at=None, offset=0.0):
        self.arm, self.c, self.surface, self.k = arm, c, surface, stiffness
        self.offset = offset                                   # newtons the cell reads whenever the arm is over the rig
        self.interrupt_at, self.frames, self.trace = interrupt_at, 0, []       # trace: (u, v, h, force) per reading

    def force(self):
        (u, v, h), res = where(self.c, self.arm.q, residual=True)
        over = res < 1e-4 and -0.5 <= u <= 1.5 and -0.5 <= v <= 1.5          # the pad is over the rig at all
        f = self.k * max(0.0, self.surface(u, v) - h) + self.offset if over else 0.0
        self.trace.append((u, v, h, f))
        return f

    def load_raw(self):
        return self.c["hx_zero"] + self.force() * self.c["hx_per_n"]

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

    def __init__(self, c=None, surface=lambda u, v: 0.0, stiffness=10.0, answers=None, start=HOME, interrupt_at=None,
                 offset=0.0):
        self.c = c or synthetic_config()
        self.arm = FakeArm(start)
        self.rig = FakeRig(self.arm, self.c, surface, stiffness, interrupt_at, offset)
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
              mock.patch("builtins.input", self.answer), contextlib.redirect_stdout(out)):
            try:
                collect.COMMANDS[a.cmd](a)
            finally:
                self.out = out.getvalue()
        return self.out

    def step_heights(self):
        """Heights of the press steps (the 0.15 s gotos), one list per press."""
        presses, cur = [], []
        for kind, q, x in self.arm.moves:
            if kind == "goto" and x == 0.15:
                cur.append(where(self.c, q)[2])
            elif cur:
                presses.append(cur)
                cur = []
        return presses + ([cur] if cur else [])


class Geometry(unittest.TestCase):
    def setUp(self):
        self.c, self.arm = synthetic_config(), FakeArm()

    def test_mm_scales_the_taught_lift(self):
        np.testing.assert_allclose(collect.mm(self.c, 4.0), 0.5 * np.array(self.c["lift"]))
        self.c["lift_mm"] = 10.0                               # check measured the lift as 10 mm
        np.testing.assert_allclose(collect.mm(self.c, 5.0), 0.5 * np.array(self.c["lift"]))

    def test_room_stops_short_of_the_nearest_limit(self):
        q = np.array(self.c["touch"][0])
        q[1] = -1.43                                           # shoulder 0.14 rad from its limit, 0.03 kept back, 0.1 rad per 8 mm
        self.assertAlmostEqual(collect.room_mm(self.arm, q, self.c), 8.8)

    def test_press_heights_defaults_and_refusals(self):
        a = collect.parser().parse_args(PRESS)
        self.assertEqual(collect.press_heights(a, self.c, self.arm), (collect.CLEAR_MM, collect.UP_MM))
        self.c["clear"], self.c["up"] = 15.0, 2.0              # what check --save stores
        self.assertEqual(collect.press_heights(a, self.c, self.arm), (15.0, 2.0))
        self.assertEqual(collect.press_heights(collect.parser().parse_args(PRESS + ["--clear", "9", "--up", "0.5"]),
                                               self.c, self.arm), (9.0, 0.5))
        for bad in (["--clear", "2.5", "--up", "1"], ["--clear", "500"], ["--up", "-1"]):
            with self.assertRaises(SystemExit):
                collect.press_heights(collect.parser().parse_args(PRESS + bad), self.c, self.arm)

    def test_geometry_reports_resolution_and_room(self):
        g = collect.geometry(self.c, self.arm, 0.03, 12.0)
        self.assertEqual(g["busiest"], "shoulder")
        self.assertEqual(g["tilt_joint"], "wrist")
        self.assertLess(g["tilt_deg"], collect.TILT_DEG)
        self.assertAlmostEqual(g["per_count"], 8.0 * collect.Arm.COUNT / 0.1)
        self.assertAlmostEqual(g["step_mm"], 0.24)
        self.assertEqual(g["hover"], collect.HOVER_MM)
        self.assertGreater(g["max_clear"], 12.0)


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
        self.assertAlmostEqual(max(h), 12.0 + collect.HOVER_MM)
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
    def test_waits_at_clear_and_starts_at_up(self):
        b = Bench()
        b.run(*PRESS, "--clear", "12", "--up", "1")
        self.assertIn("waiting 12 mm above the probe", b.out)
        moves = b.arm.moves
        first = [k for k, m in enumerate(moves) if m[0] == "goto" and m[2] == 0.15
                 and not (moves[k - 1][0] == "goto" and moves[k - 1][2] == 0.15)]
        self.assertEqual(len(first), 3)
        for k in first:                                        # the glide down ends 1 mm up, then the steps begin
            self.assertEqual(moves[k - 1][0], "send")
            self.assertAlmostEqual(where(b.c, moves[k - 1][1])[2], 1.0)
        quiet = [(h, f) for u, v, h, f in b.rig.trace if h > 5]
        self.assertEqual(len(quiet), 21)                       # 5 zero readings and 2 unloaded frames per press
        for h, f in quiet:
            self.assertAlmostEqual(h, 12.0)
            self.assertEqual(f, 0.0)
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
        self.assertAlmostEqual(max(h for u, v, h, f in b2.rig.trace), 20.0)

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
        self.assertIn("first contact step 5 (1.2 mm down)", out)
        self.assertIn("1. Nothing to change", out)
        self.assertIn("rigid surface", out)
        self.assertIn("Ready: python collect.py press", out)
        self.assertEqual(len(b.notes), 1)
        self.assertTrue(b.notes[0][2].startswith("check: clear 12 up 1 step 0.24 mm, first contact "
                                                 "E0 w0.00 s+0.00 s5 E2 w0.00 s+0.00 s5"))
        self.assertIsNone(b.saved)

    def test_a_steady_offset_is_not_called_contact(self):
        b = Bench(offset=0.3)                                  # a cable leaning on the cradle once the arm is over it
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("E0: 0.30 N at the waiting pose, +0.00 N more at the start, first contact step 5", out)
        self.assertIn("looks like an offset", out)
        self.assertNotIn("Raise --clear", out)
        self.assertNotIn("already in contact", out)
        self.assertIn("Next: python collect.py check", out)

    def test_touch_taught_too_low(self):
        b = Bench(surface=lambda u, v: 1.5)                    # the real surface is 1.5 mm above the taught touch
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("already in contact at its start over E0, E2, E6, E4, centre", out)
        self.assertIn("--up from 1 to 2 mm", out)
        self.assertIn("Next: python collect.py check", out)
        self.assertIn("--clear 12 --up 2", out)

    def test_touch_taught_a_little_low(self):
        b = Bench(surface=lambda u, v: 0.8)                    # contact at step 1
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("Contact comes at step 1 over E0, with nothing to spare", out)
        self.assertIn("--up from 1 to 1.5 mm", out)

    def test_touch_taught_too_high(self):
        b = Bench(surface=lambda u, v: -2.0)                   # 3 mm of air before contact
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("spends at least 13 steps in the air", out)
        self.assertIn("Lower --up from 1 to 0 mm", out)

    def test_uneven_touch_plane(self):
        b = Bench(surface=lambda u, v: -1.5 * u)               # the E2 and E4 side is 1.5 mm lower
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("touch plane is uneven", out)
        self.assertIn("later over E2 than over E0", out)
        self.assertIn("Next: python collect.py check", out)

    def test_obstacle_at_the_waiting_height(self):
        b = Bench(surface=lambda u, v: 13.0)
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("touches at the waiting height or on the way across over E0, E2, E6, E4, centre", out)
        self.assertIn("--clear from 12 to 16 mm", out)
        self.assertIn("--clear 16", out)

    def test_no_contact_within_the_steps(self):
        b = Bench(surface=lambda u, v: -15.0)
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("No contact within 40 steps (9.6 mm) over E0, E2, E6, E4, centre", out)

    def test_my_answers_count(self):
        b = Bench(answers={"drag or slip": "y", "touch the cradle": "p", "come in from above": "n",
                           "clear of the cradle": "n"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("dragged on the way up over E0, E2, E6, E4, centre", out)
        self.assertIn("Re-teach pose 5", out)
        self.assertIn("carrier reached the cradle while pressing over E0, E2, E6, E4, centre", out)
        self.assertIn("--fmax", out)
        self.assertIn("first move still came in low", out)
        self.assertIn("touches at the waiting height or on the way across", out)
        self.assertIn("; cradle touched E0 press; ", b.notes[0][2])
        self.assertIn("; drag E0, E2, E6, E4, centre.", b.notes[0][2])

    def test_cradle_touched_on_the_way_across_means_more_clearance(self):
        b = Bench(answers={"touch the cradle": "a"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("on the way across over E0, E2, E6, E4, centre. Raise --clear from 12 to 16 mm", out)
        self.assertNotIn("while pressing", out)
        self.assertIn("--clear 16", out.splitlines()[-1])

    def test_cradle_touched_on_the_way_down_means_re_teaching(self):
        b = Bench(answers={"touch the cradle": "d"})
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("touched the cradle on the way down to the start over E0, E2, E6, E4, centre", out)
        self.assertIn("Re-teach those corners with the probe tip in the middle of the pad", out)
        self.assertIn("--clear 12 --up 1", out.splitlines()[-1])      # settings stay, the poses are the problem

    def test_unclear_answer_about_the_cradle_is_asked_again(self):
        answers = iter(["y"])                                  # y is not one of the choices, so it asks again
        b = Bench()
        b.answer = lambda prompt: next(answers, "") if "touch the cradle" in prompt else ""
        out = b.run(*CHECK, "--clear", "12", "--up", "1")
        self.assertIn("Enter for no, or a, d or p", out)
        self.assertIn("Nothing to change", out)

    def test_gap_measures_the_lift_and_save_keeps_it(self):
        b = Bench(answers={"gap between the pad": "9"})        # 9 mm where 12 were planned: pose 5 is 6 mm up, not 8
        out = b.run(*CHECK, "--clear", "12", "--up", "1", "--save")
        self.assertIn("pose 5 is about 6.0 mm up", out)
        self.assertEqual((b.saved["clear"], b.saved["up"], b.saved["lift_mm"]), (12.0, 1.0, 6.0))

    def test_save_without_a_gap_keeps_the_heights_only(self):
        b = Bench()
        b.run(*CHECK, "--clear", "14", "--up", "1.5", "--save")
        self.assertEqual((b.saved["clear"], b.saved["up"]), (14.0, 1.5))
        self.assertNotIn("lift_mm", b.saved)

    def test_auto_asks_nothing(self):
        b = Bench()
        out = b.run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertEqual(b.asked, [])
        self.assertIn("Nothing to change", out)

    def test_step_below_one_count_is_flagged(self):
        c = synthetic_config()
        c["lift"] = (0.4 * np.array(c["lift"])).tolist()      # busiest joint 0.04 rad: one count is 0.31 mm, a step 0.24
        out = Bench(c=c).run(*CHECK, "--auto", "--clear", "12", "--up", "1")
        self.assertIn("less than one encoder count of the shoulder joint", out)
        self.assertIn("--step 0.04 makes every step one count", out)
        self.assertIn("--step 0.04", out.splitlines()[-1])

    def test_a_tilted_lift_is_named_as_the_cause(self):
        c = synthetic_config()
        c["lift"] = [-0.0015, 0.0153, 0.0951, -0.1897, -0.0015, 0.0]     # my third teach: the wrist turned 11 degrees
        out = Bench(c=c).run(*CHECK, "--auto", "--clear", "8", "--up", "1")
        self.assertIn("1. Pose 5 turns the wrist by 11 degrees: that is a tilt, not a lift", out)
        self.assertIn("teach --lift-only", out)
        self.assertIn("Next: python collect.py check", out)

    def test_grid_rehearses_the_twelve_template_points(self):
        out = Bench().run(*CHECK, "--auto", "--grid")
        self.assertEqual(sum("first contact" in line for line in out.splitlines()), 12)

    def test_my_own_taught_poses_if_present(self):
        if not os.path.exists("jelly_config.json"):
            self.skipTest("no jelly_config.json here")
        with open("jelly_config.json") as f:
            c = json.load(f)
        if "touch" not in c or "hx_per_n" not in c:
            self.skipTest("jelly_config.json has no taught poses yet")
        out = Bench(c=c).run(*CHECK, "--auto")
        self.assertTrue("Next:" in out or "Ready:" in out, out)


class Teach(unittest.TestCase):
    def test_stores_the_corners_and_a_straight_lift(self):
        c = synthetic_config()
        corners = [np.array(t) for t in c["touch"]]
        lifted = corners[0] + np.array(c["lift"])
        b = Bench(c=dict(hx_zero=0.0, hx_per_n=100000.0))     # nothing taught yet

        def answer(prompt):                                    # I move the arm to each pose as it asks
            for key, q in (("nearest E0", corners[0]), ("nearest E2", corners[1]), ("nearest E6", corners[2]),
                           ("nearest E4", corners[3]), ("LIFTED", lifted)):
                if key in prompt:
                    b.arm.q = q.copy()
                    b.arm.q[5] = 2.0                           # the gripper reads whatever it was holding
            return ""

        b.answer = answer
        out = b.run("teach", "--arm", "fake")
        self.assertEqual([m[0] for m in b.arm.moves], ["limp", "stiff"])
        np.testing.assert_allclose(b.saved["touch"], [q.tolist() for q in corners])   # hand set to G_OPEN
        np.testing.assert_allclose(b.saved["lift"], c["lift"])
        self.assertNotIn("tilt", out)
        self.assertIn("saved 5 poses", out)

    def test_lift_only_rejects_a_tilt_and_keeps_the_corners(self):
        c = synthetic_config()
        e0 = np.array(c["touch"][0])
        tries = iter([e0 + np.array([0, 0.015, 0.095, -0.19, 0, 0]),      # the gripper pivoted about the wrist
                      e0 + np.array(c["lift"])])                          # then lifted properly
        b = Bench(c=c)
        asked = []

        def answer(prompt):
            asked.append(prompt)
            if "LIFTED" in prompt:
                b.arm.q = next(tries).copy()
            return "y" if "again" in prompt else ""

        b.answer = answer
        out = b.run("teach", "--arm", "fake", "--lift-only")
        self.assertIn("turns the wrist by 11 degrees: it is a tilt, not a lift", out)
        self.assertEqual(sum("LIFTED" in p for p in asked), 2)
        self.assertEqual(sum("nearest E" in p for p in asked), 0)
        self.assertEqual(b.saved["touch"], c["touch"])
        np.testing.assert_allclose(b.saved["lift"], c["lift"])
        self.assertIn("saved the lifted pose", out)


if __name__ == "__main__":
    unittest.main()
