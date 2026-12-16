"""
analyze.py  -  checks every dataset and makes every number and figure for the poster.

pip install numpy scipy matplotlib

  python analyze.py check     presses_F01.csv                    is this log complete and sane?
  python analyze.py baselines presses_F01.csv --stage fresh      two simple baselines to quote beside the model
  python analyze.py heatmap   pred_base_F01.csv                  touch map from the predictions train.py saved
  python analyze.py curve     curve_F01.csv --fresh 2.1          recalibration curve (--fresh: fresh-stage error in mm)
  python analyze.py cut       cut_baseline_F01.csv               cut detection from unloaded frames
  python analyze.py drift     drift_F04.csv                      one week of drift
  python analyze.py daily     presses_F04.csv --train fresh      day-0 linear model scored on every later stage
  python analyze.py grasp     grasp_trials.csv                   breakage and hold rates with intervals and tests
  python analyze.py mass      masses.csv                         drying curves

Every command prints its numbers, saves a PNG beside the input file, and adds its numbers to results.csv.
"""
import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jf_common import PAIRS, N_EL, feature_vector, features, load, make_xy

WIN_L, WIN_W = 28.0, 14.0
F_CONTACT = 0.05
N_PAT = len(PAIRS) * (N_EL - 2)          # 168 pattern features come first, then 28 span features
STOP_N = {"cut": 0.5}                    # stages pressed to a lower stop force than 1 N (collect.py hand --fmax). check
                                         # judges their signal from half that force up, against limits cut in the same
                                         # proportion, as collect.py does after every 6 presses


def record(source, name, stage, metrics):
    new = not os.path.exists("results.csv")
    with open("results.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "source", "name", "stage", "metric", "value"])
        for k, v in metrics.items():
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), source, name, stage, k, f"{v:.4f}" if isinstance(v, float) else v])


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def png(path, tag=""):
    out = os.path.splitext(path)[0] + (f"_{tag}" if tag else "") + ".png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print("saved", out)


def rows_of(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------- check

def cmd_check(a):
    meta, raw = load(a.file)
    f = feature_vector(raw)
    _, span = features(raw)
    problems = 0
    print(f"{a.file}: {len(meta['t'])} rows")
    for finger in np.unique(meta["finger"]):
        for stage in np.unique(meta["stage"][meta["finger"] == finger]):
            m = (meta["finger"] == finger) & (meta["stage"] == stage)
            if stage == "drift":
                print(f"  {finger} / drift: {m.sum()} unloaded frames, share of supply {span[m].min():.2f} to {span[m].max():.2f}")
                continue
            press = meta["press"][m]; step = meta["step"][m]; force = meta["force_n"][m]
            ids = np.unique(press)
            n_un = np.array([np.sum((press == k) & (step == 0)) for k in ids])
            n_hit = np.array([np.sum((press == k) & (step > 0)) for k in ids])
            peak = np.array([force[(press == k)].max() for k in ids])
            pts = {}
            for k in ids:
                i = np.where(m)[0][press == k][0]
                key = (round(float(meta["x_mm"][i]), 1), round(float(meta["y_mm"][i]), 1))
                pts[key] = pts.get(key, 0) + 1
            # signal: change from the unloaded frame at 0.5 N and above (half the stop force for a stage in STOP_N).
            # noise: difference between the two unloaded frames
            scale = min(1.0, STOP_N.get(stage, 1.0))
            f_sig = 0.5 * scale
            sig, noise = [], []
            idx = np.where(m)[0]
            for k in ids:
                j = idx[press == k]
                un = j[meta["step"][j] == 0]; hit = j[(meta["step"][j] > 0) & (meta["force_n"][j] >= f_sig)]
                if len(un) >= 2:
                    noise.append(np.linalg.norm(f[un[0]] - f[un[1]]) / np.sqrt(2))
                if len(un) >= 1 and len(hit) >= 1:
                    sig.append(np.linalg.norm(f[hit] - f[un].mean(0), axis=1).mean())
            snr = float(np.median(sig) / max(np.median(noise), 1e-9)) if sig and noise else float("nan")
            print(f"  {finger} / {stage}: {len(ids)} presses, {int(n_hit.sum())} pressed frames")
            print(f"      frames kept per press: median {np.median(n_hit):.0f}, lowest {n_hit.min()}")
            print(f"      peak force per press: median {np.median(peak):.2f} N, range {peak.min():.2f} to {peak.max():.2f} N")
            print(f"      press positions: {len(pts)} different points" + (f", presses per point {min(pts.values())} to {max(pts.values())}" if len(pts) <= 12 else " (random)"))
            print(f"      share of supply across the gel: {span[m].min():.2f} to {span[m].max():.2f}")
            print(f"      signal at {f_sig:g} N and above is {snr:.1f} times the resting noise")
            t, h = meta["temp_c"][m], meta["rh"][m]
            if np.isfinite(t).any():
                print(f"      temperature {np.nanmin(t):.1f} to {np.nanmax(t):.1f} C, humidity {np.nanmin(h):.0f} to {np.nanmax(h):.0f}%")
            warn = []
            if (n_un != 2).any(): warn.append(f"{int((n_un != 2).sum())} presses do not have exactly 2 unloaded frames")
            if np.median(n_hit) < 4: warn.append("fewer than 4 frames per press: press more slowly")
            if (n_hit == 0).any(): warn.append(f"{int((n_hit == 0).sum())} presses have no pressed frame and will be skipped")
            if np.median(peak) < 0.5 * scale: warn.append(f"median peak force below {0.5 * scale:g} N")
            if span[m].min() < 0.1 or span[m].max() > 0.9: warn.append("share of supply outside 0.1 to 0.9: change the drive resistors")
            if snr < 5 * scale: warn.append(f"signal below {5 * scale:g} times the noise: check the air pocket and the leads")
            if len(pts) <= 12 and min(pts.values()) < 0.5 * np.mean(list(pts.values())): warn.append("some press points have under half the average number of presses")
            for w_ in warn:
                print("      WARNING:", w_)
            problems += len(warn)
            print("      PASS" if not warn else f"      {len(warn)} warning(s)")
            record("analyze.py check", stem(a.file), f"{finger}/{stage}", dict(presses=int(len(ids)), frames=int(n_hit.sum()), snr=snr))
    print("all stages pass" if problems == 0 else f"{problems} warning(s) in total")


# ----------------------------------------------------------------------------- baselines and the linear model

def stage_xy(path, stage):
    meta, raw = load(path)
    keep = meta["stage"] == stage
    if not keep.any():
        raise SystemExit(f"no rows with stage '{stage}' in {path}. Stages present: {sorted(set(meta['stage']))}")
    return make_xy({k: v[keep] for k, v in meta.items()}, raw[keep])


def split(g, frac=0.8, seed=0):
    ids = np.unique(g)
    np.random.default_rng(seed).shuffle(ids)
    tr = set(ids[: int(frac * len(ids))])
    m = np.array([k in tr for k in g])
    return m, ~m


def ridge_fit(X, Y, lam=10.0):
    xm, xs, ym = X.mean(0), X.std(0) + 1e-9, Y.mean(0)
    Z = (X - xm) / xs
    W = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (Y - ym))
    return xm, xs, ym, W


def ridge_predict(model, X):
    xm, xs, ym, W = model
    return (X - xm) / xs @ W + ym


def errors(P, Y):
    c = Y[:, 2] > F_CONTACT
    loc = np.linalg.norm(P[c, :2] - Y[c, :2], axis=1)
    return dict(loc_mm=float(loc.mean()), loc_p90_mm=float(np.percentile(loc, 90)), force_mae_n=float(np.abs(P[:, 2] - Y[:, 2]).mean()), n=int(len(Y)))


def cmd_baselines(a):
    X, Y, g = stage_xy(a.file, a.stage)
    tr, te = split(g)
    centre = np.tile(Y[tr].mean(0), (te.sum(), 1))
    r0 = errors(centre, Y[te])
    r1 = errors(ridge_predict(ridge_fit(X[tr], Y[tr]), X[te]), Y[te])
    print(f"stage '{a.stage}', scored on the same held-out presses as train.py fit ({r0['n']} frames)")
    print(f"  always the average position and force: location error {r0['loc_mm']:.2f} mm, force error {r0['force_mae_n']:.3f} N")
    print(f"  linear model on the 196 features:      location error {r1['loc_mm']:.2f} mm, force error {r1['force_mae_n']:.3f} N")
    print("My neural network should beat both. If it does not beat the first line, the pad is not sensing position.")
    record("analyze.py baselines", stem(a.file), a.stage, {"centre_" + k: v for k, v in r0.items()})
    record("analyze.py baselines", stem(a.file), a.stage, {"linear_" + k: v for k, v in r1.items()})


def cmd_daily(a):
    """Train the linear model on one stage, score it on every other stage, with all features and with pattern features only."""
    meta, _ = load(a.file)
    stages = [s for s in dict.fromkeys(meta["stage"]) if s not in ("drift", "trial", a.train)]
    X0, Y0, _ = stage_xy(a.file, a.train)
    full, pat = ridge_fit(X0, Y0), ridge_fit(X0[:, :N_PAT], Y0)
    out = []
    print(f"linear model trained on stage '{a.train}' ({len(X0)} frames)")
    print(f"{'stage':12s} {'all 196: mm':>12s} {'N':>7s} {'pattern 168: mm':>16s} {'N':>7s}")
    for s in stages:
        X, Y, _ = stage_xy(a.file, s)
        ra, rp = errors(ridge_predict(full, X), Y), errors(ridge_predict(pat, X[:, :N_PAT]), Y)
        out.append((s, ra, rp))
        print(f"{s:12s} {ra['loc_mm']:12.2f} {ra['force_mae_n']:7.3f} {rp['loc_mm']:16.2f} {rp['force_mae_n']:7.3f}")
        record("analyze.py daily", stem(a.file), s, {"all_loc_mm": ra["loc_mm"], "all_force_n": ra["force_mae_n"], "pattern_loc_mm": rp["loc_mm"], "pattern_force_n": rp["force_mae_n"]})
    if out:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        x = np.arange(len(out))
        for k, (key, lab) in enumerate([("loc_mm", "location error, mm"), ("force_mae_n", "force error, N")]):
            ax[k].plot(x, [o[1][key] for o in out], "o-", label="all 196 features")
            ax[k].plot(x, [o[2][key] for o in out], "s--", label="168 pattern features only")
            ax[k].set_xticks(x); ax[k].set_xticklabels([o[0] for o in out], rotation=60, ha="right"); ax[k].set_ylabel(lab); ax[k].legend()
        png(a.file, "daily")


# ----------------------------------------------------------------------------- heatmap

def cmd_heatmap(a):
    r = rows_of(a.file)
    Y = np.array([[float(q[k]) for k in ("x_mm", "y_mm", "force_n")] for q in r])
    P = np.array([[float(q[k]) for k in ("px_mm", "py_mm", "pf_n")] for q in r])
    c = Y[:, 2] > F_CONTACT
    e = errors(P, Y)
    pts = np.unique(np.round(Y[c, :2], 1), axis=0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[2, 1]))
    ax[0].add_patch(plt.Rectangle((0, 0), WIN_L, WIN_W, fill=False, ls="--", color="0.4"))
    if len(pts) <= 12:
        cmap = plt.get_cmap("tab20")
        print("true point (mm)    frames   mean error mm")
        for i, pt in enumerate(pts):
            m = c & (np.abs(Y[:, :2] - pt).max(1) < 0.06)
            ax[0].scatter(P[m, 0], P[m, 1], s=8, color=cmap(i % 20), alpha=0.5)
            ax[0].scatter([pt[0]], [pt[1]], s=140, marker="+", color="k", linewidths=2)
            print(f"  ({pt[0]:5.1f}, {pt[1]:5.1f})   {m.sum():6d}   {np.linalg.norm(P[m, :2] - pt, axis=1).mean():8.2f}")
    else:
        d = np.linalg.norm(P[c, :2] - Y[c, :2], axis=1)
        sc = ax[0].scatter(Y[c, 0], Y[c, 1], c=d, s=10, cmap="viridis")
        plt.colorbar(sc, ax=ax[0], label="location error, mm")
    ax[0].set_xlim(-4, WIN_L + 4); ax[0].set_ylim(WIN_W + 4, -4); ax[0].set_aspect("equal")
    ax[0].set_xlabel("x along the pad, mm"); ax[0].set_ylabel("y across the pad, mm")
    ax[0].set_title("crosses: true press points. dots: predicted positions" if len(pts) <= 12 else "true positions, coloured by error")
    ax[1].scatter(Y[:, 2], P[:, 2], s=6, alpha=0.4); lim = [0, max(1.2, float(Y[:, 2].max()) * 1.1)]
    ax[1].plot(lim, lim, "k--", lw=1); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
    ax[1].set_xlabel("true force, N"); ax[1].set_ylabel("predicted force, N")
    print(f"overall: location error {e['loc_mm']:.2f} mm (90th percentile {e['loc_p90_mm']:.2f} mm), force error {e['force_mae_n']:.3f} N, {e['n']} frames")
    png(a.file, "heatmap")


# ----------------------------------------------------------------------------- recalibration curve

def cmd_curve(a):
    r = rows_of(a.file)
    modes = [m for m in ["zero_shot", "last_layer", "all_layers", "from_scratch"] if any(q["mode"] == m for q in r)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    style = dict(zero_shot="ko", last_layer="C0o-", all_layers="C1s--", from_scratch="C2^:")
    print(f"{'new presses':>11s} {'method':>13s} {'location mm':>12s} {'+-':>5s} {'force N':>8s}")
    need = {}
    for m in modes:
        ks = sorted({int(q["k"]) for q in r if q["mode"] == m})
        mu = {key: [] for key in ("loc_mm", "force_mae_n")}; sd = {key: [] for key in mu}
        for k in ks:
            for key in mu:
                v = [float(q[key]) for q in r if q["mode"] == m and int(q["k"]) == k]
                mu[key].append(np.mean(v)); sd[key].append(np.std(v))
            print(f"{k:11d} {m:>13s} {mu['loc_mm'][-1]:12.2f} {sd['loc_mm'][-1]:5.2f} {mu['force_mae_n'][-1]:8.3f}")
            if a.fresh and m not in need and mu["loc_mm"][-1] <= 1.1 * a.fresh:
                need[m] = k
        for i, key in enumerate(mu):
            ax[i].errorbar(ks, mu[key], yerr=sd[key], fmt=style[m], capsize=3, label=m.replace("_", " "))
    for i, lab in enumerate(["location error, mm", "force error, N"]):
        ax[i].set_xscale("symlog", linthresh=5); ax[i].set_xticks([0, 5, 10, 20, 50, 100, 200]); ax[i].set_xticklabels(["0", "5", "10", "20", "50", "100", "200"])
        ax[i].set_xlabel("new presses used to adapt the model"); ax[i].set_ylabel(lab)
    if a.fresh:
        ax[0].axhline(a.fresh, color="teal", ls="--", label="fresh fingertip"); ax[0].axhline(1.1 * a.fresh, color="teal", ls=":", label="fresh + 10%")
        for m in modes:
            got = f"{need[m]} presses" if m in need else "not reached within the presses tested"
            print(f"within 10% of the fresh error ({a.fresh:.2f} mm), method {m}: {got}")
            record("analyze.py curve", stem(a.file), m, {"presses_to_within_10pct": need.get(m, -1)})
    ax[0].legend()
    png(a.file)


# ----------------------------------------------------------------------------- cut detection

def cmd_cut(a):
    meta, raw = load(a.file)
    t = meta["t"]; f = feature_vector(raw)
    gap = int(np.argmax(np.diff(t))) + 1                       # the cut was made during the longest pause
    if gap < 5 or len(t) - gap < 5:
        raise SystemExit("need at least 5 frames before the cut and 5 after it, recorded into the same file")
    mu = f[:gap].mean(0)
    score = np.linalg.norm(f - mu, axis=1)
    b, c = score[:gap], score[gap:]
    z = (c.mean() - b.mean()) / max(b.std(), 1e-12)
    k = int(np.argmax(np.abs(f[gap:].mean(0) - mu)))
    where = f"pattern feature of drive pair E{PAIRS[k // 6][0]}-E{PAIRS[k // 6][1]}" if k < N_PAT else f"span of pair E{PAIRS[k - N_PAT][0]}-E{PAIRS[k - N_PAT][1]}"
    print(f"{gap} frames before the cut, {len(c)} after")
    print(f"frame change before: {b.mean():.5f} +- {b.std():.5f}    after: {c.mean():.5f} +- {c.std():.5f}")
    print(f"the cut moved the unloaded frame by {z:.0f} standard deviations of the resting noise")
    print(f"largest single change: {where}")
    print("DETECTED (above 6 standard deviations)" if z > 6 else "NOT DETECTED at the 6 standard deviation threshold")
    plt.figure(figsize=(8, 3.4))
    plt.plot(t[:gap] - t[0], b, "o", label="before the cut"); plt.plot(t[gap:] - t[0], c, "o", label="after the cut")
    plt.axhline(b.mean() + 6 * b.std(), color="0.4", ls="--", label="resting mean + 6 sd")
    plt.xlabel("seconds"); plt.ylabel("change of the unloaded frame"); plt.legend()
    png(a.file, "cut")
    record("analyze.py cut", stem(a.file), "cut", dict(z_score=float(z), before=float(b.mean()), after=float(c.mean())))


# ----------------------------------------------------------------------------- drift

def cmd_drift(a):
    meta, raw = load(a.file)
    keep = meta["stage"] == "drift"
    t = (meta["t"][keep] - meta["t"][keep][0]) / 3600
    pat, span = features(raw[keep])
    temp, rh = meta["temp_c"][keep], meta["rh"][keep]
    n0 = max(3, min(12, len(t) // 10))                         # reference: the first hour or so
    s = span.mean(1); s_rel = 100 * (s / s[:n0].mean() - 1)
    p_rel = 100 * np.abs(pat - pat[:n0].mean(0)).mean(1) / np.abs(pat[:n0].mean(0)).mean()
    print(f"{len(t)} frames over {t[-1]:.1f} hours")
    print(f"mean span feature moved by up to {np.abs(s_rel).max():.2f}% of its starting value")
    print(f"pattern features moved by up to {p_rel.max():.2f}% of their mean size")
    r2 = float("nan")
    ok = np.isfinite(temp) & np.isfinite(rh)
    if ok.sum() > 10:
        A = np.c_[np.ones(ok.sum()), temp[ok], rh[ok]]
        coef, *_ = np.linalg.lstsq(A, s[ok], rcond=None)
        res = s[ok] - A @ coef
        r2 = float(1 - res.var() / s[ok].var())
        print(f"temperature {temp[ok].min():.1f} to {temp[ok].max():.1f} C, humidity {rh[ok].min():.0f} to {rh[ok].max():.0f}%")
        print(f"span = {coef[0]:.4f} + {coef[1]:+.5f} per C + {coef[2]:+.5f} per % humidity, R squared {r2:.2f}")
    else:
        print("no temperature and humidity in this file: plug in the BME280 and set USE_BME280 to 1")
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(t, s_rel, label="span features, % change"); ax[0].plot(t, p_rel, label="pattern features, % change"); ax[0].set_ylabel("% of starting value"); ax[0].legend()
    ax[1].plot(t, temp, "C3", label="temperature, C"); ax[1].set_ylabel("temperature, C"); ax[1].set_xlabel("hours")
    ax2 = ax[1].twinx(); ax2.plot(t, rh, "C0", label="humidity, %"); ax2.set_ylabel("relative humidity, %")
    png(a.file, "drift")
    record("analyze.py drift", stem(a.file), "drift", dict(hours=float(t[-1]), span_max_pct=float(np.abs(s_rel).max()), pattern_max_pct=float(p_rel.max()), span_r2=r2))


# ----------------------------------------------------------------------------- grasp trials

def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def cmd_grasp(a):
    from scipy.stats import fisher_exact
    r = rows_of(a.file)
    objs = list(dict.fromkeys(q["object"] for q in r)); conds = sorted({q["condition"] for q in r})
    tab = {}
    print(f"{'object':12s} {'cond':>4s} {'n':>4s} {'broken':>7s} {'95% interval':>14s} {'held':>6s} {'95% interval':>14s}")
    for o in objs:
        for c in conds:
            q = [x for x in r if x["object"] == o and x["condition"] == c]
            if not q:
                continue
            n, kb, kh = len(q), sum(x["broken"] == "y" for x in q), sum(x["held"] == "y" for x in q)
            tab[(o, c)] = (n, kb, kh)
            lb, ub = wilson(kb, n); lh, uh = wilson(kh, n)
            print(f"{o:12s} {c:>4s} {n:4d} {kb / n:7.0%} {f'{lb:.0%} to {ub:.0%}':>14s} {kh / n:6.0%} {f'{lh:.0%} to {uh:.0%}':>14s}")
            record("analyze.py grasp", o, f"condition {c}", dict(n=n, broken=kb, held=kh))
    ref = "4" if "4" in conds else conds[-1]                   # condition 4 is stop-on-touch with the gel pad
    print(f"Fisher's exact test on breakage, each condition compared with condition {ref}:")
    for o in objs:
        for c in [x for x in conds if x != ref]:
            if (o, c) in tab and (o, ref) in tab:
                (n1, k1, _), (n2, k2, _) = tab[(o, c)], tab[(o, ref)]
                p = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
                print(f"  {o:12s} condition {c} ({k1}/{n1}) and condition {ref} ({k2}/{n2}): p = {p:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    wbar = 0.8 / max(1, len(conds))
    for j, (col, lab) in enumerate([(1, "broken"), (2, "held")]):
        for i, c in enumerate(conds):
            xs, ys, lo, hi = [], [], [], []
            for oi, o in enumerate(objs):
                if (o, c) in tab:
                    n, k = tab[(o, c)][0], tab[(o, c)][col]
                    l, u = wilson(k, n); xs.append(oi + i * wbar); ys.append(k / n); lo.append(max(0.0, k / n - l)); hi.append(max(0.0, u - k / n))
            ax[j].bar(xs, ys, wbar * 0.9, yerr=[lo, hi], capsize=3, label=f"condition {c}")
        ax[j].set_xticks(np.arange(len(objs)) + wbar * (len(conds) - 1) / 2); ax[j].set_xticklabels(objs); ax[j].set_ylim(0, 1); ax[j].set_ylabel(f"share {lab}")
    ax[0].legend()
    png(a.file)


# ----------------------------------------------------------------------------- drying

def cmd_mass(a):
    r = rows_of(a.file)
    plt.figure(figsize=(7, 4))
    for finger in dict.fromkeys(q["finger"] for q in r):
        q = [x for x in r if x["finger"] == finger]
        tare = [float(x["grams"]) for x in q if x["what"] == "tare"]
        after = [x for x in q if x["what"] in ("cast", "day")]
        if not tare or not after or after[0]["what"] != "cast":
            print(f"{finger}: needs a tare weighing and a cast weighing first")
            continue
        g0 = float(after[0]["grams"]) - tare[-1]
        days = [(float(x["t"]) - float(after[0]["t"])) / 86400 for x in after]
        pct = [100 * (float(x["grams"]) - tare[-1]) / g0 for x in after]
        plt.plot(days, pct, "o-", label=finger)
        print(f"{finger}: gel {g0:.2f} g when cast, now {pct[-1]:.1f}% of that after {days[-1]:.1f} days")
        record("analyze.py mass", finger, "drying", dict(gel_cast_g=g0, pct_now=float(pct[-1]), days=float(days[-1])))
    plt.xlabel("days since casting"); plt.ylabel("gel mass, % of cast mass"); plt.legend()
    png(a.file)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["check", "baselines", "heatmap", "curve", "cut", "drift", "daily", "grasp", "mass"]:
        p = sub.add_parser(name)
        p.add_argument("file")
        p.add_argument("--stage", default="fresh")
        p.add_argument("--train", default="fresh", help="daily: the stage the linear model is trained on")
        p.add_argument("--fresh", type=float, default=0.0, help="curve: location error of the fresh fingertip in mm, from train.py fit")
    a = ap.parse_args()
    {"check": cmd_check, "baselines": cmd_baselines, "heatmap": cmd_heatmap, "curve": cmd_curve, "cut": cmd_cut,
     "drift": cmd_drift, "daily": cmd_daily, "grasp": cmd_grasp, "mass": cmd_mass}[a.cmd](a)
