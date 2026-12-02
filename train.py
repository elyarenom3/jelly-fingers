"""
train.py  -  fit the touch model, test it, and measure how many presses recalibration needs.

pip install torch numpy matplotlib

  python train.py fit   presses_F01.csv --stage fresh --save base_F01.pt
  python train.py test  presses_F01.csv --stage healed --model base_F01.pt
  python train.py curve presses_F01.csv --stage healed --model base_F01.pt --out curve_F01.csv

fit and test also write the model's predictions to a CSV (for analyze.py heatmap)
and add their error numbers to results.csv.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from jf_common import load, make_xy

F_CONTACT = 0.05          # newtons. Below this a frame counts as "no contact" for the location loss


class Net(nn.Module):
    def __init__(self, n_in=196):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU())
        self.head = nn.Linear(64, 3)                           # x_mm, y_mm, force_n (all standardised)

    def forward(self, x):
        return self.head(self.body(x))


def data(paths, stage):
    meta, raw = load(paths)
    keep = meta["stage"] == stage
    X, Y, g = make_xy({k: v[keep] for k, v in meta.items()}, raw[keep])
    return X.astype(np.float32), Y.astype(np.float32), g


def split(g, frac=0.8, seed=0):
    """Split by press, so frames of one press never sit on both sides."""
    ids = np.unique(g)
    np.random.default_rng(seed).shuffle(ids)
    tr = set(ids[: int(frac * len(ids))])
    m = np.array([k in tr for k in g])
    return m, ~m


def fit(model, norm, X, Y, epochs=400, lr=1e-3, params=None, wd=1e-4):
    xm, xs, ym, ys = [torch.tensor(v) for v in norm]
    x = (torch.tensor(X) - xm) / xs
    y = (torch.tensor(Y) - ym) / ys
    contact = (torch.tensor(Y[:, 2]) > F_CONTACT).float()[:, None]
    w = torch.cat([contact, contact, torch.ones_like(contact)], dim=1)      # location only counts in contact
    opt = torch.optim.Adam(params or model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 256):
            b = perm[i:i + 256]
            loss = (w[b] * (model(x[b]) - y[b]) ** 2).sum() / w[b].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def evaluate(model, norm, X, Y, with_pred=False):
    xm, xs, ym, ys = [torch.tensor(v) for v in norm]
    model.eval()
    with torch.no_grad():
        p = (model((torch.tensor(X) - xm) / xs) * ys + ym).numpy()
    c = Y[:, 2] > F_CONTACT
    loc = np.linalg.norm(p[c, :2] - Y[c, :2], axis=1)
    r = dict(loc_mm=float(loc.mean()), loc_p90_mm=float(np.percentile(loc, 90)),
             force_mae_n=float(np.abs(p[:, 2] - Y[:, 2]).mean()), n=int(len(Y)))
    return (r, p) if with_pred else r


def save_pred(path, g, Y, p):
    """One row per scored frame: the true position and force, then the model's prediction."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["press", "x_mm", "y_mm", "force_n", "px_mm", "py_mm", "pf_n"])
        for k, y, q in zip(g, Y, p):
            w.writerow([k] + [f"{float(v):.4f}" for v in list(y) + list(q)])
    print("wrote", path)


def record(source, name, stage, r):
    """Adds the error numbers to results.csv, the one file that holds every number for the poster."""
    new = not os.path.exists("results.csv")
    with open("results.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "source", "name", "stage", "metric", "value"])
        for k, v in r.items():
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), source, name, stage, k, f"{v:.4f}" if isinstance(v, float) else v])


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def show(title, r):
    print(f"{title}: location error {r['loc_mm']:.2f} mm (90th percentile {r['loc_p90_mm']:.2f} mm), "
          f"force error {r['force_mae_n']:.3f} N, on {r['n']} frames")


def norm_from(X, Y):
    return (X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-6)


def cmd_fit(a):
    X, Y, g = data(a.files, a.stage)
    tr, te = split(g)
    norm = norm_from(X[tr], Y[tr])
    model = fit(Net(X.shape[1]), norm, X[tr], Y[tr])
    r, p = evaluate(model, norm, X[te], Y[te], with_pred=True)
    show(f"stage '{a.stage}', presses the model never saw", r)
    torch.save(dict(state=model.state_dict(), norm=[np.asarray(v) for v in norm], n_in=X.shape[1]), a.save)
    print("wrote", a.save)
    save_pred(f"pred_{stem(a.save)}.csv", g[te], Y[te], p)
    record("train.py fit", stem(a.save), a.stage, r)


def load_model(path):
    ck = torch.load(path, weights_only=False)
    m = Net(ck["n_in"])
    m.load_state_dict(ck["state"])
    return m, tuple(np.asarray(v, dtype=np.float32) for v in ck["norm"])


def cmd_test(a):
    X, Y, g = data(a.files, a.stage)
    model, norm = load_model(a.model)
    r, p = evaluate(model, norm, X, Y, with_pred=True)
    show(f"stage '{a.stage}' with the stored model, no retraining", r)
    save_pred(f"pred_{stem(a.model)}_on_{stem(a.files[0])}_{a.stage}.csv", g, Y, p)
    record("train.py test", f"{stem(a.model)} on {stem(a.files[0])}", a.stage, r)


def cmd_curve(a):
    """Error on the new stage as a function of how many new presses were used to adapt."""
    X, Y, g = data(a.files, a.stage)
    ids = np.unique(g)
    rows = []
    for seed in range(a.seeds):
        rng = np.random.default_rng(seed)
        rng.shuffle(ids)
        test_ids = set(ids[: len(ids) // 3])                   # fixed third held out for scoring
        pool = [k for k in ids if k not in test_ids]
        te = np.array([k in test_ids for k in g])
        for k in [0, 5, 10, 20, 50, 100, 200]:
            if k > len(pool):
                break
            chosen = set(pool[:k])
            tr = np.array([p in chosen for p in g])
            for mode in ["last_layer", "all_layers", "from_scratch"]:
                if k == 0 and mode != "last_layer":
                    continue
                if mode == "from_scratch":
                    norm = norm_from(X[tr], Y[tr])
                    model = fit(Net(X.shape[1]), norm, X[tr], Y[tr])
                else:
                    model, norm = load_model(a.model)
                    if k > 0:
                        params = model.head.parameters() if mode == "last_layer" else None
                        fit(model, norm, X[tr], Y[tr], epochs=200, lr=3e-4, params=params)
                r = evaluate(model, norm, X[te], Y[te])
                rows.append(dict(seed=seed, k=k, mode="zero_shot" if k == 0 else mode, **r))
                print(rows[-1])
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out, "- plot loc_mm and force_mae_n against k, one line per mode")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["fit", "test", "curve"]:
        p = sub.add_parser(name)
        p.add_argument("files", nargs="+")
        p.add_argument("--stage", default="fresh")
        p.add_argument("--save", default="base.pt"); p.add_argument("--model", default="base.pt")
        p.add_argument("--out", default="curve.csv"); p.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    {"fit": cmd_fit, "test": cmd_test, "curve": cmd_curve}[a.cmd](a)
