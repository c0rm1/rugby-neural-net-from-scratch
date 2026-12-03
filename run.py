"""Rebuild every number and figure from data/matches.csv (offline).   python run.py -> figures/, results.json"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rugbynn.features import FEATURES, build
from rugbynn.landscape import pca_directions, project, surface
from rugbynn.nn import MLP, Perceptron, sigmoid

ROOT = Path(__file__).parent; FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
NAVY, NIGHT, CHALK, ORANGE, BLUE, GREY = "#10223a", "#0c1522", "#e8edf5", "#ff5a1f", "#5aa9ff", "#8a97ab"
plt.rcParams.update({"figure.facecolor": NIGHT, "axes.facecolor": NAVY, "axes.edgecolor": GREY, "axes.labelcolor": CHALK,
                     "xtick.color": CHALK, "ytick.color": CHALK, "text.color": CHALK, "font.size": 11,
                     "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 160})
TRAIN_END, VAL_END = "2023-07-01", "2024-07-01"


def logloss(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def scores(p, y):
    return {"log_loss": round(logloss(p, y), 4), "brier": round(float(np.mean((p - y) ** 2)), 4), "accuracy": round(float(np.mean((p > .5) == y)), 4), "n": int(len(y))}


def main():
    m = pd.read_csv(ROOT / "data" / "matches.csv", parse_dates=["date"])
    f = build(m)
    played = f[f.home_win.notna() & (f.date >= "2008-07-01") & (f.n_home >= 3) & (f.n_away >= 3)]
    tr = played[played.date < TRAIN_END]; va = played[(played.date >= TRAIN_END) & (played.date < VAL_END)]; te = played[played.date >= VAL_END]
    mu, sd = tr[FEATURES].mean(), tr[FEATURES].std().replace(0, 1)
    Z = lambda d: ((d[FEATURES] - mu) / sd).to_numpy()
    Xtr, ytr, Xva, yva, Xte, yte = Z(tr), tr.home_win.to_numpy(), Z(va), va.home_win.to_numpy(), Z(te), te.home_win.to_numpy()

    # model selection on the validation season: hidden units
    sel = {}
    for h in (2, 4, 8, 16):
        net = MLP(len(FEATURES), h, seed=0); net.fit(Xtr, ytr, epochs=60, lr=0.1)
        sel[h] = logloss(net.forward(Xva), yva)
    H = min(sel, key=sel.get)
    net = MLP(len(FEATURES), H, seed=0)
    traj, hist = net.fit(Xtr, ytr, epochs=120, lr=0.1, X_val=Xva, y_val=yva)

    # baselines: home always wins at the training-set rate; Elo's own expectation; logistic regression (a 0-hidden-layer net)
    home_rate = ytr.mean()
    elo_p = lambda d: 1 / (1 + 10 ** (-(d.elo_diff + 60) / 400))
    lr_ = MLP(len(FEATURES), 1, seed=0)        # placeholder for structure; real logistic below
    w = np.zeros(len(FEATURES) + 1); A = np.c_[np.ones(len(Xtr)), Xtr]
    for _ in range(3000):
        w -= 0.1 * A.T @ (sigmoid(A @ w) - ytr) / len(ytr)
    logit = lambda X: sigmoid(np.c_[np.ones(len(X)), X] @ w)
    res = {"data": {"matches": int(len(m)), "train": int(len(tr)), "validation": int(len(va)), "test": int(len(te)),
                    "train_period": f"{tr.date.min().date()} to {tr.date.max().date()}", "test_period": f"{te.date.min().date()} to {te.date.max().date()}"},
           "hidden_units_by_val_logloss": {str(k): round(v, 4) for k, v in sel.items()}, "hidden_units": H,
           "test": {"MLP": scores(net.forward(Xte), yte), "Logistic regression": scores(logit(Xte), yte),
                    "Elo expectation": scores(elo_p(te).to_numpy(), yte), "Home always (rate)": scores(np.full(len(yte), home_rate), yte)},
           "home_win_rate_train": round(float(home_rate), 4)}
    # European games only (the Champions Cup is what the video is about)
    eu = te.comp.isin(["Champions Cup", "Challenge Cup"]).to_numpy()
    res["test_european"] = {"MLP": scores(net.forward(Xte[eu]), yte[eu]), "Elo expectation": scores(elo_p(te[eu]).to_numpy(), yte[eu])}

    # Round 2 of the 2026-27 Champions Cup
    fx = f[(f.comp == "Champions Cup") & f.home_score.isna() & (f["round"] == 2) & (f.date >= "2026-12-01")]
    fx = fx.assign(p_home=net.forward(Z(fx))).sort_values("date")
    res["round2"] = [{"date": str(r.date.date()), "home": r.home, "away": r.away, "p_home_win": round(float(r.p_home), 3),
                      "elo_home": round(r.elo_home), "elo_away": round(r.elo_away)} for r in fx.itertuples()]

    # ---- figures ----
    # 1. the loss landscape with the descent path (headline)
    d1, d2, var = pca_directions(traj); centre = traj[-1]
    px, py = project(traj, centre, d1, d2)
    span = (max(abs(px).max() * 1.4, 1e-3), max(abs(py).max() * 1.4, 1e-3))
    a, b, S = surface(net, Xtr, ytr, d1, d2, centre, span)
    path_loss = []
    for t in traj:
        net.set(centre + project(t[None], centre, d1, d2)[0][0] * d1 + project(t[None], centre, d1, d2)[1][0] * d2); path_loss.append(net.loss(Xtr, ytr))
    net.set(centre)
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    fig = plt.figure(figsize=(10, 7.5)); ax = fig.add_subplot(111, projection="3d"); ax.set_facecolor(NIGHT)
    A_, B_ = np.meshgrid(a, b)
    ax.plot_surface(A_, B_, S, cmap="magma_r", alpha=.85, linewidth=0, antialiased=True)
    ax.plot(px, py, np.array(path_loss) + .002, color=BLUE, lw=2.5, zorder=10)
    ax.scatter([px[0]], [py[0]], [path_loss[0] + .002], color=CHALK, s=50, zorder=11); ax.scatter([0], [0], [path_loss[-1] + .002], color=ORANGE, s=90, marker="*", zorder=11)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.06, 0.13, 0.23, 1)); axis.label.set_color(CHALK)
    ax.set_xlabel(f"direction 1 ({var[0]:.0%} of the path)"); ax.set_ylabel(f"direction 2 ({var[1]:.0%})"); ax.set_zlabel("training loss")
    ax.set_title(f"The loss landscape of a {len(FEATURES)}-{H}-1 rugby net, and the way gradient descent walked down it", pad=12)
    ax.view_init(elev=32, azim=-58); fig.tight_layout(); fig.savefig(FIG / "loss_landscape.png"); plt.close(fig)
    res["landscape"] = {"path_variance_in_plane": [round(float(v), 3) for v in var], "start_loss": round(path_loss[0], 4), "end_loss": round(path_loss[-1], 4)}
    # contour version (cleaner for slides)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    cs = ax.contourf(A_, B_, S, 30, cmap="magma_r"); fig.colorbar(cs, ax=ax, label="training loss")
    ax.plot(px, py, color=BLUE, lw=2); ax.scatter([px[0]], [py[0]], color=CHALK, zorder=5, label="start (random weights)"); ax.scatter([0], [0], marker="*", s=200, color=ORANGE, zorder=5, label="end")
    ax.set_xlabel("direction 1"); ax.set_ylabel("direction 2"); ax.legend(loc="upper right"); ax.set_title("Top-down: the descent path")
    fig.tight_layout(); fig.savefig(FIG / "loss_contour.png"); plt.close(fig)
    # 2. learning curves
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(hist[:, 0], color=ORANGE, lw=2, label="training"); ax.plot(hist[:, 1], color=BLUE, lw=2, label="validation (2023-24)")
    ax.axhline(logloss(np.full(len(yva), home_rate), yva), color=GREY, ls=":", label="home-rate baseline (val)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy"); ax.legend(); ax.grid(color=GREY, alpha=.15); ax.set_title("Learning")
    fig.tight_layout(); fig.savefig(FIG / "learning_curve.png"); plt.close(fig)
    # 3. Round 2 predictions
    fig, ax = plt.subplots(figsize=(9, 6)); y = np.arange(len(fx))[::-1]
    for yi, r in zip(y, fx.itertuples()):
        ax.barh(yi, r.p_home, color=ORANGE, height=.6); ax.barh(yi, 1 - r.p_home, left=r.p_home, color=BLUE, height=.6)
        ax.text(.01, yi, f"{r.home} {r.p_home:.0%}", va="center", fontsize=9, color=NIGHT, fontweight="bold")
        ax.text(.99, yi, f"{1 - r.p_home:.0%} {r.away}", va="center", ha="right", fontsize=9, color=NIGHT, fontweight="bold")
    ax.axvline(.5, color=CHALK, lw=.8); ax.set_yticks([]); ax.set_xlim(0, 1); ax.set_xticks([])
    ax.set_title("Champions Cup Round 2 (11-13 Dec): the net's home-win probabilities"); fig.tight_layout(); fig.savefig(FIG / "round2.png"); plt.close(fig)
    # 4. exam corner: XOR
    Xx = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float); yx = np.array([0, 1, 1, 0], float)
    per_ok = Perceptron(2).fit(Xx, yx)
    xnet = MLP(2, 2, seed=3, l2=0); xnet.fit(Xx * 2 - 1, yx, epochs=3000, lr=0.5, batch=4)
    res["xor"] = {"perceptron_converged": per_ok, "mlp_predictions": xnet.forward(Xx * 2 - 1).round(3).tolist()}
    (ROOT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps({k: res[k] for k in ("data", "hidden_units_by_val_logloss", "test", "test_european", "xor", "landscape")}, indent=1))
    for r in res["round2"]:
        print(f"{r['home']:>22} {r['p_home_win']:.0%}  v  {r['away']}")


if __name__ == "__main__":
    main()
