import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from rugbynn.features import build
from rugbynn.landscape import pca_directions
from rugbynn.nn import MLP, Perceptron, numeric_grad


def test_backprop_matches_finite_differences():
    rng = np.random.default_rng(0); X = rng.normal(size=(30, 4)); y = (rng.random(30) > .5).astype(float)
    net = MLP(4, 3, seed=1, l2=1e-2); net.forward(X); gW1, gb1, gW2, gb2 = net.backward(y)
    analytic = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2])
    assert np.allclose(analytic, numeric_grad(net, X, y), atol=1e-6)


def test_perceptron_learns_and_but_not_xor_and_mlp_learns_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    assert Perceptron(2).fit(X, np.array([0, 0, 0, 1.0]))
    assert not Perceptron(2).fit(X, np.array([0, 1, 1, 0.0]))
    net = MLP(2, 2, seed=3, l2=0); net.fit(X * 2 - 1, np.array([0, 1, 1, 0.0]), epochs=3000, lr=0.5, batch=4)
    assert ((net.forward(X * 2 - 1) > .5) == np.array([0, 1, 1, 0])).all()


def test_features_use_only_the_past():
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-01-08", "2020-01-15"], utc=True), "comp": "URC",
                      "home": ["A", "A", "B"], "away": ["B", "B", "A"], "home_score": [40, 40, np.nan], "away_score": [0, 0, np.nan],
                      "home_tries": [6, 6, 0], "away_tries": [0, 0, 0]})
    f = build(d)
    assert f.elo_diff.iloc[0] == 0 and f.form_diff.iloc[0] == 0          # nothing known before the first game
    assert f.elo_diff.iloc[1] > 0 and f.form_diff.iloc[1] == 80          # A +40, B -40 after game 1
    assert np.isnan(f.home_win.iloc[2]) and f.elo_diff.iloc[2] < 0         # fixture: B at home, rated lower


def test_pca_directions_are_orthonormal():
    rng = np.random.default_rng(0); traj = np.cumsum(rng.normal(size=(50, 10)), 0)
    d1, d2, var = pca_directions(traj)
    assert abs(d1 @ d1 - 1) < 1e-9 and abs(d1 @ d2) < 1e-9 and var[0] >= var[1]
