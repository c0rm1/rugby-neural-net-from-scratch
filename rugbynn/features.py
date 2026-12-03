"""Pre-match features, computed strictly from matches played before kick-off (no leakage).

elo_diff      home Elo - away Elo, one rating per club across every competition (K = 24, margin-weighted)
form_diff     mean points margin over each club's last 5 matches, home minus away
tries_diff    mean (tries for - tries against) over the last 5, home minus away
rest_diff     days since each club last played (capped at 21), home minus away
european      1 for Champions Cup / Challenge Cup matches
cross_league  1 when the two clubs' main leagues differ (an Irish province at a French club, say)
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

FEATURES = ["elo_diff", "form_diff", "tries_diff", "rest_diff", "european", "cross_league"]
LEAGUES = {"URC", "Premiership", "Top 14", "Super Rugby", "Currie Cup"}


def build(matches: pd.DataFrame, k: float = 24.0, hfa: float = 60.0, start: float = 1500.0) -> pd.DataFrame:
    m = matches.sort_values("date").reset_index(drop=True).copy()
    elo = defaultdict(lambda: start); last = {}; hist = defaultdict(lambda: deque(maxlen=5)); league = {}
    rows = []
    for r in m.itertuples():
        h, a = r.home, r.away
        def form(t, i):
            q = hist[t]; return np.mean([x[i] for x in q]) if q else 0.0
        rest = lambda t: min((r.date - last[t]).days, 21) if t in last else 21
        lh, la = league.get(h), league.get(a)
        rows.append({"elo_diff": elo[h] - elo[a], "form_diff": form(h, 0) - form(a, 0), "tries_diff": form(h, 1) - form(a, 1),
                     "rest_diff": rest(h) - rest(a), "european": float(r.comp in ("Champions Cup", "Challenge Cup")),
                     "cross_league": float(lh is not None and la is not None and lh != la),
                     "elo_home": elo[h], "elo_away": elo[a], "n_home": len(hist[h]), "n_away": len(hist[a])})
        if pd.isna(r.home_score) or pd.isna(r.away_score):
            continue                                   # a fixture: features only, nothing to learn from yet
        margin = r.home_score - r.away_score
        exp = 1 / (1 + 10 ** (-(elo[h] + hfa - elo[a]) / 400))
        res = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        mult = np.log(abs(margin) + 1) * 2.2 / ((elo[h] - elo[a]) * 0.001 + 2.2) if margin else 1.0
        d = k * mult * (res - exp); elo[h] += d; elo[a] -= d
        hist[h].append((margin, r.home_tries - r.away_tries)); hist[a].append((-margin, r.away_tries - r.home_tries))
        last[h] = last[a] = r.date
        if r.comp in LEAGUES:
            league[h] = league[a] = r.comp
    f = pd.DataFrame(rows)
    out = pd.concat([m, f], axis=1)
    out["home_win"] = np.where(out.home_score > out.away_score, 1.0, np.where(out.home_score < out.away_score, 0.0, np.nan))
    return out
