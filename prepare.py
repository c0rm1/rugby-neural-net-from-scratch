"""Flatten the rugby-data JSON (github.com/transientlunatic/rugby-data) into one match table.

    git clone --depth 1 https://github.com/transientlunatic/rugby-data ../rugby-data
    python prepare.py ../rugby-data        # -> data/matches.csv (committed, so run.py works without the clone)
"""
import json
import sys
from pathlib import Path

import pandas as pd

COMPS = {"celtic": "URC", "premiership": "Premiership", "top14": "Top 14", "euro-champions": "Champions Cup",
         "euro-challenge": "Challenge Cup", "super-rugby": "Super Rugby", "currie-cup": "Currie Cup"}


def tries(side):
    return sum(1 for s in side.get("scores", []) if s.get("type") in ("Try", "Penalty try"))


def main(src):
    rows = []
    for f in sorted(Path(src, "json").glob("*.json")):
        stem = f.stem; comp = next((v for k, v in COMPS.items() if stem.startswith(k + "-")), None)
        if comp is None:
            continue
        season = stem[-9:]
        d = json.loads(f.read_text())
        for m in ([{k: d[k].get(i) for k in d} for i in d["date"]] if isinstance(d, dict) else d):
            if not isinstance(m, dict) or not isinstance(m.get("home"), dict) or "team" not in m["home"]:
                continue
            h, a = m["home"], m["away"]
            rows.append({"date": m.get("date"), "comp": comp, "season": season, "round": m.get("round"), "round_type": m.get("round_type"),
                         "home": h["team"], "away": a["team"], "home_score": h.get("score"), "away_score": a.get("score"),
                         "home_tries": tries(h), "away_tries": tries(a), "stadium": m.get("stadium")})
    df = pd.DataFrame(rows); df["date"] = pd.to_datetime(df.date, utc=True, errors="coerce", format="ISO8601")
    df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates(["date", "home", "away"])
    Path("data").mkdir(exist_ok=True); df.to_csv("data/matches.csv", index=False)
    print(len(df), "matches", df.date.min().date(), "to", df.date.max().date()); print(df.groupby("comp").size())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../rugby-data")
