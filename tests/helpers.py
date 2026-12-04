"""Synthetic fixtures so tests never touch the network."""
import numpy as np
import pandas as pd

TEAMS = ["Chennai Super Kings", "Mumbai Indians", "Kolkata Knight Riders", "Delhi Daredevils",
         "Royal Challengers Bangalore", "Kings XI Punjab"]
VENUES = ["Eden Gardens", "Wankhede Stadium, Mumbai", "M.Chinnaswamy Stadium", "Feroz Shah Kotla"]


def fake_ipl_raw(n_per_season: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows, mid = [], 1000
    for season in range(2008, 2025):
        for i in range(n_per_season):
            t1, t2 = rng.choice(TEAMS, 2, replace=False)
            tw = rng.choice([t1, t2])
            win = None if (season == 2010 and i == 0) else rng.choice([t1, t2])
            mid += 1
            rows.append(dict(
                id=mid, season=season, city="X", date=f"{season}-04-{1 + i % 28:02d}",
                match_type="Final" if i == n_per_season - 1 else "League",
                player_of_match=f"Player {rng.integers(0, 8)}", venue=rng.choice(VENUES),
                team1=t1, team2=t2, toss_winner=tw, toss_decision=rng.choice(["bat", "field"]),
                winner=win, result="runs", result_margin=10.0, target_runs=150.0, target_overs=20.0,
                super_over="N", method=None, umpire1="U1", umpire2="U2"))
    return pd.DataFrame(rows)
