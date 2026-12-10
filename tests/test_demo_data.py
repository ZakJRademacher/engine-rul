"""Which test engines the demo shows: picked by a rule written down before looking."""

import pandas as pd

from engine_rul.demo_data import pick_demo_units


def engines(lives: dict[int, tuple[int, int]]):
    """unit -> (flights logged, NASA's answer) as a test frame and answer series."""
    rows = [{"unit": u, "cycle": c} for u, (logged, _) in lives.items() for c in range(1, logged + 1)]
    return pd.DataFrame(rows), pd.Series({u: rul for u, (_, rul) in lives.items()})


def test_picks_the_eligible_engine_nearest_each_lifetime_percentile():
    # Lifetimes 100..1000 in steps of 100 (units 1..10); all have 100+ flights logged
    # except unit 1. Percentiles of all ten lifetimes (linear):
    # 10th 190, 30th 370, 50th 550, 70th 730, 90th 910.
    lives = {u: (100 if u > 1 else 50, u * 100 - (100 if u > 1 else 50)) for u in range(1, 11)}
    test_df, rul = engines(lives)
    # 190 -> 200 (unit 2); 370 -> 400 (unit 4); 550 -> tie 500/600 -> lower unit 5;
    # 730 -> 700 (unit 7); 910 -> 900 (unit 9)
    assert pick_demo_units(test_df, rul) == [2, 4, 5, 7, 9]


def test_never_repeats_an_engine():
    # Only two eligible engines for five percentiles: each is used once at most.
    lives = {1: (150, 10), 2: (150, 20), 3: (40, 5), 4: (40, 300), 5: (40, 600)}
    test_df, rul = engines(lives)
    picked = pick_demo_units(test_df, rul)
    assert sorted(picked) == [1, 2] and len(set(picked)) == len(picked)
