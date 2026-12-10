"""Checks for the conformal prediction ranges."""

import numpy as np
import pytest

from engine_rul.uncertainty import BinnedConformal, conformal_quantile, coverage


# --- the finite-sample quantile ------------------------------------------------

def test_quantile_rank_by_hand():
    scores = np.arange(1, 10)            # 1..9, n = 9
    # level 0.8 -> rank ceil((9 + 1) * 0.8) = 8 -> 8th smallest = 8
    assert conformal_quantile(scores, 0.8) == 8
    # level 0.5 -> rank ceil(10 * 0.5) = 5 -> 5
    assert conformal_quantile(scores, 0.5) == 5


def test_quantile_rank_rounds_up():
    # n = 9, level 0.85 -> (n + 1) * 0.85 = 8.5 -> rank 9 -> largest
    assert conformal_quantile(np.arange(1, 10), 0.85) == 9


def test_quantile_too_few_points_gives_infinity():
    # n = 3, level 0.9 -> rank ceil(4 * 0.9) = 4 > n: no finite range is valid
    assert conformal_quantile(np.array([1.0, 2.0, 3.0]), 0.9) == np.inf


def test_quantile_ignores_input_order():
    rng = np.random.default_rng(0)
    s = rng.random(50)
    assert conformal_quantile(s, 0.9) == conformal_quantile(rng.permutation(s), 0.9)


# --- coverage ----------------------------------------------------------------

def test_coverage_counts_inclusive_bounds():
    lo, hi = np.array([0, 10, 20]), np.array([5, 15, 25])
    assert coverage(lo, hi, np.array([5, 9, 22])) == pytest.approx(2 / 3)


# --- binned ranges -----------------------------------------------------------

def noisy(n, seed):
    """Predictions with noise that grows with the prediction, like real RUL errors."""
    rng = np.random.default_rng(seed)
    pred = rng.uniform(0, 125, n)
    true = pred + rng.normal(0, 2 + 0.1 * pred, n)
    return pred, true


def test_ranges_hit_the_target_coverage_on_fresh_data():
    cal = BinnedConformal(alpha=0.1, edges=(50, 100)).fit(*noisy(6000, seed=0))
    pred, true = noisy(20000, seed=1)
    lo, hi = cal.interval(pred)
    assert coverage(lo, hi, true) == pytest.approx(0.9, abs=0.02)


def test_ranges_are_narrower_where_errors_are_smaller():
    cal = BinnedConformal(alpha=0.1, edges=(50, 100)).fit(*noisy(6000, seed=0))
    lo, hi = cal.interval(np.array([20.0, 110.0]))
    assert (hi - lo)[0] < (hi - lo)[1]


def test_lower_bound_never_below_zero():
    cal = BinnedConformal(alpha=0.1, edges=(50,)).fit(*noisy(2000, seed=0))
    lo, _ = cal.interval(np.array([0.0, 1.0]))
    assert (lo >= 0).all()


def test_ranges_can_be_lopsided():
    # truth is always 0..10 ABOVE the prediction: the range should sit above it
    rng = np.random.default_rng(0)
    pred = rng.uniform(20, 40, 3000)
    cal = BinnedConformal(alpha=0.1, edges=()).fit(pred, pred + rng.uniform(0, 10, 3000))
    lo, hi = cal.interval(np.array([30.0]))
    assert lo[0] >= 30.0 and hi[0] <= 41.0


def test_round_trips_through_a_dict():
    cal = BinnedConformal(alpha=0.1, edges=(50, 100)).fit(*noisy(3000, seed=0))
    again = BinnedConformal.from_dict(cal.to_dict())
    pred = np.array([10.0, 70.0, 120.0])
    np.testing.assert_array_equal(cal.interval(pred), again.interval(pred))


def test_wilson_interval_by_hand():
    from engine_rul.uncertainty import wilson_interval
    # 90 of 100: centre (0.9 + 1.96^2/200) / (1 + 1.96^2/100) = 0.8852,
    # half-width 1.96 * sqrt(0.0009 + 1.96^2/40000) / 1.038416 = 0.0596
    lo, hi = wilson_interval(90, 100)
    assert lo == pytest.approx(0.8256, abs=1e-4)
    assert hi == pytest.approx(0.9448, abs=1e-4)


def test_three_way_split_keeps_engines_apart():
    from engine_rul.uncertainty import split_three_ways
    units = np.arange(1, 101)
    train, val, calib = split_three_ways(units, seed=0)
    assert len(val) == 20 and len(calib) == 15 and len(train) == 65
    assert set(train).isdisjoint(val) and set(train).isdisjoint(calib)
    assert set(val).isdisjoint(calib)
    assert set(train) | set(val) | set(calib) == set(units)


def test_validation_engines_match_the_earlier_two_way_split():
    from engine_rul.data import split_engines
    from engine_rul.uncertainty import split_three_ways
    units = np.arange(1, 101)
    assert list(split_three_ways(units, seed=1)[1]) == list(split_engines(units, 0.2, seed=1)[1])


def test_infinite_edges_survive_strict_json():
    # Two points in a band: the 90% rank is past n, so that band's range is unbounded.
    cal = BinnedConformal(alpha=0.1, edges=(50,)).fit(
        np.array([10.0, 20.0, 60.0, 70.0]), np.array([12.0, 18.0, 65.0, 66.0]))
    assert cal.high_[0] == np.inf and cal.low_[0] == -np.inf
    import json
    text = json.dumps(cal.to_dict(), allow_nan=False)        # raises on Infinity
    back = BinnedConformal.from_dict(json.loads(text))
    lo, hi = back.interval(np.array([30.0]))
    assert lo[0] == 0 and hi[0] == np.inf



def test_held_counts_only_the_low_end_beyond_the_ceiling():
    from engine_rul.uncertainty import held
    # guess 30: full range 20-40, truth 45 is outside.
    # guess 120 (beyond 100): only "at least 90" is claimed, so truth 300 counts as held.
    out = held(np.array([20.0, 90.0]), np.array([40.0, 200.0]),
               np.array([30.0, 120.0]), np.array([45.0, 300.0]))
    assert out.tolist() == [False, True]
    # and beyond the ceiling a truth under the low end is a miss
    assert held(np.array([90.0]), np.array([200.0]), np.array([120.0]), np.array([80.0])).tolist() == [False]

def test_calibration_uses_validation_and_calibration_engines_only():
    import pandas as pd

    from engine_rul.data import FEATURES, MinMaxScaler
    from engine_rul.uncertainty import calibration_set, split_three_ways
    rng = np.random.default_rng(0)
    rows = [{"unit": u, "cycle": c, **{f: rng.random() for f in FEATURES}}
            for u in range(1, 101) for c in range(1, 161)]
    train_df = pd.DataFrame(rows)
    train, val, calib = split_three_ways(train_df["unit"].to_numpy(), seed=0)
    scaler = MinMaxScaler().fit(train_df[train_df["unit"].isin(train)])
    X, y, units = calibration_set(train_df, scaler, seed=0)
    assert set(units) == set(val) | set(calib)          # 35 engines, none used for training
    assert set(units).isdisjoint(train)
    assert len(X) == 35 * (160 - 30 + 1)               # 131 windows of 30 from 160 cycles each
    # first window ends at cycle 30 with 130 left: uncapped (training labels stop at 125)
    assert y.max() == 130 and y.min() == 0


def test_in_reach_error_spread_ignores_guesses_beyond_the_ceiling():
    from engine_rul.uncertainty import in_reach_error_sd
    # in reach: errors 12-10 = +2 and 16-20 = -4 -> mean -1, deviations 3 and 3 -> sd 3.0
    # the guess of 150 is beyond the ceiling and must not count
    assert in_reach_error_sd(np.array([10.0, 20.0, 150.0]), np.array([12.0, 16.0, 0.0])) == 3.0
