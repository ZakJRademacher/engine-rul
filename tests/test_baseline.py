"""Checks for the hand-made window features the baseline uses."""

import numpy as np
import pytest

from engine_rul.baseline import window_features


def test_features_are_last_mean_slope_per_sensor():
    # one window, 5 cycles, 2 sensors: a rising line and a constant
    X = np.array([[[0, 7], [2, 7], [4, 7], [6, 7], [8, 7]]], dtype=np.float32)
    f = window_features(X)
    assert f.shape == (1, 6)
    last, mean, slope = f[0, :2], f[0, 2:4], f[0, 4:]
    assert last.tolist() == [8, 7]
    assert mean.tolist() == [4, 7]
    assert slope == pytest.approx([2, 0])   # +2 per cycle, flat


def test_slope_ignores_offset():
    t = np.arange(30, dtype=np.float32)
    X = np.stack([np.stack([t * -0.5 + 100], axis=1)])
    assert window_features(X)[0, 2] == pytest.approx(-0.5)


def test_scores_leave_out_nasa_when_asked():
    from engine_rul.baseline import scores
    assert set(scores([1, 2], [1, 2], nasa=False)) == {"rmse"}
    assert set(scores([1, 2], [1, 2])) == {"rmse", "nasa"}


def test_summarise_gives_mean_and_spread():
    from engine_rul.baseline import summarise
    s = summarise([{"rmse": 12.0}, {"rmse": 14.0}])
    assert s == {"rmse": {"mean": 13.0, "std": 1.0}}
