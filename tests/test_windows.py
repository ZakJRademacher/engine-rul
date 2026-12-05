"""Checks for feature choice, scaling, windows and the by-engine split."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine_rul.data import (
    FEATURES,
    MinMaxScaler,
    add_rul_labels,
    last_windows,
    load_subset,
    make_windows,
    split_engines,
)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
needs_data = pytest.mark.skipif(
    not (RAW / "train_FD001.txt").exists(), reason="C-MAPSS files not in data/raw"
)


def toy(lengths: dict[int, int]) -> pd.DataFrame:
    """Engines with the given lengths; every feature = 10*unit + cycle."""
    rows = []
    for unit, n in lengths.items():
        for cycle in range(1, n + 1):
            rows.append({"unit": unit, "cycle": cycle,
                         **{f: 10.0 * unit + cycle for f in FEATURES}})
    return pd.DataFrame(rows)


# --- scaling -----------------------------------------------------------------

def test_scaler_maps_fit_data_to_0_1():
    df = toy({1: 5, 2: 3})
    scaled = MinMaxScaler().fit(df).transform(df)
    assert scaled[FEATURES].min().min() == 0.0
    assert scaled[FEATURES].max().max() == 1.0


def test_scaler_uses_fit_statistics_on_new_data():
    fit_on = toy({1: 5})               # feature values 11..15
    new = toy({3: 1})                  # feature value 31
    scaled = MinMaxScaler().fit(fit_on).transform(new)
    assert scaled[FEATURES[0]].iloc[0] == pytest.approx((31 - 11) / (15 - 11))


def test_scaler_leaves_ids_alone():
    df = toy({1: 4})
    scaled = MinMaxScaler().fit(df).transform(df)
    assert scaled["unit"].tolist() == df["unit"].tolist()
    assert scaled["cycle"].tolist() == df["cycle"].tolist()


# --- training windows --------------------------------------------------------

def test_windows_slide_one_cycle_at_a_time():
    df = toy({1: 5})
    X, y, units = make_windows(df, add_rul_labels(df, cap=1000), window=3)
    assert X.shape == (3, 3, len(FEATURES))
    assert X[0, :, 0].tolist() == [11, 12, 13]
    assert X[2, :, 0].tolist() == [13, 14, 15]
    # label = cycles left at the window's LAST row
    assert y.tolist() == [2, 1, 0]
    assert units.tolist() == [1, 1, 1]


def test_windows_never_cross_engines():
    df = toy({1: 4, 2: 2, 3: 3})       # engine 2 is shorter than the window
    X, y, units = make_windows(df, add_rul_labels(df), window=3)
    assert len(X) == (4 - 3 + 1) + 0 + (3 - 3 + 1)
    for window, unit in zip(X[:, :, 0], units):
        assert all(10 * unit < v <= 10 * unit + 9 for v in window)


def test_windows_ignore_row_order():
    df = toy({1: 5, 2: 4})
    shuffled = df.sample(frac=1, random_state=0)
    a = make_windows(df, add_rul_labels(df), window=3)
    b = make_windows(shuffled, add_rul_labels(shuffled), window=3)
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left, right)


# --- test-time windows -------------------------------------------------------

def test_last_window_is_the_final_cycles():
    X, units = last_windows(toy({1: 5, 2: 4}), window=3)
    assert X.shape == (2, 3, len(FEATURES))
    assert X[0, :, 0].tolist() == [13, 14, 15]
    assert X[1, :, 0].tolist() == [22, 23, 24]
    assert units.tolist() == [1, 2]


def test_short_engine_is_padded_with_its_first_row():
    X, _ = last_windows(toy({1: 2}), window=4)
    assert X[0, :, 0].tolist() == [11, 11, 11, 12]


# --- by-engine split ---------------------------------------------------------

def test_split_is_by_engine_and_covers_everyone():
    units = np.arange(1, 101)
    train, val = split_engines(units, val_fraction=0.2, seed=0)
    assert set(train).isdisjoint(val)
    assert set(train) | set(val) == set(units)
    assert len(val) == 20


def test_split_is_repeatable_and_seed_dependent():
    units = np.arange(1, 101)
    assert list(split_engines(units, 0.2, seed=0)[1]) == list(split_engines(units, 0.2, seed=0)[1])
    assert set(split_engines(units, 0.2, seed=0)[1]) != set(split_engines(units, 0.2, seed=1)[1])


# --- real data ---------------------------------------------------------------

@needs_data
def test_dropped_sensors_are_flat_and_kept_ones_are_not():
    train, _, _ = load_subset("FD001", RAW)
    sensors = [c for c in train.columns if c.startswith("sensor_")]
    std = train[sensors].std()
    dropped = [s for s in sensors if s not in FEATURES]
    assert (std[dropped] < 0.01).all()
    assert (std[FEATURES] > 0.01).all()


@needs_data
def test_fd001_window_counts():
    train, test, _ = load_subset("FD001", RAW)
    X, y, units = make_windows(train, add_rul_labels(train), window=30)
    # every engine gives (length - 29) windows: 20,631 rows - 100 * 29
    assert X.shape == (17731, 30, 14)
    assert X.dtype == np.float32
    Xt, test_units = last_windows(test, window=30)
    assert Xt.shape == (100, 30, 14)
    assert test_units.tolist() == list(range(1, 101))


def test_scaler_round_trips_through_a_dict():
    df = toy({1: 5, 2: 3})
    scaler = MinMaxScaler().fit(df)
    again = MinMaxScaler.from_dict(scaler.to_dict())
    pd.testing.assert_frame_equal(scaler.transform(df), again.transform(df))
