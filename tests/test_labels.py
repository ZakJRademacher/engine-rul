"""Hand-worked checks for the remaining-useful-life labels."""

from pathlib import Path

import pandas as pd
import pytest

from engine_rul.data import add_rul_labels, load_subset


def toy_fleet() -> pd.DataFrame:
    # Engine 1 fails after 5 cycles, engine 2 after 3. Rows are shuffled on
    # purpose: real code must not rely on row order.
    rows = [(2, 2), (1, 1), (1, 2), (2, 1), (1, 3), (1, 4), (2, 3), (1, 5)]
    return pd.DataFrame(rows, columns=["unit", "cycle"], index=list("abcdefgh"))


def test_uncapped_counts_down_to_zero_per_engine():
    labels = add_rul_labels(toy_fleet(), cap=1000)
    # engine 1: cycles 1..5 -> 4,3,2,1,0 ; engine 2: cycles 1..3 -> 2,1,0
    expected = {"a": 1, "b": 4, "c": 3, "d": 2, "e": 2, "f": 1, "g": 0, "h": 0}
    assert labels.to_dict() == expected


def test_cap_flattens_early_life():
    labels = add_rul_labels(toy_fleet(), cap=3)
    # engine 1's first row (4 left) is capped to 3; nothing else changes
    assert labels["b"] == 3
    assert labels["c"] == 3
    assert labels["h"] == 0


def test_labels_align_with_input_index():
    df = toy_fleet()
    assert list(add_rul_labels(df).index) == list(df.index)


RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.mark.skipif(not (RAW / "train_FD001.txt").exists(), reason="no data")
def test_fd001_label_range():
    train, _, _ = load_subset("FD001", RAW)
    labels = add_rul_labels(train)
    assert labels.max() == 125
    assert labels.min() == 0
    assert (labels == 0).sum() == 100  # one failure row per engine
