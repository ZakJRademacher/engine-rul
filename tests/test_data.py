"""Loader checks against the published C-MAPSS file sizes (readme.txt)."""

from pathlib import Path

import pytest

from engine_rul.data import COLUMNS, load_subset

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
needs_data = pytest.mark.skipif(
    not (RAW / "train_FD001.txt").exists(), reason="C-MAPSS files not in data/raw"
)


def test_column_names():
    assert len(COLUMNS) == 26
    assert COLUMNS[:5] == ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    assert COLUMNS[-1] == "sensor_21"


@needs_data
def test_fd001_shapes():
    train, test, rul = load_subset("FD001", RAW)
    assert train.shape == (20631, 26)
    assert test.shape == (13096, 26)
    assert train["unit"].nunique() == 100
    assert test["unit"].nunique() == 100
    assert len(rul) == 100


@needs_data
@pytest.mark.parametrize("subset,n_train,n_test", [
    # readme.txt says FD004 has 248 train / 249 test; the files (and the
    # published literature) have 249 / 248, so the readme has them swapped.
    ("FD002", 260, 259), ("FD003", 100, 100), ("FD004", 249, 248),
])
def test_engine_counts_match_readme(subset, n_train, n_test):
    train, test, rul = load_subset(subset, RAW)
    assert train["unit"].nunique() == n_train
    assert test["unit"].nunique() == n_test
    assert len(rul) == n_test


@needs_data
def test_cycles_count_up_from_one_per_engine():
    train, _, _ = load_subset("FD001", RAW)
    for _, engine in train.groupby("unit"):
        cycles = engine["cycle"].to_numpy()
        assert cycles[0] == 1
        assert (cycles[1:] - cycles[:-1] == 1).all()


@needs_data
def test_true_rul_is_indexed_by_test_unit():
    _, test, rul = load_subset("FD001", RAW)
    assert list(rul.index) == sorted(test["unit"].unique())
    assert rul.loc[1] == 112  # first line of RUL_FD001.txt
