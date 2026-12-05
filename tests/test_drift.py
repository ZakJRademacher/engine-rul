"""Hand-worked checks for the drift measures."""

import math

import numpy as np
import pytest

from engine_rul.drift import DriftReference, out_of_range_share, psi, psi_status


def test_psi_by_hand():
    # (0.25 - 0.5) ln(0.25/0.5) + (0.75 - 0.5) ln(0.75/0.5)
    expected = -0.25 * math.log(0.5) + 0.25 * math.log(1.5)
    assert psi([0.5, 0.5], [0.25, 0.75]) == pytest.approx(expected)   # about 0.2747


def test_psi_identical_is_zero():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0)


def test_psi_survives_an_empty_bin():
    assert math.isfinite(psi([0.5, 0.5], [1.0, 0.0]))


@pytest.mark.parametrize("value,status", [(0.05, "stable"), (0.1, "moderate"),
                                          (0.2, "moderate"), (0.25, "major"), (1.3, "major")])
def test_status_thresholds(value, status):
    assert psi_status(value) == status


def test_same_distribution_is_stable():
    rng = np.random.default_rng(0)
    ref = DriftReference().fit(rng.random((20_000, 3)))
    report = ref.check(rng.random((5_000, 3)))
    assert report["status"] == "stable"
    assert report["max_psi"] < 0.01


def test_shifted_feature_is_named():
    rng = np.random.default_rng(0)
    ref = DriftReference(names=["a", "b", "c"]).fit(rng.random((20_000, 3)))
    incoming = rng.random((5_000, 3))
    incoming[:, 1] += 0.5                                  # feature "b" moves
    report = ref.check(incoming)
    assert report["status"] == "major"
    assert report["worst_feature"] == "b"


def test_repeated_values_do_not_break_bins():
    ref = DriftReference().fit(np.repeat([[1.0], [2.0]], 500, axis=0))
    assert ref.check(np.repeat([[1.0], [2.0]], 50, axis=0))["max_psi"] == pytest.approx(0.0)


def test_round_trips_through_a_dict():
    rng = np.random.default_rng(0)
    ref = DriftReference(names=["a", "b"]).fit(rng.random((1000, 2)))
    again = DriftReference.from_dict(ref.to_dict())
    x = rng.random((300, 2))
    assert again.check(x) == ref.check(x)


def test_out_of_range_share_by_hand():
    window = np.array([[0.5, 0.5], [1.2, 0.5], [-0.2, 0.5], [1.05, 0.5]])
    # 8 readings; 1.2 and -0.2 are outside [-0.1, 1.1]; 1.05 is inside
    assert out_of_range_share(window, margin=0.1) == pytest.approx(2 / 8)


def test_status_is_decided_on_the_unrounded_psi(monkeypatch):
    # 0.24998 is moderate; rounding to 4 places first would make it 0.25, major.
    import engine_rul.drift as drift
    ref = DriftReference(["a"]).fit(np.arange(100.0)[:, None])
    monkeypatch.setattr(drift, "psi", lambda expected, actual: 0.24998)
    assert ref.check(np.arange(100.0)[:, None])["status"] == "moderate"
