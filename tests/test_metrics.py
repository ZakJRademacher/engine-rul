"""Hand-worked checks for the two scores we report."""

import math

import numpy as np
import pytest

from engine_rul.metrics import nasa_score, rmse


def test_rmse_by_hand():
    # errors 0 and -3 -> sqrt((0 + 9) / 2)
    assert rmse([10, 20], [10, 23]) == pytest.approx(math.sqrt(4.5))


def test_rmse_perfect_is_zero():
    assert rmse([5, 7, 9], [5, 7, 9]) == 0.0


def test_nasa_score_perfect_is_zero():
    assert nasa_score([30, 60], [30, 60]) == 0.0


def test_nasa_late_by_10_costs_e_minus_1():
    # predicted 10 cycles MORE life than the engine had: exp(10/10) - 1
    assert nasa_score([60], [50]) == pytest.approx(math.e - 1)


def test_nasa_early_by_13_costs_e_minus_1():
    # predicted 13 cycles LESS life than the engine had: exp(13/13) - 1
    assert nasa_score([37], [50]) == pytest.approx(math.e - 1)


def test_nasa_punishes_late_more_than_early():
    late = nasa_score([60], [50])    # 10 too late
    early = nasa_score([40], [50])   # 10 too early: exp(10/13) - 1
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late > early


def test_nasa_score_is_a_sum_over_engines():
    assert nasa_score([60, 37, 50], [50, 50, 50]) == pytest.approx(2 * (math.e - 1))


def test_inputs_can_be_arrays_of_float32():
    pred = np.array([60.0], dtype=np.float32)
    true = np.array([50.0], dtype=np.float32)
    assert nasa_score(pred, true) == pytest.approx(math.e - 1, rel=1e-6)
