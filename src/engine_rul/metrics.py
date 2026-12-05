"""The two scores reported for every model.

RMSE treats a prediction 10 cycles too early the same as 10 cycles too late.
The NASA score (Saxena et al., PHM08) does not: predicting more life than the
engine really has means it can fail in service, so late errors grow faster.
"""

import numpy as np


def _errors(pred, true) -> np.ndarray:
    # float64 so exp() on large errors stays accurate
    return np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)


def rmse(pred, true) -> float:
    """Root mean squared error, in cycles."""
    return float(np.sqrt(np.mean(_errors(pred, true) ** 2)))


def nasa_score(pred, true) -> float:
    """Sum over engines of exp(-d/13) - 1 if early (d < 0), exp(d/10) - 1 if late.

    d = predicted - true cycles left. Lower is better; 0 is perfect.
    """
    d = _errors(pred, true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13), np.exp(d / 10)) - 1))
