"""Load NASA C-MAPSS turbofan data.

Each file is space-separated text, one row per engine per flight cycle:
unit, cycle, three operating settings, then 21 sensor readings.
Training engines run until failure; test engines stop some time before it,
and RUL_FDxxx.txt gives the true cycles left for each test engine.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTINGS, *SENSORS]


def _read(path: Path) -> pd.DataFrame:
    # Lines end with trailing spaces; a regex separator ignores them.
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df.astype({"unit": int, "cycle": int})


RUL_CAP = 125


def add_rul_labels(train: pd.DataFrame, cap: int = RUL_CAP) -> pd.Series:
    """Cycles left before failure for every training row, capped at `cap`.

    Each training engine runs until it fails, so its last row has 0 cycles
    left. Returns a Series aligned with `train`'s index.
    """
    last_cycle = train.groupby("unit")["cycle"].transform("max")
    rul = (last_cycle - train["cycle"]).clip(upper=cap)
    return rul.rename("rul")


def load_subset(subset: str, root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Return (train, test, true_rul) for one subset such as "FD001".

    true_rul is indexed by test unit number (1-based, as in the files).
    """
    root = Path(root)
    train = _read(root / f"train_{subset}.txt")
    test = _read(root / f"test_{subset}.txt")
    rul_values = pd.read_csv(root / f"RUL_{subset}.txt", header=None).iloc[:, 0]
    rul = pd.Series(rul_values.to_numpy(), index=range(1, len(rul_values) + 1), name="rul")
    rul.index.name = "unit"
    return train, test, rul


# --- preparing model inputs ---------------------------------------------------

# The 14 sensors that change over an engine's life. Sensors 1, 5, 6, 10, 16, 18
# and 19 are (near-)constant in FD001, and the three operating settings only
# matter for the multi-condition subsets (FD002, FD004).
FEATURES = [f"sensor_{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
WINDOW = 30


class MinMaxScaler:
    """Scale each feature to 0..1 using statistics from the data it was fit on.

    Fit it on training engines only, then reuse it unchanged for validation,
    test and live data; values outside the training range may fall outside 0..1.
    """

    def fit(self, df: pd.DataFrame) -> "MinMaxScaler":
        self.min_ = df[FEATURES].min()
        span = df[FEATURES].max() - self.min_
        self.span_ = span.where(span > 0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out[FEATURES] = (df[FEATURES] - self.min_) / self.span_
        return out

    def to_dict(self) -> dict:
        """Plain numbers, so a server or browser can scale without pandas."""
        return {"features": FEATURES, "min": self.min_[FEATURES].tolist(),
                "span": self.span_[FEATURES].tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "MinMaxScaler":
        scaler = cls()
        scaler.min_ = pd.Series(d["min"], index=d["features"])
        scaler.span_ = pd.Series(d["span"], index=d["features"])
        return scaler


def _by_engine(df: pd.DataFrame):
    """Yield (unit, rows in cycle order) for each engine, ignoring input order."""
    ordered = df.sort_values(["unit", "cycle"])
    yield from ordered.groupby("unit", sort=True)


def make_windows(
    df: pd.DataFrame, labels: pd.Series, window: int = WINDOW
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every run of `window` consecutive cycles from each engine.

    Returns X (n, window, features) float32, y (n,) = cycles left at each
    window's last row, and units (n,) = which engine each window came from.
    Windows never cross from one engine into the next; engines shorter than
    `window` give no training windows.
    """
    xs, ys, us = [], [], []
    for unit, rows in _by_engine(df):
        if len(rows) < window:
            continue
        values = rows[FEATURES].to_numpy(np.float32)
        # (n - window + 1, features, window) -> (n - window + 1, window, features)
        xs.append(sliding_window_view(values, window, axis=0).transpose(0, 2, 1))
        ys.append(labels.loc[rows.index].to_numpy(np.float32)[window - 1:])
        us.append(np.full(len(rows) - window + 1, unit))
    if not xs:
        return (np.empty((0, window, len(FEATURES)), np.float32),
                np.empty(0, np.float32), np.empty(0, int))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(us)


def last_windows(df: pd.DataFrame, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """The final `window` cycles of each engine: what the model sees at test time.

    Engines shorter than `window` are padded at the front by repeating their
    first row (the engine's earliest, healthiest reading).
    """
    xs, us = [], []
    for unit, rows in _by_engine(df):
        values = rows[FEATURES].to_numpy(np.float32)[-window:]
        if len(values) < window:
            pad = np.repeat(values[:1], window - len(values), axis=0)
            values = np.concatenate([pad, values])
        xs.append(values)
        us.append(unit)
    return np.stack(xs), np.array(us)


def split_engines(
    units: np.ndarray, val_fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split engine ids into (train_units, val_units).

    Whole engines go to one side or the other, never individual windows:
    windows from one engine overlap by 29 of 30 cycles, so splitting windows
    would put near-copies of the answers into validation.
    """
    engines = np.random.default_rng(seed).permutation(np.unique(units))
    n_val = round(len(engines) * val_fraction)
    return np.sort(engines[n_val:]), np.sort(engines[:n_val])
