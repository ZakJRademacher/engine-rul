"""Load NASA C-MAPSS turbofan data.

Each file is space-separated text, one row per engine per flight cycle:
unit, cycle, three operating settings, then 21 sensor readings.
Training engines run until failure; test engines stop some time before it,
and RUL_FDxxx.txt gives the true cycles left for each test engine.
"""

from pathlib import Path

import pandas as pd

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
