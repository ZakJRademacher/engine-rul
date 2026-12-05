"""Spot input data the model was not trained for.

A model trained on one kind of engine operation will still return a confident
number for data from another; it just won't be right. Two checks:

- Per request: what share of the window's scaled readings fall outside the
  training range (0..1 after scaling, plus a small margin)?
- Per fleet/batch: the Population Stability Index (PSI) per sensor, comparing
  how incoming readings spread over 10 bins with how training readings did.
  PSI = sum over bins of (actual - expected) * ln(actual / expected).

Run: uv run python -m engine_rul.drift
"""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-4            # stands in for an empty bin so ln() stays finite
MODERATE, MAJOR = 0.1, 0.25
RANGE_MARGIN, RANGE_LIMIT = 0.1, 0.1


def psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, np.float64), EPS, None)
    a = np.clip(np.asarray(actual, np.float64), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_status(value: float) -> str:
    return "stable" if value < MODERATE else "moderate" if value < MAJOR else "major"


def out_of_range_share(window: np.ndarray, margin: float = RANGE_MARGIN) -> float:
    """Share of scaled readings outside [-margin, 1 + margin]."""
    w = np.asarray(window)
    return float(np.mean((w < -margin) | (w > 1 + margin)))


class DriftReference:
    """Bin edges and bin shares per feature, learned from training rows."""

    def __init__(self, names: list[str] | None = None, bins: int = 10):
        self.names = names
        self.bins = bins

    def _shares(self, column: np.ndarray, edges: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(edges, column, side="right")
        return np.bincount(idx, minlength=len(edges) + 1) / len(column)

    def fit(self, rows: np.ndarray) -> "DriftReference":
        rows = np.asarray(rows, np.float64)
        if self.names is None:
            self.names = [f"f{i}" for i in range(rows.shape[1])]
        qs = np.linspace(0, 1, self.bins + 1)[1:-1]
        # np.unique: sensors with few distinct values would otherwise repeat edges.
        self.edges_ = [np.unique(np.quantile(rows[:, j], qs)) for j in range(rows.shape[1])]
        self.expected_ = [self._shares(rows[:, j], e) for j, e in enumerate(self.edges_)]
        return self

    def check(self, rows: np.ndarray) -> dict:
        rows = np.asarray(rows, np.float64)
        per = {name: psi(exp, self._shares(rows[:, j], edges))
               for j, (name, edges, exp) in enumerate(zip(self.names, self.edges_,
                                                          self.expected_))}
        worst = max(per, key=per.get)
        # Classify and rank on the exact values; round only what is reported.
        return {"status": psi_status(per[worst]), "max_psi": round(per[worst], 4),
                "worst_feature": worst, "psi": {k: round(v, 4) for k, v in per.items()}}

    def to_dict(self) -> dict:
        return {"names": self.names, "bins": self.bins,
                "edges": [e.tolist() for e in self.edges_],
                "expected": [e.tolist() for e in self.expected_]}

    @classmethod
    def from_dict(cls, d: dict) -> "DriftReference":
        ref = cls(d["names"], d["bins"])
        ref.edges_ = [np.array(e) for e in d["edges"]]
        ref.expected_ = [np.array(e) for e in d["expected"]]
        return ref


def main() -> None:
    from engine_rul.data import FEATURES, MinMaxScaler, last_windows, load_subset
    from engine_rul.export import onnx_predict
    from engine_rul.metrics import rmse

    artifacts = ROOT / "artifacts"
    bundle = json.loads((artifacts / "bundle.json").read_text(encoding="utf-8"))
    scaler = MinMaxScaler.from_dict(bundle["scaler"])
    raw = ROOT / "data" / "raw"

    # Reference: the exact engines the served model was trained on, as the bundle records.
    train_df, _, _ = load_subset(bundle["subset"], raw)
    train_units = bundle["train_units"]
    ref_rows = scaler.transform(train_df[train_df["unit"].isin(train_units)])[FEATURES]
    reference = DriftReference(names=FEATURES).fit(ref_rows.to_numpy())
    (artifacts / "drift_reference.json").write_text(json.dumps(reference.to_dict()),
                                                    encoding="utf-8")

    results = {}
    for subset in ("FD001", "FD002", "FD003", "FD004"):
        _, test_df, true_rul = load_subset(subset, raw)
        scaled = scaler.transform(test_df)
        fleet = reference.check(scaled[FEATURES].to_numpy())
        X, units = last_windows(scaled)
        shares = np.array([out_of_range_share(w) for w in X])
        pred = np.clip(onnx_predict(artifacts / "model.onnx", X), 0, None)
        y = true_rul.loc[units].to_numpy(np.float64)
        results[subset] = {
            "fleet_status": fleet["status"], "max_psi": fleet["max_psi"],
            "worst_sensor": fleet["worst_feature"],
            "engines": len(units),
            "engines_warned": int((shares > RANGE_LIMIT).sum()),
            # No NASA score here: on drifted data it overflows to infinity.
            "model_rmse": round(rmse(pred, y), 2),
            "psi": fleet["psi"],
        }
        r = results[subset]
        print(f"{subset}: fleet {r['fleet_status']:8s} max PSI {r['max_psi']:7.3f}"
              f" ({r['worst_sensor']}) | engines warned {r['engines_warned']:3d}/{r['engines']}"
              f" | FD001 model RMSE {r['model_rmse']:8.2f}")

    out = ROOT / "results" / "drift.json"
    out.write_text(json.dumps({"reference": f"{bundle['version']} training engines",
                               "rules": {"psi_moderate": MODERATE, "psi_major": MAJOR,
                                         "range_margin": RANGE_MARGIN,
                                         "range_limit": RANGE_LIMIT},
                               "subsets": results}, indent=2, allow_nan=False),
                   encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
