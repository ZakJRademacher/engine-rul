"""Prediction ranges with split conformal prediction.

A single number ("42 cycles left") hides how sure the model is. Conformal
prediction turns any model into one that gives a range ("31 to 55") that
contains the truth about 90% of the time, using engines the model never
trained on (the calibration set):

1. Predict on the calibration windows and record the signed errors,
   truth - prediction.
2. Take the low and high error quantiles (5% and 95% for a 90% range), with a
   small-sample correction so the guarantee holds for a finite set.
3. For a new prediction p, the range is [p + low, p + high].

Errors near failure are much smaller than mid-life, so the quantiles are
worked out separately for bands of predicted cycles left ("Mondrian"
conformal). The range then narrows as an engine approaches failure.

Run: uv run python -m engine_rul.uncertainty --subset FD001 --seeds 0 1 2
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """The ceil((n + 1) * level)-th smallest score; infinity if that rank exceeds n.

    The +1 accounts for the new point itself, which is what makes the range
    valid for a finite calibration set rather than only in the limit.
    """
    s = np.sort(np.asarray(scores, dtype=np.float64))
    rank = math.ceil((len(s) + 1) * level)
    return float(s[rank - 1]) if rank <= len(s) else math.inf


def coverage(lo: np.ndarray, hi: np.ndarray, true: np.ndarray) -> float:
    """Share of true values inside [lo, hi]."""
    true = np.asarray(true)
    return float(np.mean((true >= lo) & (true <= hi)))


class BinnedConformal:
    """Lopsided conformal ranges, calibrated separately per band of prediction."""

    def __init__(self, alpha: float = 0.1, edges: tuple[float, ...] = (50, 100)):
        self.alpha = alpha
        self.edges = tuple(float(e) for e in edges)

    def _bin(self, pred: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges, np.asarray(pred), side="right")

    def fit(self, pred: np.ndarray, true: np.ndarray) -> "BinnedConformal":
        pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
        resid = true - pred
        bins = self._bin(pred)
        self.low_, self.high_, self.counts_ = [], [], []
        for b in range(len(self.edges) + 1):
            r = resid[bins == b]
            # Each tail gets alpha / 2. The low end is the high quantile of -r, negated.
            self.low_.append(-conformal_quantile(-r, 1 - self.alpha / 2))
            self.high_.append(conformal_quantile(r, 1 - self.alpha / 2))
            self.counts_.append(int(len(r)))
        return self

    def interval(self, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pred = np.asarray(pred, np.float64)
        b = self._bin(pred)
        lo = pred + np.array(self.low_)[b]
        hi = pred + np.array(self.high_)[b]
        return np.clip(lo, 0, None), hi

    def to_dict(self) -> dict:
        # JSON has no infinity: an unbounded end (too few points in a band) is null.
        def ends(v): return [x if math.isfinite(x) else None for x in v]
        return {"alpha": self.alpha, "edges": list(self.edges), "low": ends(self.low_),
                "high": ends(self.high_), "counts": self.counts_}

    @classmethod
    def from_dict(cls, d: dict) -> "BinnedConformal":
        cal = cls(d["alpha"], tuple(d["edges"]))
        cal.low_ = [-math.inf if x is None else x for x in d["low"]]
        cal.high_ = [math.inf if x is None else x for x in d["high"]]
        cal.counts_ = list(d["counts"])
        return cal


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def split_three_ways(units, seed: int = 0, val_fraction: float = 0.2, n_calib: int = 15):
    """(train, validation, calibration) engine ids.

    Validation is the same 20% as the two-way split for this seed, so results
    stay comparable; calibration engines are then taken from the rest. They are
    never trained on or used for early stopping.
    """
    from engine_rul.data import split_engines

    rest, val = split_engines(units, val_fraction, seed)
    rng = np.random.default_rng(seed + 1000)
    calib = np.sort(rng.choice(rest, size=n_calib, replace=False))
    train = np.setdiff1d(rest, calib)
    return train, val, calib


BANDS = (50, 100)


def run_seed(subset: str, seed: int, alpha: float = 0.1) -> tuple[dict, dict]:
    from engine_rul.data import (MinMaxScaler, add_rul_labels, last_windows, load_subset,
                                 make_windows)
    from engine_rul.metrics import nasa_score, rmse
    from engine_rul.train import TrainConfig, fit, predict

    train_df, test_df, true_rul = load_subset(subset, ROOT / "data" / "raw")
    capped = add_rul_labels(train_df)                 # what the model learns
    uncapped = add_rul_labels(train_df, cap=10**9)    # what maintenance cares about
    tr_u, val_u, cal_u = split_three_ways(train_df["unit"].to_numpy(), seed)

    scaler = MinMaxScaler().fit(train_df[train_df["unit"].isin(tr_u)])
    scaled = scaler.transform(train_df)
    pick = lambda units: scaled["unit"].isin(units)
    X_tr, y_tr, _ = make_windows(scaled[pick(tr_u)], capped[pick(tr_u)])
    X_val, y_val, _ = make_windows(scaled[pick(val_u)], capped[pick(val_u)])
    X_cal, y_cal, _ = make_windows(scaled[pick(cal_u)], uncapped[pick(cal_u)])
    X_te, te_units = last_windows(scaler.transform(test_df))
    y_te = true_rul.loc[te_units].to_numpy(np.float64)

    # CNN with the settings kept by the tuning rule (v2).
    cfg = TrainConfig(model="cnn", seed=seed, epochs=200, patience=25, lr_patience=5)
    model, history = fit(X_tr, y_tr, X_val, y_val, cfg)

    cal = BinnedConformal(alpha, BANDS).fit(predict(model, X_cal), y_cal)
    pred = predict(model, X_te)
    lo, hi = cal.interval(pred)
    inside = (y_te >= lo) & (y_te <= hi)
    band = cal._bin(pred)
    above_cap = y_te > 125

    result = {
        "test_rmse": round(rmse(pred, y_te), 2),
        "test_nasa": round(nasa_score(pred, y_te), 1),
        "covered": int(inside.sum()), "n_test": len(y_te),
        "coverage": round(float(inside.mean()), 3),
        "coverage_95ci": [round(v, 3) for v in wilson_interval(int(inside.sum()), len(y_te))],
        "above_cap": {"n": int(above_cap.sum()), "covered": int(inside[above_cap].sum())},
        "bands": [{"band": name, "n_test": int((band == b).sum()),
                   "covered": int(inside[band == b].sum()),
                   "mean_width": round(float((hi - lo)[band == b].mean()), 1)
                   if (band == b).any() else None,
                   "offsets": [round(cal.low_[b], 1), round(cal.high_[b], 1)],
                   "n_calib_windows": cal.counts_[b]}
                  for b, name in enumerate(("<50", "50-100", ">=100"))],
        "epochs": len(history["val_rmse"]),
    }
    return result, {"model": model, "scaler": scaler, "calibrator": cal, "train_units": tr_u}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--alpha", type=float, default=0.1)
    args = parser.parse_args()

    per_seed = {}
    for seed in args.seeds:
        per_seed[seed], _ = run_seed(args.subset, seed, args.alpha)
        r = per_seed[seed]
        print(f"seed {seed}: covered {r['covered']}/{r['n_test']}"
              f" (95% CI {r['coverage_95ci'][0]:.2f}-{r['coverage_95ci'][1]:.2f}),"
              f" above cap {r['above_cap']['covered']}/{r['above_cap']['n']},"
              f" widths {[b['mean_width'] for b in r['bands']]}", flush=True)
    covered = sum(r["covered"] for r in per_seed.values())
    total = sum(r["n_test"] for r in per_seed.values())
    print(f"overall: {covered}/{total} = {covered / total:.3f} (target {1 - args.alpha:.2f})")

    out = ROOT / "results" / f"conformal_{args.subset}.json"
    out.write_text(json.dumps({"subset": args.subset, "alpha": args.alpha, "bands": BANDS,
                               "calibration_truth": "uncapped", "per_seed": per_seed},
                              indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
