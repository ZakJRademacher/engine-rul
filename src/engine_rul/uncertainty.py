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


BANDS = (50, 100)   # for reporting coverage by size of guess
CEILING = 100       # at or above this guess, only the low end of the range is shown


def held(lo: np.ndarray, hi: np.ndarray, pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Whether what the page shows held the truth: the full range below the ceiling,
    only "at least lo" at or above it (the model can't see further than its training cap)."""
    beyond = np.asarray(pred) >= CEILING
    return np.where(beyond, true >= lo, (true >= lo) & (true <= hi))


def in_reach_error_sd(pred: np.ndarray, truth: np.ndarray) -> float:
    """Spread (standard deviation) of truth minus guess where the page shows a full range."""
    pred, truth = np.asarray(pred, np.float64), np.asarray(truth, np.float64)
    m = pred < CEILING
    return round(float(np.std(truth[m] - pred[m])), 1)


def every_test_window(scaler, test_df, true_rul):
    """Every window of every test engine, with its true flights left.

    Truth at every flight follows from NASA's answer at the last logged one.
    """
    import pandas as pd   # training-only dependency: the serving image imports this module

    from engine_rul.data import make_windows

    last_cycle = test_df.groupby("unit")["cycle"].transform("max")
    truth = true_rul.loc[test_df["unit"]].to_numpy() + (last_cycle - test_df["cycle"]).to_numpy()
    X, y, _ = make_windows(scaler.transform(test_df), pd.Series(truth, index=test_df.index))
    return X, y.astype(np.float64)


def evaluate(predict_fn, cal, scaler, test_df, true_rul) -> dict:
    """Test scores at each engine's last logged flight AND at every flight from the 30th."""
    from engine_rul.data import last_windows
    from engine_rul.metrics import nasa_score, rmse

    scaled = scaler.transform(test_df)
    X_last, units = last_windows(scaled)
    y_last = true_rul.loc[units].to_numpy(np.float64)
    p_last = predict_fn(X_last)
    lo, hi = cal.interval(p_last)
    strict = (y_last >= lo) & (y_last <= hi)
    shown = held(lo, hi, p_last, y_last)

    X_all, y_all = every_test_window(scaler, test_df, true_rul)
    p_all = predict_fn(X_all)
    lo_a, hi_a = cal.interval(p_all)
    shown_a = held(lo_a, hi_a, p_all, y_all)
    beyond = p_all >= CEILING
    return {
        "test_rmse": round(rmse(p_last, y_last), 2),
        "test_nasa": round(nasa_score(p_last, y_last), 1),
        "covered": int(strict.sum()), "n_test": len(y_last),
        "coverage_95ci": [round(v, 3) for v in wilson_interval(int(strict.sum()), len(y_last))],
        "last_flight": {"held": int(shown.sum()), "n": len(y_last)},
        "every_flight": {"held": int(shown_a.sum()), "n": len(y_all),
                         "in_reach": {"held": int(shown_a[~beyond].sum()), "n": int((~beyond).sum())},
                         "beyond_reach": {"held": int(shown_a[beyond].sum()), "n": int(beyond.sum())}},
        "ceiling": CEILING,
        "bands": [{"band": name, "n_test": int((b == k).sum()), "covered": int(strict[b == k].sum()),
                   "mean_width": round(float((hi - lo)[b == k].mean()), 1) if (b == k).any() else None}
                  for b in [np.searchsorted(BANDS, p_last, side="right")]
                  for k, name in enumerate(("<50", "50-100", ">=100"))],
    }


def calibrate(predict_fn, X_cal, y_cal, units=None, alpha: float = 0.1) -> BinnedConformal:
    """Range offsets per band of guess, from the calibration windows (`units` is unused)."""
    return BinnedConformal(alpha, BANDS).fit(predict_fn(X_cal), y_cal)


def calibration_set(train_df, scaler, seed: int):
    """Uncapped windows (X, y, units) from every engine the model never trained on.

    That is the seed's 15 calibration engines plus its 20 validation engines.
    Validation engines only chose when to stop training, which makes their
    errors very slightly optimistic; using them more than doubles the evidence
    (windows overlap, so each engine is closer to one data point than to many).
    Truth is uncapped: the real flights left, which is what maintenance cares about.
    """
    from engine_rul.data import add_rul_labels, make_windows

    uncapped = add_rul_labels(train_df, cap=10**9)
    _, val_u, cal_u = split_three_ways(train_df["unit"].to_numpy(), seed)
    scaled = scaler.transform(train_df)
    pick = scaled["unit"].isin(np.concatenate([val_u, cal_u]))
    return make_windows(scaled[pick], uncapped[pick])


def run_seed(subset: str, seed: int, alpha: float = 0.1) -> tuple[dict, dict]:
    from engine_rul.data import MinMaxScaler, add_rul_labels, load_subset, make_windows
    from engine_rul.train import TrainConfig, fit, predict

    train_df, test_df, true_rul = load_subset(subset, ROOT / "data" / "raw")
    capped = add_rul_labels(train_df)                 # what the model learns
    tr_u, val_u, _ = split_three_ways(train_df["unit"].to_numpy(), seed)

    scaler = MinMaxScaler().fit(train_df[train_df["unit"].isin(tr_u)])
    scaled = scaler.transform(train_df)
    pick = lambda units: scaled["unit"].isin(units)
    X_tr, y_tr, _ = make_windows(scaled[pick(tr_u)], capped[pick(tr_u)])
    X_val, y_val, _ = make_windows(scaled[pick(val_u)], capped[pick(val_u)])

    # CNN with the settings kept by the tuning rule (v2).
    cfg = TrainConfig(model="cnn", seed=seed, epochs=200, patience=25, lr_patience=5)
    model, history = fit(X_tr, y_tr, X_val, y_val, cfg)

    predict_fn = lambda X: predict(model, X)
    cal = calibrate(predict_fn, *calibration_set(train_df, scaler, seed), alpha=alpha)
    result = evaluate(predict_fn, cal, scaler, test_df, true_rul)
    result["epochs"] = len(history["val_rmse"])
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
              f" every flight {r['every_flight']['held']}/{r['every_flight']['n']},"
              f" widths {[b['mean_width'] for b in r['bands']]}", flush=True)
    covered = sum(r["covered"] for r in per_seed.values())
    total = sum(r["n_test"] for r in per_seed.values())
    print(f"overall: {covered}/{total} = {covered / total:.3f} (target {1 - args.alpha:.2f})")
    every = sum(r["every_flight"]["held"] for r in per_seed.values())
    n_every = sum(r["every_flight"]["n"] for r in per_seed.values())
    print(f"every flight (page's claim): {every}/{n_every} = {every / n_every:.3f}")

    out = ROOT / "results" / f"conformal_{args.subset}.json"
    out.write_text(json.dumps({"subset": args.subset, "alpha": args.alpha, "bands": BANDS, "ceiling": CEILING,
                               "calibration_truth": "uncapped", "per_seed": per_seed},
                              indent=2, allow_nan=False), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
