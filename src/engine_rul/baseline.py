"""Simple baselines the neural network has to beat.

Each 30-cycle window is boiled down to three numbers per sensor (last value,
mean, slope), then fed to a linear model and to gradient-boosted trees. If a
neural net can't beat these, it isn't earning its place.

Run: uv run python -m engine_rul.baseline --subset FD001 --seeds 0 1 2
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from engine_rul.data import (
    MinMaxScaler,
    add_rul_labels,
    last_windows,
    load_subset,
    make_windows,
    split_engines,
)
from engine_rul.metrics import nasa_score, rmse

ROOT = Path(__file__).resolve().parents[2]


def window_features(X: np.ndarray) -> np.ndarray:
    """(n, window, sensors) -> (n, 3 * sensors): last values, means, slopes."""
    t = np.arange(X.shape[1], dtype=np.float64)
    t -= t.mean()
    slope = np.einsum("t,nts->ns", t, X - X.mean(axis=1, keepdims=True)) / (t @ t)
    return np.concatenate([X[:, -1, :], X.mean(axis=1), slope], axis=1)


def prepare(subset: str, seed: int = 0, raw: Path = ROOT / "data" / "raw"):
    """Windows for the train engines, validation engines and the official test set."""
    train_df, test_df, true_rul = load_subset(subset, raw)
    labels = add_rul_labels(train_df)
    train_units, val_units = split_engines(train_df["unit"].to_numpy(), seed=seed)

    is_train = train_df["unit"].isin(train_units)
    scaler = MinMaxScaler().fit(train_df[is_train])   # training engines only
    scaled = scaler.transform(train_df)

    X_tr, y_tr, _ = make_windows(scaled[is_train], labels[is_train])
    X_val, y_val, _ = make_windows(scaled[~is_train], labels[~is_train])
    X_te, te_units = last_windows(scaler.transform(test_df))
    y_te = true_rul.loc[te_units].to_numpy(np.float32)
    return (X_tr, y_tr), (X_val, y_val), (X_te, y_te), scaler


def scores(pred, true, nasa: bool = True) -> dict:
    """RMSE, plus the NASA score where there is one prediction per engine.

    The NASA score is a sum, so it only compares like with like on the
    official test set (one window per engine), not over all validation windows.
    """
    out = {"rmse": round(rmse(pred, true), 2)}
    if nasa:
        out["nasa"] = round(nasa_score(pred, true), 1)
    return out


def summarise(runs: list[dict]) -> dict:
    """Mean and spread of each score across seeds."""
    keys = runs[0].keys()
    return {k: {"mean": round(float(np.mean([r[k] for r in runs])), 2),
                "std": round(float(np.std([r[k] for r in runs])), 2)} for k in keys}


def run_seed(subset: str, seed: int) -> dict:
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), _ = prepare(subset, seed)
    F_tr, F_val, F_te = map(window_features, (X_tr, X_val, X_te))
    models = {
        "ridge": Ridge(alpha=1.0),
        "gradient_boosting": HistGradientBoostingRegressor(random_state=seed),
    }
    out = {}
    for name, model in models.items():
        model.fit(F_tr, y_tr)
        # Training labels never go below 0, so neither should predictions.
        val_pred = np.clip(model.predict(F_val), 0, None)
        te_pred = np.clip(model.predict(F_te), 0, None)
        out[name] = {"val": scores(val_pred, y_val, nasa=False), "test": scores(te_pred, y_te)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    per_seed = {seed: run_seed(args.subset, seed) for seed in args.seeds}
    results = {"subset": args.subset, "seeds": args.seeds, "models": {}}
    for name in per_seed[args.seeds[0]]:
        summary = {split: summarise([per_seed[s][name][split] for s in args.seeds])
                   for split in ("val", "test")}
        results["models"][name] = {"summary": summary,
                                   "per_seed": {s: per_seed[s][name] for s in args.seeds}}
        t = summary["test"]
        print(f"{name:18s} test RMSE {t['rmse']['mean']:.2f} +/- {t['rmse']['std']:.2f}"
              f"   NASA {t['nasa']['mean']:.0f} +/- {t['nasa']['std']:.0f}"
              f"   (val RMSE {summary['val']['rmse']['mean']:.2f})")

    out = ROOT / "results" / f"baseline_{args.subset}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
