"""Re-score the served model and its range on the test engines; nothing is refitted.

Reads artifacts/model.onnx and bundle.json and measures how often the range
the page shows held the truth: at each test engine's last logged flight (the
usual benchmark) and at every flight from the 30th (what the demo replays).
Writes the scores into bundle.json.

Run: uv run python -m engine_rul.rescore
"""

import json
from pathlib import Path

import numpy as np

from engine_rul.data import MinMaxScaler, load_subset
from engine_rul.export import ARTIFACTS, bundle_scores, onnx_predict
from engine_rul.uncertainty import (BinnedConformal, calibration_set, evaluate, in_reach_error_sd,
                                    every_test_window)

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    path = ARTIFACTS / "bundle.json"
    bundle = json.loads(path.read_text(encoding="utf-8"))
    scaler = MinMaxScaler.from_dict(bundle["scaler"])
    cal = BinnedConformal.from_dict(bundle["calibrator"])
    train_df, test_df, true_rul = load_subset(bundle["subset"], ROOT / "data" / "raw")

    model = ARTIFACTS / "model.onnx"
    predict_fn = lambda X: np.clip(onnx_predict(model, X).reshape(-1), 0, None).astype(np.float64)
    result = evaluate(predict_fn, cal, scaler, test_df, true_rul)

    # Why the range holds less often on test engines than on the engines that sized it:
    # compare how widely the model's errors spread on each, where a full range is shown.
    X_cal, y_cal, _ = calibration_set(train_df, scaler, bundle["seed"])
    test_X, test_y = every_test_window(scaler, test_df, true_rul)
    bundle["test"] = bundle_scores(result) | {"error_spread": {
        "calibration": in_reach_error_sd(predict_fn(X_cal), y_cal),
        "test": in_reach_error_sd(predict_fn(test_X), test_y)}}
    path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    e = result["every_flight"]
    print(f"last flight: {result['covered']}/{result['n_test']}"
          f" (95% CI {result['coverage_95ci'][0]:.3f}-{result['coverage_95ci'][1]:.3f}),"
          f" as shown {result['last_flight']['held']}/{result['last_flight']['n']}")
    print(f"every flight from 30, as shown: {e['held']}/{e['n']} = {e['held'] / e['n']:.3f};"
          f" in reach {e['in_reach']['held']}/{e['in_reach']['n']},"
          f" beyond reach (at least) {e['beyond_reach']['held']}/{e['beyond_reach']['n']}")
    print("by guess size:", [(b["band"], f"{b['covered']}/{b['n_test']}", b["mean_width"])
                             for b in result["bands"]])


if __name__ == "__main__":
    main()
