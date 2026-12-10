"""Export the served model: ONNX network plus everything needed around it.

The bundle in artifacts/ is all a server or browser needs, with no PyTorch:
- model.onnx: (batch, 30, 14) scaled windows -> (batch,) cycles left
- bundle.json: feature order, scaler numbers, conformal offsets, test scores,
  and reference predictions that tests use to prove the bundle still matches.

Run: uv run python -m engine_rul.export --subset FD001 --seed 0
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
N_REFERENCE = 5


def export_onnx(model: torch.nn.Module, path: Path, window: int, n_features: int) -> None:
    """Write `model` to ONNX with a variable batch size."""
    model.eval()
    example = torch.zeros(2, window, n_features)
    batch = torch.export.Dim("batch", min=1, max=100_000)
    program = torch.onnx.export(
        model, (example,), dynamo=True, input_names=["window"], output_names=["rul"],
        dynamic_shapes={"x": {0: batch}}, external_data=False, verbose=False,
    )
    program.save(str(path))


TEST_KEYS = ("test_rmse", "test_nasa", "covered", "n_test", "last_flight", "every_flight", "ceiling")


def bundle_scores(result: dict) -> dict:
    """The test scores the bundle carries for the page and the service."""
    return {k: result[k] for k in TEST_KEYS}


def onnx_predict(path: Path, X: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(["rul"], {"window": X.astype(np.float32)})[0]


def main() -> None:
    from engine_rul.data import FEATURES, WINDOW, last_windows, load_subset
    from engine_rul.train import predict
    from engine_rul.uncertainty import run_seed

    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    result, parts = run_seed(args.subset, args.seed)
    model, scaler, cal = parts["model"], parts["scaler"], parts["calibrator"]

    ARTIFACTS.mkdir(exist_ok=True)
    onnx_path = ARTIFACTS / "model.onnx"
    export_onnx(model, onnx_path, WINDOW, len(FEATURES))

    _, test_df, _ = load_subset(args.subset, ROOT / "data" / "raw")
    X_te, units = last_windows(scaler.transform(test_df))
    torch_pred = predict(model, X_te)
    onnx_pred = np.clip(onnx_predict(onnx_path, X_te), 0, None)
    gap = float(np.abs(torch_pred - onnx_pred).max())
    assert gap < 1e-4, f"ONNX differs from PyTorch by {gap}"

    bundle = {
        "version": f"cnn-{args.subset}-seed{args.seed}",
        "subset": args.subset, "seed": args.seed,
        "train_units": [int(u) for u in parts["train_units"]],
        "window": WINDOW, "features": FEATURES,
        "scaler": scaler.to_dict(), "calibrator": cal.to_dict(),
        "test": bundle_scores(result),
        "reference": {"units": units[:N_REFERENCE].tolist(),
                      "rul": [round(float(v), 4) for v in onnx_pred[:N_REFERENCE]]},
        "max_onnx_vs_torch_gap": gap,
    }
    (ARTIFACTS / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"exported {bundle['version']}: test RMSE {result['test_rmse']},"
          f" coverage {result['covered']}/{result['n_test']}, ONNX gap {gap:.2e}")


if __name__ == "__main__":
    main()
