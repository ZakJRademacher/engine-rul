"""The ONNX model must give the same answers as PyTorch."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from engine_rul.export import export_onnx, onnx_predict
from engine_rul.model import build_model
from engine_rul.train import ScaledOutput

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts" / "bundle.json"


def test_onnx_matches_pytorch(tmp_path):
    torch.manual_seed(0)
    model = ScaledOutput(build_model("cnn", n_features=14, window=30), 125.0).eval()
    path = tmp_path / "m.onnx"
    export_onnx(model, path, window=30, n_features=14)
    X = np.random.default_rng(0).random((7, 30, 14), dtype=np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(X)).numpy()
    np.testing.assert_allclose(onnx_predict(path, X), expected, atol=1e-4)


def test_onnx_accepts_any_batch_size(tmp_path):
    model = ScaledOutput(build_model("cnn", n_features=14, window=30), 125.0)
    path = tmp_path / "m.onnx"
    export_onnx(model, path, window=30, n_features=14)
    for n in (1, 3, 500):
        assert onnx_predict(path, np.zeros((n, 30, 14), np.float32)).shape == (n,)


@pytest.mark.skipif(not BUNDLE.exists() or not (ROOT / "data/raw/test_FD001.txt").exists(),
                    reason="needs the exported bundle and the C-MAPSS files")
def test_committed_bundle_reproduces_its_reference_predictions():
    from engine_rul.data import MinMaxScaler, last_windows, load_subset

    bundle = json.loads(BUNDLE.read_text(encoding="utf-8"))
    scaler = MinMaxScaler.from_dict(bundle["scaler"])
    _, test_df, _ = load_subset(bundle["subset"], ROOT / "data" / "raw")
    X, units = last_windows(scaler.transform(test_df))
    keep = np.isin(units, bundle["reference"]["units"])
    pred = np.clip(onnx_predict(ROOT / "artifacts" / "model.onnx", X[keep]), 0, None)
    np.testing.assert_allclose(pred, bundle["reference"]["rul"], atol=1e-3)


@pytest.mark.skipif(not BUNDLE.exists() or not (ROOT / "data/raw/train_FD001.txt").exists(),
                    reason="needs the exported bundle and the C-MAPSS files")
def test_bundle_names_the_engines_it_was_trained_on():
    from engine_rul.data import load_subset
    from engine_rul.uncertainty import split_three_ways

    bundle = json.loads(BUNDLE.read_text(encoding="utf-8"))
    train_df, _, _ = load_subset(bundle["subset"], ROOT / "data" / "raw")
    expected = split_three_ways(train_df["unit"].to_numpy(), seed=bundle["seed"])[0]
    assert bundle["train_units"] == expected.tolist()
