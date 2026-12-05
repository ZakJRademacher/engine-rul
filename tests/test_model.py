"""Shape, learning and repeatability checks for the neural networks."""

import numpy as np
import pytest
import torch

from engine_rul.model import MODELS, build_model
from engine_rul.train import TrainConfig, fit, predict


@pytest.mark.parametrize("name", sorted(MODELS))
def test_one_prediction_per_window(name):
    model = build_model(name, n_features=14, window=30)
    out = model(torch.zeros(8, 30, 14))
    assert out.shape == (8,)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_handles_a_batch_of_one(name):
    model = build_model(name, n_features=14, window=30).eval()
    assert model(torch.zeros(1, 30, 14)).shape == (1,)


def toy_problem(n=512, seed=0):
    """Target = 100 * the last value of feature 0: a pattern any model should find."""
    rng = np.random.default_rng(seed)
    X = rng.random((n, 10, 3), dtype=np.float32)
    y = (100 * X[:, -1, 0]).astype(np.float32)
    return X, y


@pytest.mark.parametrize("name", sorted(MODELS))
def test_training_beats_guessing_the_mean(name):
    X, y = toy_problem()
    # Small batches: 400 rows at the default 256 would give only 2 updates per epoch.
    cfg = TrainConfig(model=name, epochs=40, patience=40, batch_size=32, seed=0)
    model, _ = fit(X[:400], y[:400], X[400:], y[400:], cfg)
    pred = predict(model, X[400:])
    model_rmse = np.sqrt(np.mean((pred - y[400:]) ** 2))
    mean_rmse = np.sqrt(np.mean((y[:400].mean() - y[400:]) ** 2))
    assert model_rmse < 0.5 * mean_rmse


def test_same_seed_same_model():
    X, y = toy_problem(n=128)
    cfg = TrainConfig(model="cnn", epochs=3, patience=3, seed=7)
    a, _ = fit(X[:100], y[:100], X[100:], y[100:], cfg)
    b, _ = fit(X[:100], y[:100], X[100:], y[100:], cfg)
    np.testing.assert_array_equal(predict(a, X[100:]), predict(b, X[100:]))


def test_predictions_are_never_negative():
    model = build_model("cnn", n_features=3, window=10)
    with torch.no_grad():                      # push the output bias far below 0
        model.head[-1].bias.fill_(-1000.0)
    assert (predict(model, np.zeros((4, 10, 3), np.float32)) >= 0).all()


def test_early_stopping_keeps_the_best_epoch():
    X, y = toy_problem(n=256)
    cfg = TrainConfig(model="cnn", epochs=30, patience=3, seed=0)
    model, history = fit(X[:200], y[:200], X[200:], y[200:], cfg)
    best = min(history["val_rmse"])
    pred = predict(model, X[200:])
    assert np.sqrt(np.mean((pred - y[200:]) ** 2)) == pytest.approx(best, rel=1e-4)


def test_training_runs_with_a_learning_rate_schedule():
    X, y = toy_problem(n=128)
    cfg = TrainConfig(model="cnn", epochs=12, patience=12, lr_patience=1, seed=0)
    seen = []
    model, history = fit(X[:100], y[:100], X[100:], y[100:], cfg,
                         on_epoch=lambda e, loss, v: seen.append(v))
    assert len(seen) == len(history["val_rmse"])  # runs end to end with a schedule


def test_hybrid_summary_matches_the_tree_features():
    from engine_rul.baseline import window_features
    from engine_rul.model import window_summary
    X = np.random.default_rng(0).random((5, 30, 14), dtype=np.float32)
    np.testing.assert_allclose(window_summary(torch.from_numpy(X)).numpy(),
                               window_features(X), rtol=1e-5, atol=1e-6)
