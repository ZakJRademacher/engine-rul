"""Train the neural networks on C-MAPSS and track every run in MLflow.

Run: uv run python -m engine_rul.train --subset FD001 --models cnn lstm --seeds 0 1 2
Browse runs: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from engine_rul.baseline import prepare, scores, summarise
from engine_rul.data import RUL_CAP, WINDOW
from engine_rul.metrics import rmse
from engine_rul.model import build_model

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class TrainConfig:
    model: str = "cnn"
    epochs: int = 100
    patience: int = 10        # stop after this many epochs without a better val RMSE
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    seed: int = 0
    lr_patience: int = 0      # >0: halve the learning rate after this many flat epochs


class ScaledOutput(nn.Module):
    """Train on targets divided by `scale` (about 0..1), predict in cycles.

    Networks learn faster when the target is near 1 than when it is near 125;
    baking the scale into the module means the exported model speaks cycles.
    """

    def __init__(self, net: nn.Module, scale: float):
        super().__init__()
        self.net = net
        self.register_buffer("scale", torch.tensor(float(scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) * self.scale


def predict(model: nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Cycles left for each window, never below 0."""
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            outs.append(model(torch.from_numpy(X[i:i + batch_size])).numpy())
    return np.clip(np.concatenate(outs), 0, None)


def fit(X_tr, y_tr, X_val, y_val, cfg: TrainConfig, on_epoch=None):
    """Train with early stopping on validation RMSE; return (best model, history)."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    scale = float(max(y_tr.max(), 1.0))
    model = ScaledOutput(build_model(cfg.model, X_tr.shape[2], X_tr.shape[1]), scale)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=cfg.lr_patience)
             if cfg.lr_patience > 0 else None)
    loss_fn = nn.MSELoss()
    X_t, y_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr / scale)

    history = {"train_loss": [], "val_rmse": []}
    best_rmse, best_state, since_best = float("inf"), None, 0
    for epoch in range(cfg.epochs):
        model.train()
        order = torch.randperm(len(X_t), generator=gen)
        total = 0.0
        for i in range(0, len(order), cfg.batch_size):
            idx = order[i:i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model.net(X_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_rmse = rmse(predict(model, X_val), y_val)
        history["train_loss"].append(total / len(X_t))
        history["val_rmse"].append(val_rmse)
        if sched:
            sched.step(val_rmse)
        if on_epoch:
            on_epoch(epoch, history["train_loss"][-1], val_rmse)

        if val_rmse < best_rmse:
            best_rmse, best_state, since_best = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
            if since_best >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, history


def train_one(subset: str, cfg: TrainConfig, tag: str = "v1") -> tuple[dict, nn.Module]:
    import mlflow

    (X_tr, y_tr), (X_val, y_val), (X_te, y_te), _ = prepare(subset, cfg.seed)
    with mlflow.start_run(run_name=f"{cfg.model}-{subset}-{tag}-seed{cfg.seed}"):
        mlflow.log_params({**asdict(cfg), "subset": subset, "window": WINDOW, "tag": tag,
                           "rul_cap": RUL_CAP, "n_train_windows": len(X_tr)})
        start = time.perf_counter()
        model, history = fit(
            X_tr, y_tr, X_val, y_val, cfg,
            on_epoch=lambda e, loss, v: mlflow.log_metrics(
                {"train_loss": loss, "val_rmse": v}, step=e),
        )
        result = {"val": scores(predict(model, X_val), y_val, nasa=False),
                  "test": scores(predict(model, X_te), y_te),
                  "epochs": len(history["val_rmse"]),
                  "seconds": round(time.perf_counter() - start, 1)}
        mlflow.log_metrics({"best_val_rmse": result["val"]["rmse"],
                            "test_rmse": result["test"]["rmse"],
                            "test_nasa": result["test"]["nasa"]})
        state = ROOT / "models" / f"{cfg.model}_{subset}_{tag}_seed{cfg.seed}.pt"
        state.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), state)
        mlflow.log_artifact(str(state))
    return result, model


def main() -> None:
    import mlflow

    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--models", nargs="+", default=["cnn", "lstm"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--patience", type=int, default=TrainConfig.patience)
    parser.add_argument("--lr-patience", type=int, default=TrainConfig.lr_patience)
    parser.add_argument("--tag", default="v1", help="names the runs and the results file")
    args = parser.parse_args()

    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    name = f"engine-rul-{args.subset}"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(name)

    results = {"subset": args.subset, "seeds": args.seeds, "tag": args.tag,
               "patience": args.patience, "lr_patience": args.lr_patience, "models": {}}
    for model_name in args.models:
        per_seed = {}
        for seed in args.seeds:
            cfg = TrainConfig(model=model_name, seed=seed, epochs=args.epochs,
                              patience=args.patience, lr_patience=args.lr_patience)
            per_seed[seed], _ = train_one(args.subset, cfg, args.tag)
            r = per_seed[seed]
            # Progress shows validation only: tuning decisions must not see test scores.
            print(f"{model_name} seed {seed}: val {r['val']}"
                  f"  ({r['epochs']} epochs, {r['seconds']}s)", flush=True)
        summary = {split: summarise([per_seed[s][split] for s in args.seeds])
                   for split in ("val", "test")}
        results["models"][model_name] = {"summary": summary, "per_seed": per_seed}
        t = summary["test"]
        print(f"{model_name:5s} test RMSE {t['rmse']['mean']:.2f} +/- {t['rmse']['std']:.2f}"
              f"   NASA {t['nasa']['mean']:.0f} +/- {t['nasa']['std']:.0f}", flush=True)

    suffix = "" if args.tag == "v1" else f"_{args.tag}"
    out = ROOT / "results" / f"nn_{args.subset}{suffix}.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
