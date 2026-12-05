"""HTTP service: send an engine's recent sensor readings, get cycles left and a range.

Loads only ONNX Runtime and NumPy (no PyTorch, no pandas), so the container
stays small and starts fast.

Run: uv run uvicorn engine_rul.service:app --port 8000
Docs: http://localhost:8000/docs
"""

import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from engine_rul.drift import RANGE_LIMIT, out_of_range_share
from engine_rul.uncertainty import BinnedConformal

DEFAULT_ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


class PredictRequest(BaseModel):
    cycles: list[dict[str, float]] = Field(
        min_length=1, max_length=10_000,
        description="One object per flight cycle, oldest first, mapping sensor name "
                    "(e.g. 'sensor_2') to its reading. Extra fields are ignored.",
    )


class PredictResponse(BaseModel):
    rul: float = Field(description="Predicted cycles left before failure")
    low: float = Field(description="Lower end of the range")
    high: float = Field(description="Upper end of the range")
    range_target: float = Field(description="Share of engines the range is meant to hold")
    cycles_used: int
    padded: bool = Field(description="True if fewer cycles than the window were sent")
    model_version: str
    out_of_range_share: float = Field(
        description="Share of scaled readings outside the training range (plus 10% margin)")
    warning: str | None = Field(
        default=None, description="Set when the readings look unlike the training data")


class Predictor:
    def __init__(self, artifacts: Path):
        bundle = json.loads((artifacts / "bundle.json").read_text(encoding="utf-8"))
        self.version = bundle["version"]
        self.window = bundle["window"]
        self.features = bundle["features"]
        self.min = np.array(bundle["scaler"]["min"], np.float64)
        self.span = np.array(bundle["scaler"]["span"], np.float64)
        self.calibrator = BinnedConformal.from_dict(bundle["calibrator"])
        self.session = ort.InferenceSession(str(artifacts / "model.onnx"),
                                            providers=["CPUExecutionProvider"])

    def window_from(self, cycles: list[dict[str, float]]) -> tuple[np.ndarray, int, bool]:
        missing = sorted({f for c in cycles for f in self.features if f not in c})
        if missing:
            raise ValueError(f"missing sensors: {', '.join(missing)}")
        # Scale in float64 and only then drop to float32, exactly as training did:
        # raw readings like 9046.19 lose digits in float32 before scaling.
        rows = np.array([[c[f] for f in self.features] for c in cycles[-self.window:]],
                        np.float64)
        if not np.isfinite(rows).all():
            raise ValueError("readings must be finite numbers")
        padded = len(rows) < self.window
        if padded:   # repeat the earliest reading, as in training
            rows = np.concatenate([np.repeat(rows[:1], self.window - len(rows), 0), rows])
        scaled = ((rows - self.min) / self.span).astype(np.float32)
        return scaled, min(len(cycles), self.window), padded

    def predict(self, cycles: list[dict[str, float]]) -> PredictResponse:
        window, used, padded = self.window_from(cycles)
        share = out_of_range_share(window)
        warning = (f"{share:.0%} of readings are outside the range this model was trained on; "
                   "the prediction is unreliable" if share > RANGE_LIMIT else None)
        rul = float(np.clip(self.session.run(["rul"], {"window": window[None]})[0][0], 0, None))
        low, high = self.calibrator.interval(np.array([rul]))
        return PredictResponse(rul=round(rul, 2), low=round(float(low[0]), 2),
                               high=round(float(high[0]), 2),
                               range_target=1 - self.calibrator.alpha, cycles_used=used,
                               padded=padded, model_version=self.version,
                               out_of_range_share=round(share, 3), warning=warning)


def create_app(artifacts: Path | None = None) -> FastAPI:
    artifacts = Path(artifacts or os.environ.get("ENGINE_RUL_ARTIFACTS", DEFAULT_ARTIFACTS))
    predictor = Predictor(artifacts)
    app = FastAPI(title="Engine remaining useful life",
                  description="Cycles left before failure for a turbofan engine, with a range.")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": predictor.version,
                "window": predictor.window, "features": predictor.features}

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        try:
            return predictor.predict(req.cycles)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err

    return app


app = create_app()
