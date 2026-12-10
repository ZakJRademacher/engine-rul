"""The HTTP service must give the same answer as offline inference."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from engine_rul.service import create_app

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = json.loads((ROOT / "artifacts" / "bundle.json").read_text(encoding="utf-8"))
needs_data = pytest.mark.skipif(not (ROOT / "data/raw/test_FD001.txt").exists(),
                                reason="C-MAPSS files not in data/raw")


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(ROOT / "artifacts"))


def engine_cycles(unit: int) -> list[dict]:
    from engine_rul.data import load_subset
    _, test_df, _ = load_subset("FD001", ROOT / "data" / "raw")
    rows = test_df[test_df["unit"] == unit].sort_values("cycle")
    sensors = [c for c in rows.columns if c.startswith("sensor_")]
    return rows[sensors].to_dict(orient="records")     # all 21 sensors, as a client would


def test_health_names_the_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"] == BUNDLE["version"]


@needs_data
def test_predict_matches_offline_inference(client):
    unit = BUNDLE["reference"]["units"][0]
    body = client.post("/predict", json={"cycles": engine_cycles(unit)}).json()
    assert body["rul"] == pytest.approx(BUNDLE["reference"]["rul"][0], abs=0.006)  # rounding to 0.01
    assert body["low"] <= body["rul"] <= body["high"]
    assert body["beyond_reach"] == (body["rul"] >= 100)
    assert body["cycles_used"] == 30 and body["padded"] is False
    assert body["range_target"] == pytest.approx(0.9)


@needs_data
def test_short_history_is_padded(client):
    body = client.post("/predict", json={"cycles": engine_cycles(1)[:5]}).json()
    assert body["padded"] is True and body["cycles_used"] == 5


@needs_data
def test_missing_sensor_is_rejected_by_name(client):
    cycles = engine_cycles(1)
    del cycles[-1]["sensor_11"]
    resp = client.post("/predict", json={"cycles": cycles})
    assert resp.status_code == 422
    assert "sensor_11" in resp.json()["detail"]


def test_empty_request_is_rejected(client):
    assert client.post("/predict", json={"cycles": []}).status_code == 422


def test_non_numbers_are_rejected(client):
    resp = client.post("/predict", json={"cycles": [{"sensor_2": "hot"}]})
    assert resp.status_code == 422


def subset_cycles(subset: str, unit: int) -> list[dict]:
    from engine_rul.data import load_subset
    _, test_df, _ = load_subset(subset, ROOT / "data" / "raw")
    rows = test_df[test_df["unit"] == unit].sort_values("cycle")
    return rows[[c for c in rows.columns if c.startswith("sensor_")]].to_dict(orient="records")


@needs_data
def test_familiar_data_gets_no_warning(client):
    body = client.post("/predict", json={"cycles": subset_cycles("FD001", 1)}).json()
    assert body["warning"] is None
    assert body["out_of_range_share"] == 0.0


@needs_data
def test_unfamiliar_flight_conditions_get_a_warning(client):
    body = client.post("/predict", json={"cycles": subset_cycles("FD002", 1)}).json()
    assert body["warning"] is not None
    assert "unreliable" in body["warning"]


def plain_cycle(value: float | None = None) -> dict[str, float]:
    """One cycle with every sensor at its training minimum (or at `value`)."""
    mins = BUNDLE["scaler"]["min"]
    return {f: (m if value is None else value) for f, m in zip(BUNDLE["features"], mins)}


def test_oversized_body_is_refused_before_parsing(client):
    from engine_rul.service import MAX_BODY_BYTES
    resp = client.post("/predict", content=b" " * (MAX_BODY_BYTES + 1),
                       headers={"content-type": "application/json"})
    assert resp.status_code == 413


def test_body_without_a_length_is_refused(client):
    body = json.dumps({"cycles": [plain_cycle()]}).encode()
    resp = client.post("/predict", content=iter([body]),       # sent chunked, no Content-Length
                       headers={"content-type": "application/json"})
    assert resp.status_code == 411


def test_reading_too_large_for_float32_is_rejected_not_crashed(client):
    # 1e300 is a finite float64, but scaled and cast to float32 it becomes infinity.
    resp = client.post("/predict", json={"cycles": [plain_cycle(1e300)]})
    assert resp.status_code == 422
    assert "finite" in resp.json()["detail"]


def test_service_imports_without_training_dependencies():
    # The Docker image installs only the serving dependencies (no pandas, no torch).
    import subprocess
    import sys
    code = ("import sys; sys.modules['pandas'] = None; sys.modules['torch'] = None; "
            "import engine_rul.service")
    subprocess.run([sys.executable, "-c", code], check=True)
