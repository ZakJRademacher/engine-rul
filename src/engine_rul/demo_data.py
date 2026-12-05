"""Write the data the demo page needs, plus a parity fixture for its tests.

- web/public/demo/engines.json: raw readings (the 14 model sensors) for a few
  FD001 test engines with long histories, and one FD002 engine (six flight
  conditions) to show the drift warning. True cycles left at every cycle
  follow from the official answer at the last cycle: truth(t) = RUL_end + (T - t).
- web/test/fixtures/parity.json: what the Python service answers for a few
  points, so the page's own preparation + ONNX run can be checked against it.

Run: uv run python -m engine_rul.demo_data
"""

import json
from pathlib import Path

import numpy as np

from engine_rul.data import FEATURES, load_subset
from engine_rul.service import Predictor

ROOT = Path(__file__).resolve().parents[2]
N_FD001 = 5


def engine_record(subset: str, unit: int, test_df, true_rul) -> dict:
    rows = test_df[test_df["unit"] == unit].sort_values("cycle")
    return {
        "id": f"{subset}-{unit}", "subset": subset, "unit": int(unit),
        "cycles": rows["cycle"].astype(int).tolist(),
        "rul_at_end": int(true_rul.loc[unit]),
        # Values exactly as in NASA's text files (at most 4 decimals).
        "readings": [[round(float(v), 4) for v in r] for r in rows[FEATURES].to_numpy()],
    }


def main() -> None:
    raw = ROOT / "data" / "raw"
    _, fd1, rul1 = load_subset("FD001", raw)
    lengths = fd1.groupby("unit").size().sort_values(ascending=False)
    units = sorted(lengths.index[:N_FD001].tolist())
    engines = [engine_record("FD001", u, fd1, rul1) for u in units]
    _, fd2, rul2 = load_subset("FD002", raw)
    engines.append(engine_record("FD002", 1, fd2, rul2))

    out = ROOT / "web" / "public" / "demo" / "engines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"features": FEATURES, "engines": engines}), encoding="utf-8")
    print(f"wrote {len(engines)} engines to {out.relative_to(ROOT).as_posix()}"
          f" ({out.stat().st_size / 1024:.0f} KB)")

    # Parity points: what the Python service says for chosen engines and cycles.
    predictor = Predictor(ROOT / "artifacts")
    points = []
    for engine in (engines[0], engines[-1]):
        n = len(engine["readings"])
        for upto in (5, 30, n):
            cycles = [dict(zip(FEATURES, r)) for r in engine["readings"][:upto]]
            r = predictor.predict(cycles)
            points.append({"engine": engine["id"], "upto": upto, "rul": r.rul, "low": r.low,
                           "high": r.high, "out_of_range_share": r.out_of_range_share,
                           "warned": r.warning is not None})
    fixture = ROOT / "web" / "test" / "fixtures" / "parity.json"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(json.dumps(points, indent=2), encoding="utf-8")
    print(f"wrote {len(points)} parity points to {fixture.relative_to(ROOT).as_posix()}")
    print("engines:", [(e["id"], len(e["cycles"]), e["rul_at_end"]) for e in engines])
    assert np.isfinite([p["rul"] for p in points]).all()


if __name__ == "__main__":
    main()
