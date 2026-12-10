"""Write the data the demo page needs, plus a parity fixture for its tests.

- web/public/demo/engines.json: raw readings (the 14 model sensors) for five
  FD001 test engines picked by lifespan (see pick_demo_units), and one FD002
  engine (six flight conditions) to show the drift warning. True cycles left at
  every cycle follow from the official answer at the last cycle:
  truth(t) = RUL_end + (T - t).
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
PERCENTILES = (10, 30, 50, 70, 90)
MIN_LOGGED = 100   # enough logged flights to watch a life unfold


def pick_demo_units(test_df, true_rul, percentiles=PERCENTILES, min_logged=MIN_LOGGED) -> list[int]:
    """The demo's engines, by a rule fixed before looking at any results.

    Lifetime = flights logged + NASA's answer. For each percentile of the
    lifetimes of ALL test engines, take the engine with at least `min_logged`
    flights logged whose lifetime is nearest; ties go to the lower unit number,
    and no engine is used twice. Returned in percentile order.
    """
    logged = test_df.groupby("unit")["cycle"].size()
    life = logged + true_rul.loc[logged.index]
    eligible = sorted(int(u) for u in logged.index[logged >= min_logged])
    picked: list[int] = []
    for target in np.percentile(life.to_numpy(), percentiles):
        left = [u for u in eligible if u not in picked]
        if not left:
            break
        picked.append(min(left, key=lambda u: (abs(life[u] - target), u)))
    return picked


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
    units = pick_demo_units(fd1, rul1)
    engines = [engine_record("FD001", u, fd1, rul1) for u in units]
    for engine, p in zip(engines, PERCENTILES):
        engine["life_percentile"] = p
    _, fd2, rul2 = load_subset("FD002", raw)
    engines.append(engine_record("FD002", 1, fd2, rul2))

    out = ROOT / "web" / "public" / "demo" / "engines.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    opening = engines[PERCENTILES.index(50)]["id"]   # a typical engine, not the best-looking one
    out.write_text(json.dumps({"features": FEATURES, "opening": opening, "engines": engines}), encoding="utf-8")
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
