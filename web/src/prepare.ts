// Turning raw sensor readings into the model's input, exactly as the Python
// service does: last `window` cycles, padded with the first reading, scaled in
// float64, and only then converted to float32.

export type Bundle = {
  version: string;
  window: number;
  features: string[];
  scaler: { features: string[]; min: number[]; span: number[] };
  // null = unbounded (a band had too few calibration points); JSON has no infinity.
  calibrator: { alpha: number; edges: number[]; low: (number | null)[]; high: (number | null)[] };
  test: {
    test_rmse: number; test_nasa: number; covered: number; n_test: number;
    last_flight: Count;
    every_flight: Count & { in_reach: Count; beyond_reach: Count };
    ceiling: number; // at or above this guess, only the low end of the range is shown
  };
};

export type Count = { held: number; n: number };

export type Engine = {
  id: string;
  subset: string;
  unit: number;
  cycles: number[];
  rul_at_end: number;
  readings: number[][]; // [cycle][feature], raw values
  life_percentile?: number; // where its lifespan sits among the 100 test engines
};

export const RANGE_MARGIN = 0.1;
export const RANGE_LIMIT = 0.1;

/** The last `window` readings up to (and including) row `upto - 1`, padded at the front. */
export function windowRows(readings: number[][], upto: number, window: number): number[][] {
  if (upto < 1 || upto > readings.length) throw new Error(`upto ${upto} is outside 1..${readings.length}`);
  const rows = readings.slice(Math.max(0, upto - window), upto);
  while (rows.length < window) rows.unshift(rows[0]);
  return rows;
}

/** Min-max scale each feature with the training numbers (float64 maths). */
export function scaleRows(rows: number[][], bundle: Bundle): number[][] {
  const { min, span } = bundle.scaler;
  return rows.map((r) => r.map((v, j) => (v - min[j]) / span[j]));
}

/** Share of scaled readings outside [-margin, 1 + margin], compared at float32
 *  precision like the Python service: it checks after its float32 cast, and
 *  NumPy 2 rounds the limits to float32 as well. */
export function outOfRangeShare(scaled: number[][], margin = RANGE_MARGIN): number {
  const lo = Math.fround(-margin);
  const hi = Math.fround(1 + margin);
  let out = 0;
  let n = 0;
  for (const r of scaled) for (const raw of r) {
    const v = Math.fround(raw);
    n++;
    if (v < lo || v > hi) out++;
  }
  return out / n;
}

/** Every window from cycle 1 to the end, flattened into one float32 batch. */
export function allWindows(engine: Engine, bundle: Bundle): { batch: Float32Array; shares: number[] } {
  const { window } = bundle;
  const f = bundle.features.length;
  const n = engine.readings.length;
  const batch = new Float32Array(n * window * f);
  const shares: number[] = [];
  for (let t = 1; t <= n; t++) {
    const scaled = scaleRows(windowRows(engine.readings, t, window), bundle);
    shares.push(outOfRangeShare(scaled));
    batch.set(scaled.flat(), (t - 1) * window * f); // float64 -> float32 happens here
  }
  return { batch, shares };
}

/** The range (90% target) for a prediction, using the band it falls in. */
export function interval(pred: number, cal: Bundle["calibrator"]): [number, number] {
  // Same as numpy searchsorted(edges, pred, side="right"): edges at or below pred.
  const band = cal.edges.filter((e) => e <= pred).length;
  const low = cal.low[band] ?? -Infinity;
  const high = cal.high[band] ?? Infinity;
  return [Math.max(0, pred + low), pred + high];
}

/** "After flight f, `left` flights to go" as the flight it fails on: f + left. */
export function toFailureFlight(flight: number, left: number): number {
  return flight + left;
}

/** The flight on which the engine actually fails: its last logged flight plus NASA's answer. */
export function failsAt(engine: Engine): number {
  return engine.cycles[engine.cycles.length - 1] + engine.rul_at_end;
}

/** Whether what the page shows held the truth: the full range below the ceiling,
 *  only "at least lo" at or above it (same rule as the Python scoring). */
export function heldShown(lo: number, hi: number, pred: number, truth: number, ceiling: number): boolean {
  return pred >= ceiling ? truth >= lo : inRange(lo, hi, truth);
}

/** Range ends as whole flights, rounded inward: a whole-number truth is inside the
 *  rounded range exactly when it is inside the real one, so text and verdict agree. */
export const lowEnd = (v: number): number => Math.ceil(v - 1e-9);
export const highEnd = (v: number): number => Math.floor(v + 1e-9);

/** Whether the range [lo, hi] holds the true answer (ends included). */
export function inRange(lo: number, hi: number, truth: number): boolean {
  return lo <= truth && truth <= hi;
}

/** True cycles left at row t (1-based): known because the official answer is at the end. */
export function trueRulAt(engine: Engine, t: number): number {
  return engine.rul_at_end + (engine.readings.length - t);
}
