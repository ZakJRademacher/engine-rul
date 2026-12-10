import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { failsAt, heldShown, highEnd, inRange, lowEnd, interval, outOfRangeShare, scaleRows, toFailureFlight, trueRulAt, windowRows } from "../src/prepare";
import type { Bundle, Engine } from "../src/prepare";

const readings = [[1], [2], [3], [4], [5]];

describe("windowRows", () => {
  it("takes the last rows up to a cycle", () => {
    expect(windowRows(readings, 5, 3)).toEqual([[3], [4], [5]]);
    expect(windowRows(readings, 3, 3)).toEqual([[1], [2], [3]]);
  });
  it("pads a short history with its first reading", () => {
    expect(windowRows(readings, 2, 4)).toEqual([[1], [1], [1], [2]]);
  });
  it("rejects cycles that do not exist", () => {
    expect(() => windowRows(readings, 0, 3)).toThrow();
    expect(() => windowRows(readings, 6, 3)).toThrow();
  });
});

const bundle = {
  scaler: { features: ["a", "b"], min: [10, 0], span: [4, 2] },
  calibrator: { alpha: 0.1, edges: [50, 100], low: [-8, -30, -29], high: [8, 31, 74] },
} as unknown as Bundle;

it("scales with the training min and span", () => {
  expect(scaleRows([[12, 1], [10, 2]], bundle)).toEqual([[0.5, 0.5], [0, 1]]);
});

it("counts readings outside the training range plus margin", () => {
  // 1.2 and -0.2 are outside [-0.1, 1.1]; 1.05 is inside
  expect(outOfRangeShare([[0.5, 1.2], [-0.2, 1.05]])).toBe(0.5);
});

describe("interval", () => {
  it("uses the band the prediction falls in", () => {
    expect(interval(30, bundle.calibrator)).toEqual([22, 38]);
    expect(interval(70, bundle.calibrator)).toEqual([40, 101]);
    expect(interval(120, bundle.calibrator)).toEqual([91, 194]);
  });
  it("puts a prediction exactly on an edge in the band above, like numpy", () => {
    expect(interval(50, bundle.calibrator)).toEqual([20, 81]);
  });
  it("never goes below zero", () => {
    expect(interval(3, bundle.calibrator)[0]).toBe(0);
  });
  it("treats a null end as unbounded, as the Python calibrator saves it", () => {
    const cal = { alpha: 0.1, edges: [], low: [null], high: [null] };
    expect(interval(40, cal)).toEqual([0, Infinity]);
  });
});

it("says whether the range held the truth, counting both ends as inside", () => {
  expect(inRange(10, 26, 21)).toBe(true);
  expect(inRange(10, 26, 10)).toBe(true);
  expect(inRange(10, 26, 26)).toBe(true);
  expect(inRange(10, 26, 27)).toBe(false);
  expect(inRange(10, 26, 9)).toBe(false);
  expect(inRange(0, Infinity, 500)).toBe(true);
});

describe("failure flight", () => {
  it("adds the flights left to the current flight", () => {
    expect(toFailureFlight(303, 18)).toBe(321);
    expect(toFailureFlight(1, 0)).toBe(1);
  });
  it("is the last logged flight plus NASA's answer", () => {
    const engine = { cycles: [1, 2, 3, 4, 5], readings, rul_at_end: 20 } as unknown as Engine;
    expect(failsAt(engine)).toBe(25);
  });
  it("stays the same at every flight of every demo engine, so the real failure is one fixed point", () => {
    const { engines } = JSON.parse(
      readFileSync(new URL("../public/demo/engines.json", import.meta.url), "utf8")) as { engines: Engine[] };
    expect(failsAt(engines.find((e) => e.id === "FD001-86")!)).toBe(199); // 110 logged + 89 left
    for (const engine of engines) {
      engine.cycles.forEach((flight, k) =>
        expect(toFailureFlight(flight, trueRulAt(engine, k + 1))).toBe(failsAt(engine)));
    }
  });
});

it("works out the true cycles left from the answer at the end", () => {
  const engine = { readings, rul_at_end: 20 } as unknown as Engine;
  expect(trueRulAt(engine, 5)).toBe(20);
  expect(trueRulAt(engine, 1)).toBe(24);
});

it("compares at float32 precision, like the Python service", () => {
  // Same answers as engine_rul.drift.out_of_range_share on float32 input:
  // values on the limits count as inside, the next float32 step out does not.
  expect(outOfRangeShare([[1.1], [-0.1], [1.0999]])).toBe(0);
  expect(outOfRangeShare([[1.1000001]])).toBe(1);
  expect(outOfRangeShare([[-0.1000001]])).toBe(1);
});

describe("what the page claims", () => {
  it("checks the full range below the ceiling and only the low end at or above it", () => {
    // same cases as the Python test: guess 30, range 20-40, truth 45 -> miss;
    // guess 120 (beyond 100), "at least 90", truth 300 -> held; truth 80 -> miss
    expect(heldShown(20, 40, 30, 45, 100)).toBe(false);
    expect(heldShown(90, 200, 120, 300, 100)).toBe(true);
    expect(heldShown(90, 200, 120, 80, 100)).toBe(false);
    expect(heldShown(90, 200, 100, 300, 100)).toBe(true); // 100 itself is beyond
  });
});
describe("rounding the range for display", () => {
  it("rounds the low end up and the high end down, so whole-flight answers keep their verdict", () => {
    // bound 218.43: truth 218 is a miss, and "not before 219" says so too
    expect(lowEnd(218.43)).toBe(219);
    expect(highEnd(26.8)).toBe(26);
    expect(lowEnd(10)).toBe(10);
    expect(highEnd(26)).toBe(26);
    for (const [lo, hi, truth] of [[218.43, 300, 218], [9.2, 26.8, 27], [9.2, 26.8, 10]]) {
      expect(inRange(lowEnd(lo), highEnd(hi), truth)).toBe(inRange(lo, hi, truth));
    }
  });
});