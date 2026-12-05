// The page must give the same answers as the Python service: same preparation,
// same ONNX model, same ranges and same drift warning.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { beforeAll, expect, it } from "vitest";
import { createSession, predictBatch } from "../src/infer";
import { allWindows, interval, RANGE_LIMIT } from "../src/prepare";
import type { Bundle, Engine } from "../src/prepare";

const pub = join(__dirname, "..", "public");
const bundle = JSON.parse(readFileSync(join(pub, "model", "bundle.json"), "utf8")) as Bundle;
const { engines } = JSON.parse(readFileSync(join(pub, "demo", "engines.json"), "utf8")) as {
  engines: Engine[];
};
type Point = { engine: string; upto: number; rul: number; low: number; high: number;
  out_of_range_share: number; warned: boolean };
const points = JSON.parse(readFileSync(join(__dirname, "fixtures", "parity.json"), "utf8")) as Point[];

let session: Awaited<ReturnType<typeof createSession>>;
beforeAll(async () => {
  session = await createSession(new Uint8Array(readFileSync(join(pub, "model", "model.onnx"))));
});

it.each(points)("$engine at cycle row $upto matches the Python service", async (p) => {
  const engine = engines.find((e) => e.id === p.engine)!;
  const { batch, shares } = allWindows(engine, bundle);
  const preds = await predictBatch(session, batch, bundle);
  const rul = preds[p.upto - 1];
  const [low, high] = interval(rul, bundle.calibrator);
  // Python rounds to 0.01, so allow half of that.
  expect(rul).toBeCloseTo(p.rul, 2);
  expect(low).toBeCloseTo(p.low, 1);
  expect(high).toBeCloseTo(p.high, 1);
  expect(shares[p.upto - 1]).toBeCloseTo(p.out_of_range_share, 3);
  expect(shares[p.upto - 1] > RANGE_LIMIT).toBe(p.warned);
});
