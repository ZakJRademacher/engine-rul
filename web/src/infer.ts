// Running the exported ONNX model with ONNX Runtime Web (WebAssembly, one thread).
import * as ort from "onnxruntime-web/wasm";
import type { Bundle } from "./prepare";

export async function createSession(model: string | Uint8Array, wasmBase?: string) {
  ort.env.wasm.numThreads = 1; // threads need cross-origin isolation, which Pages lacks
  if (wasmBase) ort.env.wasm.wasmPaths = wasmBase;
  return ort.InferenceSession.create(model as never, { executionProviders: ["wasm"] });
}

/** Cycles left for each window in the batch, never below 0. */
export async function predictBatch(
  session: ort.InferenceSession, batch: Float32Array, bundle: Bundle,
): Promise<number[]> {
  const per = bundle.window * bundle.features.length;
  const n = batch.length / per;
  const input = new ort.Tensor("float32", batch, [n, bundle.window, bundle.features.length]);
  const out = await session.run({ window: input });
  return Array.from(out.rul.data as Float32Array, (v) => Math.max(0, v));
}
