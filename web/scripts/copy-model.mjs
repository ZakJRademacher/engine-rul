// Copies the exported model into public/,
// so the page and its tests always use exactly what the Python side exported.
import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const web = join(dirname(fileURLToPath(import.meta.url)), "..");
const artifacts = join(web, "..", "artifacts");

mkdirSync(join(web, "public", "model"), { recursive: true });
for (const f of ["model.onnx", "bundle.json"]) {
  copyFileSync(join(artifacts, f), join(web, "public", "model", f));
}
// ONNX Runtime's WebAssembly file is bundled by Vite itself (see dist/assets).
