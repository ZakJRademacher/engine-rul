import "./style.css";
import { renderGauge, renderSpark, renderTimeline } from "./chart";
import type { Series } from "./chart";
import { createSession, predictBatch } from "./infer";
import { allWindows, interval, RANGE_LIMIT, trueRulAt } from "./prepare";
import type { Bundle, Engine } from "./prepare";

const REPO_URL = "https://github.com/ZakJRademacher/engine-rul";

// Sensor names from NASA's data description.
const SHOWN_SENSORS: [string, string][] = [
  ["sensor_4", "Low-pressure turbine outlet temperature (°R)"],
  ["sensor_11", "Compressor outlet static pressure (psia)"],
  ["sensor_12", "Fuel flow to pressure ratio"],
  ["sensor_7", "Compressor outlet total pressure (psia)"],
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const round = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString("en") : String(Math.round(v)));

type View = { engine: Engine; series: Series; shares: number[] };

async function main() {
  const base = new URL("./", location.href);
  const [bundle, data] = await Promise.all([
    fetch(new URL("model/bundle.json", base)).then((r) => r.json() as Promise<Bundle>),
    fetch(new URL("demo/engines.json", base)).then((r) => r.json() as Promise<{ engines: Engine[] }>),
  ]);
  const session = await createSession(new URL("model/model.onnx", base).href);

  ($("repo-link") as HTMLAnchorElement).href = REPO_URL;
  $("scores").textContent =
    `This exported network's error on NASA's 100 FD001 test engines is ${bundle.test.test_rmse} ` +
    `cycles (root mean squared). At each test engine's last recorded cycle, its range held the ` +
    `true answer for ${bundle.test.covered} of ${bundle.test.n_test} engines.`;

  const cache = new Map<string, Promise<View>>();
  const viewFor = (engine: Engine) => {
    let v = cache.get(engine.id);
    if (!v) {
      v = (async () => {
        const { batch, shares } = allWindows(engine, bundle);
        const pred = await predictBatch(session, batch, bundle);
        const ranges = pred.map((p) => interval(p, bundle.calibrator));
        const truth = pred.map((_, k) => trueRulAt(engine, k + 1));
        return { engine, shares, series: { pred, lo: ranges.map((r) => r[0]), hi: ranges.map((r) => r[1]), truth } };
      })();
      cache.set(engine.id, v);
    }
    return v;
  };

  const slider = $("cycle") as HTMLInputElement;
  let current: View | null = null;

  const draw = () => {
    if (!current) return;
    const t = Number(slider.value);
    const { engine, series, shares } = current;
    const k = t - 1;
    const cycle = engine.cycles[k];
    $("cycle-text").textContent = `Cycle ${cycle} of ${engine.cycles[engine.cycles.length - 1]}`;
    $("pred").textContent = round(series.pred[k]);
    $("readout-label").textContent = `Predicted cycles left at cycle ${cycle}`;
    $("range").textContent =
      `Range ${round(series.lo[k])} to ${round(series.hi[k])}. Actually ${round(series.truth[k])} left.`;
    let held = 0;
    for (let i = 0; i <= k; i++) if (series.lo[i] <= series.truth[i] && series.truth[i] <= series.hi[i]) held++;
    $("held").textContent =
      `For this engine, the range held the true answer at ${held} of the ${t} cycles shown so far.`;

    const status = $("status");
    const warned = shares[k] > RANGE_LIMIT;
    status.className = `status ${warned ? "warn" : "ok"}`;
    status.innerHTML = warned
      ? `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M9 1 L17 16 H1 Z" fill="currentColor"/><rect x="8.1" y="6" width="1.8" height="5" fill="var(--panel)"/><rect x="8.1" y="12.4" width="1.8" height="1.8" fill="var(--panel)"/></svg>
         <span>Warning: ${Math.round(shares[k] * 100)}% of these readings are outside anything the model trained on. Don't trust this number.</span>`
      : `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" fill="currentColor"/><path d="M5 9.5 L8 12 L13 6" stroke="var(--panel)" stroke-width="2" fill="none"/></svg>
         <span>Readings look like the engines the model learned from.</span>`;

    renderGauge($("gauge") as unknown as SVGSVGElement, series.pred[k], series.lo[k], series.hi[k], series.truth[k]);
    renderTimeline($("chart"), series, t, engine.cycles);
    const grid = $("sensors");
    grid.replaceChildren();
    for (const [name, label] of SHOWN_SENSORS) {
      const j = bundle.features.indexOf(name);
      const box = document.createElement("div");
      box.className = "sensor";
      const h = document.createElement("h3");
      h.textContent = label;
      const plot = document.createElement("div");
      box.append(h, plot);
      grid.appendChild(box);
      renderSpark(plot, engine.readings.map((r) => r[j]), t, bundle.window);
    }
  };

  const renderTable = (view: View) => {
    const rows = view.engine.cycles
      .map((c, k) => ({ c, k }))
      .filter(({ k }) => k % 10 === 9 || k === view.engine.cycles.length - 1)
      .map(({ c, k }) => `<tr><td>${c}</td><td>${round(view.series.pred[k])}</td>` +
        `<td>${round(view.series.lo[k])}–${round(view.series.hi[k])}</td><td>${round(view.series.truth[k])}</td></tr>`);
    $("table").innerHTML = `<table><thead><tr><th>Cycle</th><th>Predicted</th><th>Range</th>` +
      `<th>True</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
  };

  const select = async (engine: Engine, button: HTMLButtonElement) => {
    for (const b of document.querySelectorAll<HTMLButtonElement>("#engines button")) {
      b.setAttribute("aria-checked", String(b === button));
      b.tabIndex = b === button ? 0 : -1;
    }
    current = await viewFor(engine);
    slider.max = String(engine.readings.length);
    slider.value = String(engine.readings.length);
    renderTable(current);
    draw();
  };

  const holder = $("engines");
  const buttons = data.engines.map((engine) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "radio");
    b.innerHTML = engine.subset === "FD001"
      ? `Engine ${engine.unit}`
      : `Engine ${engine.unit} <span class="sub">from other flight conditions</span>`;
    b.addEventListener("click", () => select(engine, b));
    holder.appendChild(b);
    return b;
  });
  holder.addEventListener("keydown", (ev) => {
    const i = buttons.findIndex((b) => b.getAttribute("aria-checked") === "true");
    const step = ev.key === "ArrowRight" || ev.key === "ArrowDown" ? 1 : ev.key === "ArrowLeft" || ev.key === "ArrowUp" ? -1 : 0;
    if (!step) return;
    ev.preventDefault();
    const next = buttons[(i + step + buttons.length) % buttons.length];
    next.focus();
    next.click();
  });

  slider.addEventListener("input", () => { stop(); draw(); });

  // Play: walk through the engine's life one cycle at a time.
  const play = $("play") as HTMLButtonElement;
  let timer = 0;
  const stop = () => { window.clearInterval(timer); timer = 0; play.textContent = "Play"; };
  play.addEventListener("click", () => {
    if (timer) return stop();
    if (Number(slider.value) >= Number(slider.max)) slider.value = "1";
    play.textContent = "Pause";
    timer = window.setInterval(() => {
      const next = Number(slider.value) + 1;
      if (next > Number(slider.max)) return stop();
      slider.value = String(next);
      draw();
    }, 40);
  });

  // Start on the engine that gets closest to failure.
  const start = data.engines.reduce((a, b) => (b.subset === "FD001" && b.rul_at_end < a.rul_at_end ? b : a));
  await select(start, buttons[data.engines.indexOf(start)]);
}

main().catch((err) => {
  $("range").textContent = `The model could not load: ${err instanceof Error ? err.message : String(err)}`;
});
