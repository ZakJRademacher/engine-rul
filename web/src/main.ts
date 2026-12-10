import "@fontsource/atkinson-hyperlegible-next/latin-400.css";
import "@fontsource/atkinson-hyperlegible-next/latin-600.css";
import "@fontsource/atkinson-hyperlegible-next/latin-700.css";
import "./style.css";
import { renderForecast, renderLife, renderSpark } from "./chart";
import type { Forecast } from "./chart";
import { createSession, predictBatch } from "./infer";
import { allWindows, failsAt, heldShown, highEnd, interval, lowEnd, RANGE_LIMIT, toFailureFlight, trueRulAt } from "./prepare";
import type { Bundle, Count, Engine } from "./prepare";

const REPO_URL = "https://github.com/ZakJRademacher/engine-rul";

// Plain name, NASA's description, unit, decimals for the current reading.
const SHOWN_SENSORS: [string, string, string, string, number][] = [
  ["sensor_4", "Turbine exhaust temperature", "Low-pressure turbine outlet", "°R", 1],
  ["sensor_11", "Compressor pressure", "High-pressure compressor outlet, static", "psia", 2],
  ["sensor_9", "Core shaft speed", "Physical core speed", "rpm", 0],
  ["sensor_12", "Fuel burned per unit of pressure", "Fuel flow to compressor pressure ratio", "pps/psi", 2],
];

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const round = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString("en") : String(Math.round(v)));
const flights = (v: number) => (Math.round(v) === 1 ? "flight" : "flights");
const roundUp = (v: number) => round(lowEnd(v));   // range ends, rounded inward
const roundDown = (v: number) => round(highEnd(v));
const pct = (c: Count) => `${Math.round((100 * c.held) / c.n)}%`;
const reading = (v: number, d: number) =>
  v.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d });

const ICON_OK = `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" fill="currentColor"/><path d="M5 9.5 L8 12 L13 6" stroke="var(--on-status)" stroke-width="2" fill="none"/></svg>`;
const ICON_MISS = `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" fill="currentColor"/><path d="M6 6 L12 12 M12 6 L6 12" stroke="var(--on-status)" stroke-width="2"/></svg>`;
const ICON_WARN = `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M9 1 L17 16 H1 Z" fill="currentColor"/><rect x="8.1" y="6" width="1.8" height="5" fill="var(--on-status)"/><rect x="8.1" y="12.4" width="1.8" height="1.8" fill="var(--on-status)"/></svg>`;
const PLAY_PATH = "M2 1 L13 7 L2 13 Z";
const PAUSE_PATH = "M2 1 H5.5 V13 H2 Z M8.5 1 H12 V13 H8.5 Z";

/** Per engine: flights-left numbers (for the figures) and the same as failure flights (for the charts). */
type View = {
  engine: Engine; shares: number[]; actual: number;
  pred: number[]; lo: number[]; hi: number[]; truth: number[];
  forecast: Forecast;
};

async function main() {
  const base = new URL("./", location.href);
  const [bundle, data] = await Promise.all([
    fetch(new URL("model/bundle.json", base)).then((r) => r.json() as Promise<Bundle>),
    fetch(new URL("demo/engines.json", base)).then((r) => r.json() as Promise<{ opening: string; engines: Engine[] }>),
  ]);
  const session = await createSession(new URL("model/model.onnx", base).href);

  ($("repo-link") as HTMLAnchorElement).href = REPO_URL;
  const T = bundle.test;
  const ceiling = T.ceiling;
  const first = bundle.window; // the model reads this many flights at a time
  $("scores").textContent =
    `On NASA's 100 test engines, this network's typical error is ${T.test_rmse} flights ` +
    `(root mean squared), measured at each engine's last logged flight, where the likely range ` +
    `held the true answer for ${T.last_flight.held} of ${T.last_flight.n} engines. Replayed at ` +
    `every flight from the ${first}th, as on this page, the full range held ${pct(T.every_flight.in_reach)} ` +
    `of the time, and "not before" held ${pct(T.every_flight.beyond_reach)}.`;

  const cache = new Map<string, Promise<View>>();
  const viewFor = (engine: Engine) => {
    let v = cache.get(engine.id);
    if (!v) {
      v = (async () => {
        const { batch, shares } = allWindows(engine, bundle);
        const pred = await predictBatch(session, batch, bundle);
        const ranges = pred.map((p) => interval(p, bundle.calibrator));
        const lo = ranges.map((r) => r[0]), hi = ranges.map((r) => r[1]);
        const truth = pred.map((_, k) => trueRulAt(engine, k + 1));
        const at = (vals: number[]) => vals.map((v, k) => toFailureFlight(engine.cycles[k], v));
        const beyond = pred.map((p) => p >= ceiling);
        return { engine, shares, actual: failsAt(engine), pred, lo, hi, truth,
          forecast: { guess: at(pred), lo: at(lo), hi: at(hi), beyond } };
      })();
      cache.set(engine.id, v);
    }
    return v;
  };

  // Sensor boxes are built once; only their plots and readings redraw.
  const grid = $("sensors");
  const plots: HTMLElement[] = [];
  const nows: HTMLElement[] = [];
  for (const [, label, detail] of SHOWN_SENSORS) {
    const box = document.createElement("div");
    box.className = "sensor";
    box.innerHTML = `<div class="sensor-head"><h3></h3><p class="now"></p></div><p class="detail"></p><div class="spark-host"></div>`;
    box.querySelector("h3")!.textContent = label;
    box.querySelector(".detail")!.textContent = detail;
    grid.appendChild(box);
    plots.push(box.querySelector(".spark-host")!);
    nows.push(box.querySelector(".now")!);
  }

  const slider = $("cycle") as HTMLInputElement;
  let current: View | null = null;

  const draw = () => {
    if (!current) return;
    const t = Number(slider.value);
    const v = current;
    const { engine, shares, forecast } = v;
    const k = t - 1;
    const flight = engine.cycles[k];
    const [pred, lo, hi, truth] = [v.pred[k], v.lo[k], v.hi[k], v.truth[k]];
    const last = engine.cycles[engine.cycles.length - 1];
    $("cycle-text").textContent = `Flight ${flight} of ${last}`;
    const beyond = forecast.beyond[k];
    $("lead").textContent = beyond ? `After flight ${flight}, the model can only say` : `After flight ${flight}, the model expects`;
    $("pred").textContent = beyond ? `${roundUp(lo)}+` : round(pred);
    $("unit").textContent = beyond ? "more flights" : `more ${flights(pred)}`;
    $("pred-note").textContent = beyond
      ? `Too far off to call: not before flight ${roundUp(forecast.lo[k])}`
      : `So failure around flight ${round(forecast.guess[k])}`;
    $("likely").textContent = beyond || !Number.isFinite(hi) ? `at least ${roundUp(lo)} more` : `${roundUp(lo)} to ${roundDown(hi)} more`;
    $("likely-note").textContent = engine.subset !== "FD001" ? "No hit rate: measured only in familiar conditions" : beyond
      ? `"At least" held at ${pct(T.every_flight.beyond_reach)} of test flights`
      : `Held the truth at ${pct(T.every_flight.in_reach)} of test flights`;
    $("actual").textContent = `${round(truth)} ${flights(truth)} left`;
    $("actual-note").textContent = `It failed at flight ${v.actual}`;
    const ok = heldShown(lo, hi, pred, truth, ceiling);
    const verdict = $("verdict");
    verdict.className = `stat-note verdict ${ok ? "ok" : "miss"}`;
    verdict.innerHTML = `${ok ? ICON_OK : ICON_MISS}<span>${beyond
      ? (ok ? "At least that many: held" : "Fewer than that: missed")
      : (ok ? "Inside the likely range" : "Outside the likely range")}</span>`;

    let held = 0;
    for (let i = first - 1; i <= k; i++) if (heldShown(v.lo[i], v.hi[i], v.pred[i], v.truth[i], ceiling)) held++;
    $("held").textContent = (engine.subset === "FD001"
      ? `While failure is far off, the model can only say "not before" (the shaded region): its ` +
        `training answers stopped at 125 flights left, so it never learned to count further. Once ` +
        `its guess drops under ${ceiling}, it gives a forecast and a likely range. `
      : "This engine flew in conditions the model never saw, so its forecasts are wildly off; the " +
        "warning above is how the page says not to trust them. ") +
      `From flight ${first} to now, what it said held at ${held} of ${t - first + 1} flights.`;

    const status = $("status");
    const warned = shares[k] > RANGE_LIMIT;
    status.className = `status ${warned ? "warn" : "ok"}`;
    status.innerHTML = warned
      ? `${ICON_WARN}<span>${Math.round(shares[k] * 100)}% of these readings are unlike anything the model trained on. Don't trust this guess.</span>`
      : `${ICON_OK}<span>These readings look like the engines the model learned from.</span>`;

    renderLife($("life"), { now: flight, guess: forecast.guess[k], lo: forecast.lo[k], hi: forecast.hi[k],
      actual: v.actual, beyond });
    renderForecast($("chart"), forecast, v.actual, t, engine.cycles, first);
    SHOWN_SENSORS.forEach(([name, , , unit, d], s) => {
      const j = bundle.features.indexOf(name);
      nows[s].textContent = `${reading(engine.readings[k][j], d)} ${unit}`;
      renderSpark(plots[s], engine.readings.map((r) => r[j]), t, bundle.window);
    });
  };

  const renderTable = (v: View) => {
    const rows = v.engine.cycles
      .map((c, k) => ({ c, k }))
      .filter(({ k }) => k >= first - 1 && (k % 10 === 9 || k === v.engine.cycles.length - 1))
      .map(({ c, k }) => {
        const far = v.forecast.beyond[k];
        return `<tr><td>${c}</td><td>${far ? "too far to call" : round(v.pred[k])}</td>` +
          `<td>${far ? `at least ${roundUp(v.lo[k])}` : `${roundUp(v.lo[k])} to ${roundDown(v.hi[k])}`}</td>` +
          `<td>${round(v.truth[k])}</td>` +
          `<td>${far ? `not before ${roundUp(v.forecast.lo[k])}` : round(v.forecast.guess[k])}</td></tr>`;
      });
    $("table").innerHTML = `<table><thead><tr><th scope="col">Flight</th><th scope="col">Guess, flights left</th>` +
      `<th scope="col">Likely range</th><th scope="col">Actually left</th><th scope="col">Forecast failure flight</th>` +
      `</tr></thead><tbody>${rows.join("")}</tbody></table>` +
      `<p class="table-note">Engine ${v.engine.unit} actually failed at flight ${v.actual}.</p>`;
  };

  const select = async (engine: Engine, button: HTMLButtonElement) => {
    stop();
    for (const b of document.querySelectorAll<HTMLButtonElement>("#engines button")) {
      b.setAttribute("aria-checked", String(b === button));
      b.tabIndex = b === button ? 0 : -1;
    }
    current = await viewFor(engine);
    slider.min = String(Math.min(first, engine.readings.length));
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
    const familiar = engine.subset === "FD001";
    b.innerHTML = `<span class="name">Engine ${engine.unit}</span>` +
      `<span class="sub">${familiar ? `${engine.readings.length} flights logged` : "Unfamiliar conditions"}</span>`;
    if (!familiar) b.classList.add("stranger");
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

  // Play: walk through the engine's life one flight at a time.
  const play = $("play") as HTMLButtonElement;
  const playText = $("play-text");
  const playIcon = document.getElementById("play-icon")!;
  let timer = 0;
  function stop() {
    window.clearInterval(timer);
    timer = 0;
    playText.textContent = "Play its life";
    playIcon.setAttribute("d", PLAY_PATH);
  }
  play.addEventListener("click", () => {
    if (timer) return stop();
    if (Number(slider.value) >= Number(slider.max)) slider.value = slider.min;
    playText.textContent = "Pause";
    playIcon.setAttribute("d", PAUSE_PATH);
    timer = window.setInterval(() => {
      const next = Number(slider.value) + 1;
      if (next > Number(slider.max)) return stop();
      slider.value = String(next);
      draw();
    }, 40);
  });

  // Charts are drawn at their real width, so redraw when the width changes.
  let lastWidth = 0;
  new ResizeObserver(([entry]) => {
    const w = Math.round(entry.contentRect.width);
    if (w !== lastWidth) { lastWidth = w; draw(); }
  }).observe($("chart"));

  // Start on the typical engine (middle lifespan), not the best-looking one.
  const start = data.engines.find((e) => e.id === data.opening) ?? data.engines[0];
  await select(start, buttons[data.engines.indexOf(start)]);
}

main().catch((err) => {
  $("lead").textContent = `The model could not load: ${err instanceof Error ? err.message : String(err)}`;
});
