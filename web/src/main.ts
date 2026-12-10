import "@fontsource/atkinson-hyperlegible-next/latin-400.css";
import "@fontsource/atkinson-hyperlegible-next/latin-600.css";
import "@fontsource/atkinson-hyperlegible-next/latin-700.css";
import "./style.css";
import { ALL_LAYERS, renderSpark, renderTimeline } from "./chart";
import type { Layer, Series, Show } from "./chart";
import { createSession, predictBatch } from "./infer";
import { allWindows, inRange, interval, RANGE_LIMIT, trueRulAt } from "./prepare";
import type { Bundle, Engine } from "./prepare";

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
const reading = (v: number, d: number) =>
  v.toLocaleString("en", { minimumFractionDigits: d, maximumFractionDigits: d });

const ICON_OK = `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" fill="currentColor"/><path d="M5 9.5 L8 12 L13 6" stroke="var(--on-status)" stroke-width="2" fill="none"/></svg>`;
const ICON_MISS = `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" fill="currentColor"/><path d="M6 6 L12 12 M12 6 L6 12" stroke="var(--on-status)" stroke-width="2"/></svg>`;
const ICON_WARN = `<svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><path d="M9 1 L17 16 H1 Z" fill="currentColor"/><rect x="8.1" y="6" width="1.8" height="5" fill="var(--on-status)"/><rect x="8.1" y="12.4" width="1.8" height="1.8" fill="var(--on-status)"/></svg>`;
const PLAY_PATH = "M2 1 L13 7 L2 13 Z";
const PAUSE_PATH = "M2 1 H5.5 V13 H2 Z M8.5 1 H12 V13 H8.5 Z";

type View = { engine: Engine; series: Series; shares: number[] };
type Step = { layers: Layer[]; focus: Layer[]; text: string };

/** The chart tour: one layer at a time, in words, with this engine's own numbers. */
function tourSteps({ engine, series }: View): Step[] {
  const n = series.pred.length;
  const first = round(series.truth[0]), end = round(series.truth[n - 1]);
  const lastFlight = engine.cycles[n - 1], lastGuess = round(series.pred[n - 1]);
  const everything: Layer[] = ["truth", "pred", "band", "cap"];
  return [
    { layers: ["truth"], focus: ["truth"], text:
      `Start with the orange line: the real answer. Read the chart left to right, one flight at a ` +
      `time. After its first flight, engine ${engine.unit} had ${first} flights left before it would ` +
      `fail. Every flight uses one up, so the line slopes steadily down. NASA's log stops at flight ` +
      `${lastFlight}, with ${end} still to go.` },
    { layers: ["truth", "pred"], focus: ["pred"], text:
      `The blue line is the model's guess. After every flight it reads the last 30 flights of sensor ` +
      `data and estimates how many flights are left. The closer blue is to orange, the better the guess.` },
    { layers: ["truth", "pred", "band"], focus: ["band"], text:
      `The shaded area is the likely range around each guess. It is meant to contain the real answer ` +
      `9 times in 10. Wherever the orange line runs through the shading, the range was right.` },
    engine.subset === "FD001"
      ? { layers: everything, focus: ["pred", "cap"], text:
        `Why is the blue line flat at first? While the model was learning, every answer above 125 was ` +
        `counted as 125, so it never learned to say more. Early on, with hundreds of flights still to ` +
        `go, it can only say "about 125". Near the end it closes in: its last guess was ${lastGuess}, ` +
        `and the real answer was ${end}.` }
      : { layers: everything, focus: ["pred"], text:
        `This engine flew in conditions the model never saw, so the blue line shoots off the top: its ` +
        `guesses run into the thousands. The red warning above the chart is how the page tells you ` +
        `not to trust them.` },
  ];
}

async function main() {
  const base = new URL("./", location.href);
  const [bundle, data] = await Promise.all([
    fetch(new URL("model/bundle.json", base)).then((r) => r.json() as Promise<Bundle>),
    fetch(new URL("demo/engines.json", base)).then((r) => r.json() as Promise<{ engines: Engine[] }>),
  ]);
  const session = await createSession(new URL("model/model.onnx", base).href);

  ($("repo-link") as HTMLAnchorElement).href = REPO_URL;
  $("scores").textContent =
    `On NASA's 100 test engines, this network's typical error is ${bundle.test.test_rmse} flights ` +
    `(root mean squared). At each engine's last recorded flight, the likely range held the true ` +
    `answer for ${bundle.test.covered} of ${bundle.test.n_test} engines.`;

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

  // Sensor boxes are built once per engine; only their plots redraw.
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
  let step: number | null = 0; // position in the chart tour; null once it is done or skipped

  const shown = (): Show => {
    if (step === null || !current) return ALL_LAYERS;
    const s = tourSteps(current)[step];
    return { layers: new Set(s.layers), focus: s.focus };
  };
  const renderGuide = () => {
    const open = step !== null && current !== null;
    $("guide").hidden = !open;
    $("guide-open").hidden = open;
    $("held").hidden = open; // the caption would jump ahead of the tour
    if (!open) return;
    const steps = tourSteps(current!);
    $("guide-count").textContent = `How to read this chart: step ${step! + 1} of ${steps.length}`;
    $("guide-text").textContent = steps[step!].text;
    ($("guide-back") as HTMLButtonElement).disabled = step === 0;
    $("guide-next").textContent = step === steps.length - 1 ? "Done, show everything" : "Next";
  };
  const draw = () => {
    if (!current) return;
    const t = Number(slider.value);
    const { engine, series, shares } = current;
    const k = t - 1;
    const flight = engine.cycles[k];
    const [pred, lo, hi, truth] = [series.pred[k], series.lo[k], series.hi[k], series.truth[k]];
    const last = engine.cycles[engine.cycles.length - 1];
    $("cycle-text").textContent = `Flight ${flight} of ${last}`;
    $("lead").textContent = `After flight ${flight}, the model expects`;
    $("pred").textContent = round(pred);
    $("unit").textContent = `more ${flights(pred)}`;
    $("likely").textContent = Number.isFinite(hi) ? `${round(lo)} to ${round(hi)}` : `at least ${round(lo)}`;
    $("actual").textContent = `${round(truth)} ${flights(truth)} left`;
    const ok = inRange(lo, hi, truth);
    const verdict = $("verdict");
    verdict.className = `stat-note verdict ${ok ? "ok" : "miss"}`;
    verdict.innerHTML = `${ok ? ICON_OK : ICON_MISS}<span>${ok ? "Inside" : "Outside"} the likely range</span>`;

    let held = 0;
    for (let i = 0; i <= k; i++) if (inRange(series.lo[i], series.hi[i], series.truth[i])) held++;
    $("held").textContent = `So far the likely range held the real answer at ${held} of ${t} flights. ` +
      (engine.subset === "FD001"
        ? "In training, every answer above 125 was counted as 125, so early in a long life the model " +
          "guesses too low; watch it close in as failure nears."
        : "This engine flew in conditions the model never saw, so its guesses are wildly off. " +
          "The warning above is how the page tells you not to trust them.");

    const status = $("status");
    const warned = shares[k] > RANGE_LIMIT;
    status.className = `status ${warned ? "warn" : "ok"}`;
    status.innerHTML = warned
      ? `${ICON_WARN}<span>${Math.round(shares[k] * 100)}% of these readings are unlike anything the model trained on. Don't trust this guess.</span>`
      : `${ICON_OK}<span>These readings look like the engines the model learned from.</span>`;

    renderTimeline($("chart"), series, t, engine.cycles, shown());
    renderGuide();
    SHOWN_SENSORS.forEach(([name, , , unit, d], s) => {
      const j = bundle.features.indexOf(name);
      nows[s].textContent = `${reading(engine.readings[k][j], d)} ${unit}`;
      renderSpark(plots[s], engine.readings.map((r) => r[j]), t, bundle.window);
    });
  };

  const renderTable = (view: View) => {
    const rows = view.engine.cycles
      .map((c, k) => ({ c, k }))
      .filter(({ k }) => k % 10 === 9 || k === view.engine.cycles.length - 1)
      .map(({ c, k }) => `<tr><td>${c}</td><td>${round(view.series.pred[k])}</td>` +
        `<td>${round(view.series.lo[k])} to ${round(view.series.hi[k])}</td><td>${round(view.series.truth[k])}</td></tr>`);
    $("table").innerHTML = `<table><thead><tr><th scope="col">Flight</th><th scope="col">Guess</th>` +
      `<th scope="col">Likely range</th><th scope="col">Actually left</th></tr></thead><tbody>${rows.join("")}</tbody></table>`;
  };

  const select = async (engine: Engine, button: HTMLButtonElement) => {
    stop();
    for (const b of document.querySelectorAll<HTMLButtonElement>("#engines button")) {
      b.setAttribute("aria-checked", String(b === button));
      b.tabIndex = b === button ? 0 : -1;
    }
    current = await viewFor(engine);
    $("chart-title").textContent = `The guess over engine ${engine.unit}'s life`;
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

  slider.addEventListener("input", () => { stop(); step = null; draw(); });

  // Tour controls. Using the slider or Play ends the tour and shows everything.
  const endTour = (focusId: string) => { step = null; draw(); $(focusId).focus(); };
  $("guide-next").addEventListener("click", () => {
    if (step === null || !current) return;
    if (step + 1 < tourSteps(current).length) { step++; draw(); } else endTour("play");
  });
  $("guide-back").addEventListener("click", () => {
    if (step !== null && step > 0) { step--; draw(); }
  });
  $("guide-skip").addEventListener("click", () => endTour("play"));
  $("guide-open").addEventListener("click", () => {
    stop();
    step = 0;
    slider.value = slider.max;
    draw();
    $("guide-next").focus();
  });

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
    step = null;
    if (Number(slider.value) >= Number(slider.max)) slider.value = "1";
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

  // Start on the engine that gets closest to failure.
  const start = data.engines.reduce((a, b) => (b.subset === "FD001" && b.rul_at_end < a.rul_at_end ? b : a));
  await select(start, buttons[data.engines.indexOf(start)]);
}

main().catch((err) => {
  $("lead").textContent = `The model could not load: ${err instanceof Error ? err.message : String(err)}`;
});
