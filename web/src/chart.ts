// Plain-SVG charts: the engine's life as one line, the forecast over its life,
// and the sensor small multiples. Everything is drawn at the container's real
// pixel width, so text stays at its set size instead of shrinking with a viewBox.
//
// Both charts speak in flight numbers ("fails around flight 321") rather than
// flights left: the real failure is then one fixed point the guess either hits
// or misses, which needs no explaining.

const NS = "http://www.w3.org/2000/svg";

function el<K extends keyof SVGElementTagNameMap>(
  tag: K, attrs: Record<string, string | number> = {}, parent?: Element,
): SVGElementTagNameMap[K] {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  parent?.appendChild(node);
  return node;
}

const niceMax = (v: number, step: number) => Math.max(step, Math.ceil(v / step) * step);
const fmt = (v: number) => (v >= 1000 ? Math.round(v).toLocaleString("en") : String(Math.round(v)));
// Rough width of a label at 13.5px, for deciding which side it fits on.
const textWidth = (s: string) => s.length * 7.4;

export const LABEL_CAP = 125; // training answers above this were counted as this

export type Moment = { now: number; guess: number; lo: number; hi: number; actual: number };

/** The engine's life on one axis: flown so far, where the model expects failure, where it failed. */
export function renderLife(host: HTMLElement, m: Moment): void {
  host.replaceChildren();
  // clientWidth includes the host's padding; the drawing gets only the content box.
  const pad = getComputedStyle(host);
  const W = Math.max(280, host.clientWidth - parseFloat(pad.paddingLeft) - parseFloat(pad.paddingRight));
  const narrow = W < 560;
  const H = 150, M = { l: 10, r: 10 }, rail = 62;
  const reach = Math.max(m.actual, m.now, Math.min(m.hi, m.actual + 100));
  const max = niceMax(reach * 1.12, 50);
  const x = (v: number) => M.l + (Math.min(Math.max(v, 0), max) / max) * (W - M.l - M.r);
  const offScale = m.guess > max;

  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `The engine has flown ${m.now} flights. The model expects it to fail around flight ` +
      `${fmt(m.guess)}, likely between ${fmt(m.lo)} and ${fmt(m.hi)}. It actually failed at flight ${m.actual}.` }, host);

  // Scale along the bottom.
  const step = max > 600 ? 200 : narrow ? 100 : 50;
  for (let v = 0; v <= max; v += step) {
    el("line", { class: "life-tick", x1: x(v), x2: x(v), y1: H - 26, y2: H - 20 }, svg);
    el("text", { class: "tick", x: x(v), y: H - 4, "text-anchor": v === 0 ? "start" : v === max ? "end" : "middle" }, svg)
      .textContent = v === 0 ? "flight 0" : String(v);
  }

  el("rect", { class: "life-rail", x: M.l, y: rail - 3, width: W - M.l - M.r, height: 6, rx: 3 }, svg);
  el("rect", { class: "life-flown", x: x(0), y: rail - 8, width: Math.max(4, x(m.now) - x(0)), height: 16, rx: 8 }, svg);
  if (!offScale) {
    el("rect", { class: "band", x: x(m.lo), y: rail - 14, width: Math.max(4, x(m.hi) - x(m.lo)), height: 28, rx: 6 }, svg);
  }

  // The real failure: an orange stem down to its label.
  el("line", { class: "life-actual", x1: x(m.actual), x2: x(m.actual), y1: rail - 14, y2: rail + 26 }, svg);
  el("circle", { class: "dot-truth", cx: x(m.actual), cy: rail + 26, r: 5 }, svg);
  // The guess: a blue stem up to its label.
  el("line", { class: "life-guess", x1: x(m.guess), x2: x(m.guess), y1: rail - 30, y2: rail + 14 }, svg);
  el("circle", { class: "dot-pred", cx: x(m.guess), cy: rail - 30, r: 5 }, svg);

  // Labels: guess above, now and actual below, each pushed to the side it fits on.
  const guessText = offScale ? `model's guess: flight ${fmt(m.guess)}, off the scale`
    : narrow ? `guess: flight ${fmt(m.guess)}` : `model's guess: around flight ${fmt(m.guess)}`;
  const gw = textWidth(guessText);
  const gAnchor = x(m.guess) + gw / 2 > W ? "end" : x(m.guess) - gw / 2 < 0 ? "start" : "middle";
  el("text", { class: "direct", x: x(m.guess) + (gAnchor === "end" ? 4 : gAnchor === "start" ? -4 : 0), y: rail - 42,
    "text-anchor": gAnchor }, svg).textContent = guessText;

  const nowText = `now: flight ${m.now}`;
  const nowFitsLeft = x(m.now) - textWidth(nowText) > 0;
  el("text", { class: "label-soft", x: nowFitsLeft ? x(m.now) - 6 : x(0), y: rail + 30,
    "text-anchor": nowFitsLeft ? "end" : "start" }, svg).textContent = nowText;

  const actualText = narrow ? `failed: flight ${m.actual}` : `actually failed: flight ${m.actual}`;
  const fitsRight = x(m.actual) + 10 + textWidth(actualText) < W;
  el("text", { class: "direct", x: fitsRight ? x(m.actual) + 10 : x(m.actual) - 10, y: rail + 30 + (fitsRight ? 0 : 20),
    "text-anchor": fitsRight ? "start" : "end" }, svg).textContent = actualText;
}

export type Forecast = { guess: number[]; lo: number[]; hi: number[] };

/** How the forecast failure flight moved over the engine's life, against the real one. */
export function renderForecast(host: HTMLElement, f: Forecast, actual: number, t: number, cycles: number[]): void {
  host.replaceChildren();
  const W = Math.max(300, host.clientWidth);
  const narrow = W < 560;
  const H = Math.round(Math.min(440, Math.max(300, W * 0.44)));
  const M = { l: 44, r: narrow ? 70 : 96, t: 34, b: 52 };
  const n = f.guess.length;
  const yMax = niceMax(Math.min(Math.max(actual, ...f.hi), actual + 150), 50);
  const x = (i: number) => M.l + ((i - 1) / Math.max(1, n - 1)) * (W - M.l - M.r);
  const y = (v: number) => H - M.b - (Math.min(Math.max(v, 0), yMax) / yMax) * (H - M.t - M.b);
  const k = t - 1;

  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `The model's forecast of the failure flight, after each of ${cycles[n - 1]} flights. ` +
      `The engine actually failed at flight ${actual}. After flight ${cycles[k]} the forecast was ` +
      `flight ${fmt(f.guess[k])}, likely ${fmt(f.lo[k])} to ${fmt(f.hi[k])}.` }, host);

  const grid = el("g", { class: "grid" }, svg);
  for (let v = 0; v <= yMax; v += 50) {
    el("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), class: v === 0 ? "baseline" : "" }, grid);
    el("text", { class: "tick", x: M.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = String(v);
  }
  el("text", { class: "axis-title", x: M.l - 8, y: M.t - 16 }, svg).textContent = "Forecast failure flight";
  const xStep = narrow ? 100 : n > 200 ? 50 : 25;
  for (let c = xStep; c <= cycles[n - 1]; c += xStep) {
    const i = cycles.indexOf(c) + 1;
    if (i > 0) el("text", { class: "tick", x: x(i), y: H - M.b + 20, "text-anchor": "middle" }, svg).textContent = String(c);
  }
  el("text", { class: "axis-title", x: (M.l + W - M.r) / 2, y: H - 8, "text-anchor": "middle" }, svg)
    .textContent = "Flights flown so far";

  // How far ahead the model can see: training answers stopped at 125 flights left,
  // so its forecast can't go much past "now + 125".
  const reachEnd = Math.min(n, Math.max(1, yMax - LABEL_CAP));
  el("line", { class: "cap-line", x1: x(1), y1: y(1 + LABEL_CAP), x2: x(reachEnd), y2: y(cycles[reachEnd - 1] + LABEL_CAP) }, svg);
  el("text", { class: "note", x: x(1) + 4, y: y(1 + LABEL_CAP) + 18 }, svg).textContent =
    narrow ? "sees at most 125 ahead" : "The furthest it learned to see: 125 flights ahead";

  // The real failure: one fixed flight, a flat line.
  el("line", { class: "truth-line", x1: M.l, x2: W - M.r, y1: y(actual), y2: y(actual) }, svg);
  el("text", { class: "note strong", x: M.l + 4, y: y(actual) - 8 }, svg).textContent =
    `Actually failed at flight ${actual}`;

  const offNow = f.guess[k] > yMax;
  if (!offNow && f.guess.slice(0, t).some((v) => v > yMax)) {
    el("text", { class: "note", x: W - M.r - 4, y: y(yMax) + 18, "text-anchor": "end" }, svg)
      .textContent = narrow ? `off the chart above ${yMax}` : `Forecasts above ${yMax} are drawn at the top edge`;
  }

  const upto = Array.from({ length: t }, (_, i) => i + 1);
  const band = upto.map((i) => `${x(i)},${y(f.hi[i - 1])}`)
    .concat([...upto].reverse().map((i) => `${x(i)},${y(f.lo[i - 1])}`)).join(" ");
  el("polygon", { class: "band", points: band }, svg);
  el("polyline", { class: "pred-line", points: upto.map((i) => `${x(i)},${y(f.guess[i - 1])}`).join(" ") }, svg);
  el("line", { class: "cursor", x1: x(t), x2: x(t), y1: M.t - 6, y2: H - M.b }, svg);
  el("circle", { class: "dot-pred", cx: x(t), cy: y(f.guess[k]), r: 4.5 }, svg);
  const gy = Math.abs(y(f.guess[k]) - y(actual)) < 16 ? y(f.guess[k]) + (f.guess[k] <= actual ? 14 : -14) : y(f.guess[k]);
  const gText = `forecast ${fmt(f.guess[k])}${offNow ? ", off the chart" : ""}`;
  const gRight = x(t) + 10 + textWidth(gText) <= W + 6; // the estimate runs a little wide
  el("text", { class: "direct", x: gRight ? x(t) + 10 : x(t) - 10, y: gRight ? gy + 4 : gy + 18,
    "text-anchor": gRight ? "start" : "end" }, svg).textContent = gText;

  // Hover: crosshair + tooltip on any flight already shown.
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.hidden = true;
  host.appendChild(tip);
  const hoverLine = el("line", { class: "hover-line", y1: M.t, y2: H - M.b, visibility: "hidden" }, svg);
  const dp = el("circle", { class: "dot-pred", r: 4.5, visibility: "hidden" }, svg);
  const hit = el("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, fill: "transparent" }, svg);
  const hide = () => { tip.hidden = true; hoverLine.setAttribute("visibility", "hidden"); dp.setAttribute("visibility", "hidden"); };
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("pointermove", (ev) => {
    const sx = ev.clientX - svg.getBoundingClientRect().left;
    const i = Math.round(((sx - M.l) / (W - M.l - M.r)) * (n - 1)) + 1;
    if (i < 1 || i > t) return hide();
    hoverLine.setAttribute("visibility", "visible"); dp.setAttribute("visibility", "visible");
    hoverLine.setAttribute("x1", String(x(i))); hoverLine.setAttribute("x2", String(x(i)));
    dp.setAttribute("cx", String(x(i))); dp.setAttribute("cy", String(y(f.guess[i - 1])));
    tip.hidden = false;
    tip.style.left = `${Math.min(Math.max(x(i), 120), W - 120)}px`;
    tip.style.top = `${Math.min(y(f.guess[i - 1]), y(actual))}px`;
    tip.innerHTML = `<strong>After flight ${cycles[i - 1]}</strong>` +
      `<span><i class="key k-guess"></i>Forecast: flight ${fmt(f.guess[i - 1])}, likely ${fmt(f.lo[i - 1])} to ${fmt(f.hi[i - 1])}</span>` +
      `<span><i class="key k-actual"></i>Actually failed at flight ${actual}</span>`;
  });
}

/** One sensor's readings up to row t, with the model's current window shaded. */
export function renderSpark(host: HTMLElement, values: number[], t: number, window: number): void {
  host.replaceChildren();
  const w = Math.max(160, host.clientWidth), h = 76, n = values.length;
  const lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
  const x = (i: number) => 3 + ((i - 1) / Math.max(1, n - 1)) * (w - 8);
  const y = (v: number) => h - 6 - ((v - lo) / span) * (h - 12);
  const svg = el("svg", { width: w, height: h, viewBox: `0 0 ${w} ${h}`, "aria-hidden": "true" }, host);
  const start = Math.max(1, t - window + 1);
  el("rect", { class: "window-shade", x: x(start), y: 0, width: Math.max(2, x(t) - x(start)), height: h, rx: 3 }, svg);
  el("polyline", { class: "spark-ghost", points: values.map((v, k) => `${x(k + 1)},${y(v)}`).join(" ") }, svg);
  el("polyline", { class: "spark", points: values.slice(0, t).map((v, k) => `${x(k + 1)},${y(v)}`).join(" ") }, svg);
  el("circle", { class: "spark-dot", cx: x(t), cy: y(values[t - 1]), r: 3.5 }, svg);
}
