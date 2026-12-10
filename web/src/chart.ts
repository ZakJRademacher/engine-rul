// Plain-SVG charts: the engine's life as one line, the forecast over its life,
// and the sensor small multiples. Everything is drawn at the container's real
// pixel width, so text stays at its set size instead of shrinking with a viewBox.
//
// Both charts speak in flight numbers ("fails around flight 321") rather than
// flights left: the real failure is then one fixed point the guess either hits
// or misses. Training answers stopped at 125 flights left, so when failure is
// further off than the model can see, the charts show only "not before flight N".

import { highEnd, lowEnd } from "./prepare";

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
// Range ends rounded inward, so a whole-flight truth reads the same as it is scored.
const fmtLo = (v: number) => fmt(lowEnd(v));
const fmtHi = (v: number) => fmt(highEnd(v));
// Rough width of a label at 13.5px, for deciding which side it fits on.
const textWidth = (s: string) => s.length * 7.4;

/** Pixel width of a host's content box (clientWidth includes padding). */
function innerWidth(host: HTMLElement, min: number): number {
  const s = getComputedStyle(host);
  return Math.max(min, host.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight));
}

/** Consecutive index runs [a, b] (inclusive) that share the same flag. */
function runs(flags: boolean[], from: number, to: number): { a: number; b: number; flag: boolean }[] {
  const out: { a: number; b: number; flag: boolean }[] = [];
  for (let i = from; i <= to; i++) {
    const last = out[out.length - 1];
    if (last && last.flag === flags[i]) last.b = i;
    else out.push({ a: i, b: i, flag: flags[i] });
  }
  return out;
}

/** In flight numbers: now, the guess and its range, the real failure.
 *  `beyond`: failure is further off than the model can see, so only `lo` means anything. */
export type Moment = { now: number; guess: number; lo: number; hi: number; actual: number; beyond: boolean };

/** The engine's life on one axis: flown so far, where the model expects failure, where it failed. */
export function renderLife(host: HTMLElement, m: Moment): void {
  host.replaceChildren();
  const W = innerWidth(host, 280);
  const narrow = W < 560;
  const H = 150, M = { l: 10, r: 10 }, rail = 62;
  // The scale follows the real failure; a guess far past it is marked at the edge instead.
  const reach = m.beyond ? Math.max(m.actual, m.now, Math.min(m.lo + 40, m.actual + 100))
    : Math.max(m.actual, m.now, Math.min(m.hi, m.actual + 100));
  const max = niceMax(reach * 1.12, 50);
  const x = (v: number) => M.l + (Math.min(Math.max(v, 0), max) / max) * (W - M.l - M.r);
  const right = W - M.r;
  const offScale = (m.beyond ? m.lo : m.guess) > max;

  const said = m.beyond ? `The model can't see that far yet: it says not before flight ${fmtLo(m.lo)}.`
    : `The model expects it to fail around flight ${fmt(m.guess)}, likely between ${fmtLo(m.lo)} and ${fmtHi(m.hi)}.`;
  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `The engine has flown ${m.now} flights. ${said} It actually failed at flight ${m.actual}.` }, host);

  // Scale along the bottom.
  const step = [50, 100, 200, 500].find((s) => max / s <= (narrow ? 4 : 8)) ?? 1000;
  for (let v = 0; v <= max; v += step) {
    el("line", { class: "life-tick", x1: x(v), x2: x(v), y1: H - 26, y2: H - 20 }, svg);
    el("text", { class: "tick", x: x(v), y: H - 4, "text-anchor": v === 0 ? "start" : v === max ? "end" : "middle" }, svg)
      .textContent = v === 0 ? "flight 0" : String(v);
  }

  el("rect", { class: "life-rail", x: M.l, y: rail - 3, width: right - M.l, height: 6, rx: 3 }, svg);
  el("rect", { class: "life-flown", x: x(0), y: rail - 8, width: Math.max(4, x(m.now) - x(0)), height: 16, rx: 8 }, svg);

  let guessText: string, gx: number;
  if (m.beyond) {
    // An open-ended range: "not before flight lo", fading out to the right.
    const defs = el("defs", {}, svg);
    const grad = el("linearGradient", { id: "life-open", x1: 0, x2: 1, y1: 0, y2: 0 }, defs);
    el("stop", { offset: "0%", "stop-color": "var(--pred)", "stop-opacity": 0.24 }, grad);
    el("stop", { offset: "100%", "stop-color": "var(--pred)", "stop-opacity": 0.03 }, grad);
    el("rect", { x: x(m.lo), y: rail - 14, width: Math.max(4, right - x(m.lo)), height: 28, fill: "url(#life-open)" }, svg);
    el("line", { class: "life-guess", x1: x(m.lo), x2: x(m.lo), y1: rail - 30, y2: rail + 14 }, svg);
    el("circle", { class: "dot-pred", cx: x(m.lo), cy: rail - 30, r: 5 }, svg);
    guessText = offScale ? `not before flight ${fmtLo(m.lo)}, off the scale`
      : narrow ? `not before flight ${fmtLo(m.lo)}` : `model: not before flight ${fmtLo(m.lo)}`;
    gx = x(m.lo);
  } else {
    if (!offScale) {
      el("rect", { class: "band", x: x(m.lo), y: rail - 14, width: Math.max(4, x(m.hi) - x(m.lo)), height: 28, rx: 6 }, svg);
    }
    el("line", { class: "life-guess", x1: x(m.guess), x2: x(m.guess), y1: rail - 30, y2: rail + 14 }, svg);
    el("circle", { class: "dot-pred", cx: x(m.guess), cy: rail - 30, r: 5 }, svg);
    guessText = offScale ? `model's guess: flight ${fmt(m.guess)}, off the scale`
      : narrow ? `guess: flight ${fmt(m.guess)}` : `model's guess: around flight ${fmt(m.guess)}`;
    gx = x(m.guess);
  }

  // The real failure: an orange stem down to its label.
  el("line", { class: "life-actual", x1: x(m.actual), x2: x(m.actual), y1: rail - 14, y2: rail + 26 }, svg);
  el("circle", { class: "dot-truth", cx: x(m.actual), cy: rail + 26, r: 5 }, svg);

  // Labels: guess above, now and actual below, each pushed to the side it fits on.
  const gw = textWidth(guessText);
  const gAnchor = gx + gw / 2 > W ? "end" : gx - gw / 2 < 0 ? "start" : "middle";
  el("text", { class: "direct", x: gx + (gAnchor === "end" ? 4 : gAnchor === "start" ? -4 : 0), y: rail - 42,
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

/** Per flight, in flight numbers; `beyond[i]` marks guesses too far off to call (only lo counts). */
export type Forecast = { guess: number[]; lo: number[]; hi: number[]; beyond: boolean[] };

/** How the forecast failure flight moved over the engine's life, against the real one.
 *  `first` is the first flight with a guess (the model reads `first` flights at a time). */
export function renderForecast(host: HTMLElement, f: Forecast, actual: number, t: number,
                               cycles: number[], first: number): void {
  host.replaceChildren();
  const W = Math.max(300, host.clientWidth);
  const narrow = W < 560;
  const H = Math.round(Math.min(440, Math.max(300, W * 0.44)));
  const M = { l: 44, r: narrow ? 70 : 96, t: 34, b: 52 };
  const n = f.guess.length;
  const shown = (i: number) => i >= first - 1;
  const tops = f.hi.filter((v, i) => shown(i) && !f.beyond[i] && Number.isFinite(v));
  const floors = f.lo.filter((_, i) => shown(i));
  const yMax = niceMax(Math.min(Math.max(actual, ...tops, ...floors), actual + 150), 50);
  const x = (i: number) => M.l + ((i - 1) / Math.max(1, n - 1)) * (W - M.l - M.r);
  const y = (v: number) => H - M.b - (Math.min(Math.max(v, 0), yMax) / yMax) * (H - M.t - M.b);
  const k = t - 1;
  const now = f.beyond[k] ? `not before flight ${fmtLo(f.lo[k])}`
    : `around flight ${fmt(f.guess[k])}, likely ${fmtLo(f.lo[k])} to ${fmtHi(f.hi[k])}`;

  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `The model's forecast of the failure flight, from flight ${first} to flight ${cycles[n - 1]}. ` +
      `The engine actually failed at flight ${actual}. After flight ${cycles[k]} the forecast was ${now}.` }, host);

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

  // Before `first` flights there is no guess: the model needs that many flights of data.
  el("rect", { class: "no-data", x: x(1), y: M.t, width: Math.max(0, x(first) - x(1)), height: H - M.t - M.b }, svg);
  el("text", { class: "note", x: x(1) + 4, y: H - M.b - 8 }, svg).textContent = `no guess before flight ${first}`;

  // The real failure: one fixed flight, a flat line.
  el("line", { class: "truth-line", x1: M.l, x2: W - M.r, y1: y(actual), y2: y(actual) }, svg);
  // Labelled in the right margin, where no data is drawn (the current forecast's
  // label is nudged away from it when they are close).
  el("text", { class: "direct", x: W - M.r + 10, y: y(actual) + 4 }, svg).textContent =
    narrow ? `failed ${actual}` : `failed at ${actual}`;

  const offNow = !f.beyond[k] && f.guess[k] > yMax;
  if (!offNow && f.guess.some((v, i) => shown(i) && i <= k && !f.beyond[i] && v > yMax)) {
    el("text", { class: "note", x: W - M.r - 4, y: y(yMax) + 18, "text-anchor": "end" }, svg)
      .textContent = narrow ? `off the chart above ${yMax}` : `Forecasts above ${yMax} are drawn at the top edge`;
  }

  // Each stretch of flights is either in reach (a range around a guess) or
  // beyond it (an open "not before" region from the low end up).
  const pts = (idx: number[], v: number[]) => idx.map((i) => `${x(i + 1)},${y(v[i])}`);
  if (k >= first - 1) {
    for (const r of runs(f.beyond, first - 1, k)) {
      const idx = Array.from({ length: r.b - r.a + 1 }, (_, j) => r.a + j);
      if (r.flag) {
        el("polygon", { class: "band-open",
          points: pts(idx, f.lo).concat([`${x(r.b + 1)},${y(yMax)}`, `${x(r.a + 1)},${y(yMax)}`]).join(" ") }, svg);
      } else {
        el("polygon", { class: "band", points: pts(idx, f.hi).concat(pts([...idx].reverse(), f.lo)).join(" ") }, svg);
        if (idx.length > 1) el("polyline", { class: "pred-line", points: pts(idx, f.guess).join(" ") }, svg);
        else el("circle", { class: "dot-pred", cx: x(r.a + 1), cy: y(f.guess[r.a]), r: 2.5 }, svg);
      }
    }
    // The low end is a claim in both cases ("not before"), so it runs unbroken.
    const all = Array.from({ length: k - first + 2 }, (_, j) => first - 1 + j);
    el("polyline", { class: "floor-line", points: pts(all, f.lo).join(" ") }, svg);
    el("line", { class: "cursor", x1: x(t), x2: x(t), y1: M.t - 6, y2: H - M.b }, svg);
    const yNow = f.beyond[k] ? f.lo[k] : f.guess[k];
    el("circle", { class: "dot-pred", cx: x(t), cy: y(yNow), r: 4.5 }, svg);
    const gy = Math.abs(y(yNow) - y(actual)) < 16 ? y(yNow) + (yNow <= actual ? 14 : -14) : y(yNow);
    const gText = f.beyond[k] ? `not before ${fmtLo(f.lo[k])}${f.lo[k] > yMax ? ", off the chart" : ""}`
      : `forecast ${fmt(f.guess[k])}${offNow ? ", off the chart" : ""}`;
    const gRight = x(t) + 10 + textWidth(gText) <= W + 6; // the estimate runs a little wide
    el("text", { class: "direct", x: gRight ? x(t) + 10 : x(t) - 10, y: gRight ? gy + 4 : gy + 18,
      "text-anchor": gRight ? "start" : "end" }, svg).textContent = gText;
  }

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
    if (i < first || i > t) return hide();
    const far = f.beyond[i - 1];
    const yv = far ? f.lo[i - 1] : f.guess[i - 1];
    hoverLine.setAttribute("visibility", "visible"); dp.setAttribute("visibility", "visible");
    hoverLine.setAttribute("x1", String(x(i))); hoverLine.setAttribute("x2", String(x(i)));
    dp.setAttribute("cx", String(x(i))); dp.setAttribute("cy", String(y(yv)));
    tip.hidden = false;
    tip.style.left = `${Math.min(Math.max(x(i), 120), W - 120)}px`;
    tip.style.top = `${Math.min(y(yv), y(actual))}px`;
    tip.innerHTML = `<strong>After flight ${cycles[i - 1]}</strong>` +
      (far ? `<span><i class="key k-guess"></i>Too far off to call: not before flight ${fmtLo(f.lo[i - 1])}</span>`
        : `<span><i class="key k-guess"></i>Forecast: flight ${fmt(f.guess[i - 1])}, likely ${fmtLo(f.lo[i - 1])} to ${fmtHi(f.hi[i - 1])}</span>`) +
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
