// Plain-SVG charts: the life timeline, the readout gauge and sensor sparklines.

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

export type Series = { pred: number[]; lo: number[]; hi: number[]; truth: number[] };

const W = 960, H = 320, M = { l: 48, r: 72, t: 12, b: 36 };
export const Y_CAP = 400; // predictions on drifted data run into the thousands
export const LABEL_CAP = 125; // training answers above this were counted as this

/** The engine's life: range band, prediction and truth up to cycle row t. */
export function renderTimeline(host: HTMLElement, s: Series, t: number, cycles: number[]): void {
  host.replaceChildren();
  const n = s.pred.length;
  const yMax = niceMax(Math.min(Y_CAP, Math.max(...s.truth, ...s.hi)), 50);
  const x = (i: number) => M.l + ((i - 1) / Math.max(1, n - 1)) * (W - M.l - M.r);
  const y = (v: number) => H - M.b - (Math.min(v, yMax) / yMax) * (H - M.t - M.b);

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Predicted and true cycles left over ${n} flight cycles` }, host);
  const grid = el("g", { class: "grid" }, svg);
  for (let v = 0; v <= yMax; v += 50) {
    el("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v) }, grid);
    el("text", { x: M.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = String(v);
  }
  const xStep = n > 200 ? 50 : 25;
  for (let c = xStep; c <= cycles[n - 1]; c += xStep) {
    const i = cycles.indexOf(c) + 1;
    if (i > 0) el("text", { x: x(i), y: H - M.b + 20, "text-anchor": "middle" }, svg).textContent = String(c);
  }
  el("text", { x: W - M.r, y: H - 4, "text-anchor": "end" }, svg).textContent = "flight";

  // The training cap: guesses can't be expected above it.
  if (LABEL_CAP < yMax) {
    el("line", { class: "cap-line", x1: M.l, x2: W - M.r, y1: y(LABEL_CAP), y2: y(LABEL_CAP) }, svg);
    // Right-aligned: late in life the guess is far below the cap, so the label stays clear.
    el("text", { class: "cap-label", x: W - M.r - 6, y: y(LABEL_CAP) - 6, "text-anchor": "end" }, svg).textContent =
      `${LABEL_CAP}: the most it learned to answer`;
  }

  const upto = Array.from({ length: t }, (_, k) => k + 1);
  const pts = (vals: number[]) => upto.map((i) => `${x(i)},${y(vals[i - 1])}`).join(" ");
  const band = upto.map((i) => `${x(i)},${y(s.hi[i - 1])}`)
    .concat([...upto].reverse().map((i) => `${x(i)},${y(s.lo[i - 1])}`)).join(" ");
  el("polygon", { class: "band", points: band }, svg);
  el("polyline", { class: "truth-line", points: pts(s.truth) }, svg);
  el("polyline", { class: "pred-line", points: pts(s.pred) }, svg);
  el("line", { class: "cursor", x1: x(t), x2: x(t), y1: M.t, y2: H - M.b }, svg);

  // Direct labels at the current cycle, nudged apart if they would collide.
  let yp = y(s.pred[t - 1]), yt = y(s.truth[t - 1]);
  if (Math.abs(yp - yt) < 16) { if (yp <= yt) { yp -= 8; yt += 8; } else { yp += 8; yt -= 8; } }
  // Near the right edge the labels go on the left of the cursor so they are never cut off.
  const left = x(t) > W - M.r - 40;
  const lx = left ? x(t) - 8 : x(t) + 8, anchor = left ? "end" : "start";
  el("text", { x: lx, y: yp + 4, "text-anchor": anchor }, svg).textContent = `guess ${fmt(s.pred[t - 1])}`;
  el("text", { x: lx, y: yt + 4, "text-anchor": anchor }, svg).textContent = `actual ${fmt(s.truth[t - 1])}`;

  // Hover: crosshair + tooltip on any cycle already shown.
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.hidden = true;
  host.appendChild(tip);
  const hoverLine = el("line", { class: "hover-line", y1: M.t, y2: H - M.b, visibility: "hidden" }, svg);
  const dp = el("circle", { class: "dot-pred", r: 5, visibility: "hidden" }, svg);
  const dt = el("circle", { class: "dot-truth", r: 5, visibility: "hidden" }, svg);
  const hit = el("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b,
    fill: "transparent" }, svg);
  const hide = () => { tip.hidden = true; for (const e of [hoverLine, dp, dt]) e.setAttribute("visibility", "hidden"); };
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("pointermove", (ev) => {
    const box = svg.getBoundingClientRect();
    const sx = ((ev.clientX - box.left) / box.width) * W;
    const i = Math.round(((sx - M.l) / (W - M.l - M.r)) * (n - 1)) + 1;
    if (i < 1 || i > t) return hide();
    for (const e of [hoverLine, dp, dt]) e.setAttribute("visibility", "visible");
    hoverLine.setAttribute("x1", String(x(i))); hoverLine.setAttribute("x2", String(x(i)));
    dp.setAttribute("cx", String(x(i))); dp.setAttribute("cy", String(y(s.pred[i - 1])));
    dt.setAttribute("cx", String(x(i))); dt.setAttribute("cy", String(y(s.truth[i - 1])));
    tip.hidden = false;
    tip.style.left = `${(x(i) / W) * box.width}px`;
    tip.style.top = `${(y(Math.max(s.pred[i - 1], s.truth[i - 1])) / H) * box.height}px`;
    tip.textContent = `Flight ${cycles[i - 1]}: guess ${fmt(s.pred[i - 1])} ` +
      `(likely ${fmt(s.lo[i - 1])} to ${fmt(s.hi[i - 1])}), actual ${fmt(s.truth[i - 1])}`;
  });
}

/** The instrument: a scale with the range as a bar, the prediction and the truth marked. */
export function renderGauge(svg: SVGSVGElement, pred: number, lo: number, hi: number, truth: number): void {
  const title = svg.querySelector("title");
  svg.replaceChildren(...(title ? [title] : []));
  const max = 250, L = 16, R = 504, mid = 52;
  const x = (v: number) => L + (Math.min(Math.max(v, 0), max) / max) * (R - L);
  el("rect", { x: L, y: mid - 3, width: R - L, height: 6, rx: 3, fill: "var(--rule)" }, svg);
  for (let v = 0; v <= max; v += 50) {
    el("line", { x1: x(v), x2: x(v), y1: mid + 10, y2: mid + 16, stroke: "var(--ink-2)" }, svg);
    el("text", { x: x(v), y: mid + 32, "text-anchor": "middle" }, svg).textContent = String(v);
  }
  el("rect", { x: x(lo), y: mid - 12, width: Math.max(4, x(hi) - x(lo)), height: 24, rx: 4,
    fill: "var(--series-1-band)", stroke: "var(--series-1)", "stroke-width": 1 }, svg);
  el("rect", { x: x(pred) - 2, y: mid - 20, width: 4, height: 40, rx: 2, fill: "var(--series-1)" }, svg);
  // Truth: an orange pointer above the scale.
  const tx = x(truth);
  el("path", { d: `M${tx - 7},${mid - 34} L${tx + 7},${mid - 34} L${tx},${mid - 22} Z`,
    fill: "var(--series-2)" }, svg);
  // Near either end, anchor the label to that edge so it is never cut off.
  const anchor = tx > R - 70 ? "end" : tx < L + 70 ? "start" : "middle";
  const lx = anchor === "end" ? Math.min(tx + 7, 518) : anchor === "start" ? Math.max(tx - 7, 2) : tx;
  el("text", { x: lx, y: mid - 40, "text-anchor": anchor }, svg)
    .textContent = `actual ${fmt(truth)}${truth > max ? " (off the scale)" : ""}`;
  el("text", { x: L, y: mid + 50 }, svg).textContent = "flights left";
  if (pred > max) {
    el("text", { x: R, y: mid + 50, "text-anchor": "end" }, svg).textContent =
      `guess ${fmt(pred)} is off the scale`;
  }
}

/** One sensor's readings up to row t, with the model's current window shaded. */
export function renderSpark(host: HTMLElement, values: number[], t: number, window: number): void {
  host.replaceChildren();
  const w = 280, h = 70, n = values.length;
  const lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
  const x = (i: number) => 2 + ((i - 1) / Math.max(1, n - 1)) * (w - 4);
  const y = (v: number) => h - 4 - ((v - lo) / span) * (h - 8);
  const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, "aria-hidden": "true" }, host);
  const start = Math.max(1, t - window + 1);
  el("rect", { class: "window-shade", x: x(start), y: 0, width: Math.max(2, x(t) - x(start)), height: h }, svg);
  const pts = values.slice(0, t).map((v, k) => `${x(k + 1)},${y(v)}`).join(" ");
  el("polyline", { class: "spark", points: pts }, svg);
}
