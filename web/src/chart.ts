// Plain-SVG charts: the life timeline and the sensor small multiples.
// Both are drawn at the container's real pixel width, so text stays at its
// set size instead of shrinking with a scaled viewBox.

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

export const Y_CAP = 400; // guesses on unfamiliar data run into the thousands
export const LABEL_CAP = 125; // training answers above this were counted as this

/** The engine's life: range band, guess and actual flights left up to row t. */
export function renderTimeline(host: HTMLElement, s: Series, t: number, cycles: number[]): void {
  host.replaceChildren();
  const W = Math.max(300, host.clientWidth);
  const narrow = W < 560;
  const H = Math.round(Math.min(440, Math.max(280, W * 0.44)));
  const M = { l: 40, r: narrow ? 80 : 96, t: 30, b: 34 };
  const n = s.pred.length;
  const yMax = niceMax(Math.min(Y_CAP, Math.max(...s.truth, ...s.hi)), 50);
  const x = (i: number) => M.l + ((i - 1) / Math.max(1, n - 1)) * (W - M.l - M.r);
  const y = (v: number) => H - M.b - (Math.min(v, yMax) / yMax) * (H - M.t - M.b);

  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Guess, likely range and flights actually left over ${n} flights. ` +
      `At flight ${cycles[t - 1]}: guess ${fmt(s.pred[t - 1])}, likely ${fmt(s.lo[t - 1])} to ` +
      `${fmt(s.hi[t - 1])}, actually ${fmt(s.truth[t - 1])}.` }, host);

  // Recessive grid and axes: solid hairlines, labels in the secondary ink.
  const grid = el("g", { class: "grid" }, svg);
  for (let v = 0; v <= yMax; v += 50) {
    el("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), class: v === 0 ? "baseline" : "" }, grid);
    el("text", { class: "tick", x: M.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = String(v);
  }
  el("text", { class: "axis-title", x: M.l - 8, y: M.t - 14 }, svg).textContent = "Flights left";
  const xStep = narrow ? 100 : n > 200 ? 50 : 25;
  for (let c = xStep; c <= cycles[n - 1]; c += xStep) {
    const i = cycles.indexOf(c) + 1;
    if (i > 0) el("text", { class: "tick", x: x(i), y: H - M.b + 20, "text-anchor": "middle" }, svg).textContent = String(c);
  }
  el("text", { class: "axis-title", x: W - M.r, y: H - M.b + 20, "text-anchor": "start", dx: 8 }, svg)
    .textContent = "flight";

  // Annotations that explain the shape: the training cap and what zero means.
  if (LABEL_CAP < yMax) {
    el("line", { class: "cap-line", x1: M.l, x2: W - M.r, y1: y(LABEL_CAP), y2: y(LABEL_CAP) }, svg);
    el("text", { class: "note", x: W - M.r - 4, y: y(LABEL_CAP) - 7, "text-anchor": "end" }, svg)
      .textContent = narrow ? "training stopped at 125" : "Training answers stopped at 125";
  }
  el("text", { class: "note", x: M.l + 6, y: y(0) - 7 }, svg).textContent = "0 means the engine fails";
  if (s.pred.some((v) => v > yMax)) {
    el("text", { class: "note", x: W - M.r - 4, y: y(yMax) + 18, "text-anchor": "end" }, svg)
      .textContent = narrow ? `Off the chart above ${yMax}` : `Guesses above ${yMax} are drawn at the top edge`;
  }

  // The actual line for the whole life, faint, so you can see where it is heading.
  const all = Array.from({ length: n }, (_, k) => k + 1);
  const pts = (idx: number[], vals: number[]) => idx.map((i) => `${x(i)},${y(vals[i - 1])}`).join(" ");
  el("polyline", { class: "truth-ghost", points: pts(all, s.truth) }, svg);

  const upto = all.slice(0, t);
  const band = upto.map((i) => `${x(i)},${y(s.hi[i - 1])}`)
    .concat([...upto].reverse().map((i) => `${x(i)},${y(s.lo[i - 1])}`)).join(" ");
  el("polygon", { class: "band", points: band }, svg);
  el("polyline", { class: "truth-line", points: pts(upto, s.truth) }, svg);
  el("polyline", { class: "pred-line", points: pts(upto, s.pred) }, svg);
  el("line", { class: "cursor", x1: x(t), x2: x(t), y1: M.t - 6, y2: H - M.b }, svg);
  el("circle", { class: "dot-truth", cx: x(t), cy: y(s.truth[t - 1]), r: 4.5 }, svg);
  el("circle", { class: "dot-pred", cx: x(t), cy: y(s.pred[t - 1]), r: 4.5 }, svg);

  // Direct labels at the cursor, nudged apart if they would collide.
  let yp = y(s.pred[t - 1]), yt = y(s.truth[t - 1]);
  if (Math.abs(yp - yt) < 18) { if (yp <= yt) { yp -= 9; yt += 9; } else { yp += 9; yt -= 9; } }
  // Always right of the cursor: the right margin is kept free for them at the end of a life.
  const lx = x(t) + 10, anchor = "start";
  const label = (yy: number, text: string, cls: string) => {
    const g = el("text", { class: `direct ${cls}`, x: lx, y: yy + 4, "text-anchor": anchor }, svg);
    g.textContent = text;
  };
  label(yp, `guess ${fmt(s.pred[t - 1])}`, "is-pred");
  label(yt, `actual ${fmt(s.truth[t - 1])}`, "is-truth");

  // Hover: crosshair + tooltip on any flight already shown.
  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.hidden = true;
  host.appendChild(tip);
  const hoverLine = el("line", { class: "hover-line", y1: M.t, y2: H - M.b, visibility: "hidden" }, svg);
  const dp = el("circle", { class: "dot-pred", r: 4.5, visibility: "hidden" }, svg);
  const dt = el("circle", { class: "dot-truth", r: 4.5, visibility: "hidden" }, svg);
  const hit = el("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b,
    fill: "transparent" }, svg);
  const hide = () => { tip.hidden = true; for (const e of [hoverLine, dp, dt]) e.setAttribute("visibility", "hidden"); };
  hit.addEventListener("pointerleave", hide);
  hit.addEventListener("pointermove", (ev) => {
    const box = svg.getBoundingClientRect();
    const sx = ev.clientX - box.left;
    const i = Math.round(((sx - M.l) / (W - M.l - M.r)) * (n - 1)) + 1;
    if (i < 1 || i > t) return hide();
    for (const e of [hoverLine, dp, dt]) e.setAttribute("visibility", "visible");
    hoverLine.setAttribute("x1", String(x(i))); hoverLine.setAttribute("x2", String(x(i)));
    dp.setAttribute("cx", String(x(i))); dp.setAttribute("cy", String(y(s.pred[i - 1])));
    dt.setAttribute("cx", String(x(i))); dt.setAttribute("cy", String(y(s.truth[i - 1])));
    tip.hidden = false;
    tip.style.left = `${Math.min(Math.max(x(i), 110), W - 110)}px`;
    tip.style.top = `${y(Math.max(s.pred[i - 1], s.truth[i - 1]))}px`;
    tip.innerHTML = `<strong>Flight ${cycles[i - 1]}</strong>` +
      `<span><i class="key k-guess"></i>Guess ${fmt(s.pred[i - 1])}, likely ${fmt(s.lo[i - 1])} to ${fmt(s.hi[i - 1])}</span>` +
      `<span><i class="key k-actual"></i>Actually ${fmt(s.truth[i - 1])} left</span>`;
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
