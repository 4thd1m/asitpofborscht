// Interactive Figure 1.3.3.1 (src/book.md): the one function in the
// Perceptron f: V -> N -> R^d -> R -> N -> V that has a parameter,
// g_θ(x) = w·x, pulled out of the pipeline so the reader can turn its knob,
// and the score of where they turn it to. On the toy two-word language model
// of Figure 1.3.2.3, whose dataset sits in the middle of the figure,
// d = {(new, york), (york, new)}, with the next word as the target the squared
// error needs a number for: york as +1 and new as -1, the signs h already
// reads off z.
//
// Down the left: the pipeline, its circled g_θ opening into a panel of g's
// two evaluations, g_θ(x⁽¹⁾) and g_θ(x⁽²⁾); one set of sliders and presets
// for w; and 𝓛(w) = ½[(1 - w₁)² + (-1 - w₂)²] worked through. Beside the
// controls, between the two things it feeds, the dataset. Beside g, the plane of Figure 1.3.2.3, redrawn live: the decision regions
// h cuts at z = 0, the boundary, and w, whose tip can be dragged. Beside 𝓛, the
// same w as a point on the bowl 𝓛 makes over the (w₁, w₂) plane, seen from
// above: its level sets as dashed rings, as in the book's 3D bowl, and its
// bottom ŵ = (1, -1), the w the first plot separates the data with.
//
// g has no bias here, as in the chapter's definition (g(x) = w·x, h(z) = york
// if z > 0 else new), so the boundary always passes through the origin, and w
// is drawn from the origin, which keeps its tip a steady drag handle.
//
// Markup: a <div class="gdot" data-h1 data-h2>, around a .gdot-grid of
//   .gdot-main     the pipeline's display math, then a .gdot-inside with g's
//                  evaluations;
//   .gdot-xfig     filled with the input plane;
//   .gdot-ctl      filled with the controls;
//   .gdot-data     the dataset's display math;
//   .gdot-note     optional prose, across both columns;
//   .gdot-lossbox  𝓛 worked through;
//   .gdot-lfig     filled with the bowl.
// The math is typeset at build time by mdbook-katex; the live numbers are
// \htmlClass{gdot-w1}{1.00} placeholders whose text is swapped here: gdot-w1,
// gdot-w2, gdot-z1, gdot-z2 in g's panel; gdot-lw1, gdot-lw2 (w), gdot-l1,
// gdot-l2 (each squared error) and gdot-ltot (𝓛) in the loss. h's outputs
// (the index, its token underbraced) and the ✓/✗ marks are all typeset and shown or hidden by CSS off data-h1 /
// data-h2 ("york" | "new", what h makes of new and of york). Every .gdot on the
// page is mounted, all showing and setting the same w: the reader's. One
// whose plots are a .gdot-plots, with no grid, dataset or g's evaluations,
// gets just the two plots, with the sliders between them, no presets and no
// hover links, and fills whichever placeholders it holds. §1.3.3's is a
// .gdot-main of the pipeline and, as its .gdot-inside, the
// <div class="gdot-inside dual dual-fit"> of its design recipe: 𝓛 worked
// through in its formula and, in its second cell, a .gdot-plots of .gdot-xfig,
// .gdot-ctl and .gdot-lfig. Its circled g_θ opens into that panel just as
// 1.3.3.1's does into g's evaluations. Styling: `.gdot-*` in
// theme/css/custom.css.
//
// A <div class="gdot gdot-ne"> is the normal equations' figure instead,
// mounted by normal-widget.js, which imports what it shares from here (the
// reader's w among it, both plots, the bowl made for either of its datasets
// by bowl(), and the callout) at the end of this file; a <div class="gdot gdot-ortho">,
// the residual against X's columns, is mounted by ortho-widget.js likewise.
//
// Hovering an example links it to its evaluation (see buildLinks): the
// dataset's tuples are gdot-d1 / gdot-d2, with gdot-dx* (x) and gdot-dy* (y);
// in g's panel each row is a pair of gdot-row* (either side of the &), with
// gdot-ex* (the one-hot vector), gdot-ey* (h's output) and gdot-fix* (the
// label it should have been, in parentheses, shown only while hovered and
// wrong); in 𝓛, gdot-lx* and gdot-ly* are x⁽ⁱ⁾ and y⁽ⁱ⁾, and gdot-t* each
// example's term, on every line. data-focus ("1" | "2") on the .gdot names
// the example hovered.

const NS = "http://www.w3.org/2000/svg";

// Plot geometry, in data units unless noted. The shaded square is
// [-LIM, LIM]², w is kept to [-WLIM, WLIM]² (a little inside it, so its label
// has room), and the axes overhang the square to ±AX.
const LIM = 1.6;
const WLIM = 1.5;
const AX = 1.8;
const VIEW = 1.9; // half-width of the viewBox
const PX = 300; // viewBox side, px
const K = PX / (2 * VIEW); // px per unit
const sx = (x) => (x + VIEW) * K;
const sy = (y) => (VIEW - y) * K;

const STEP = 0.05; // w snaps to this grid…
const MAGNET = 0.08; // …and to the integer lattice within this distance
const PRESETS = [[1, 1], [1, -1]];
const POINTS = [
  { name: "new", x: [1, 0] },
  { name: "york", x: [0, 1] },
];

// The loss figure: targets y = +1 (york) for new and -1 (new) for york, the
// levels drawn as rings, and 𝓛 (its bowl, BOWL, is below).
const TARGETS = [1, -1];
const LEVELS = [0.5, 1, 2, 3, 4, 5, 6];
const sq = (v) => v * v;
const loss = (w) => (sq(TARGETS[0] - w[0]) + sq(TARGETS[1] - w[1])) / 2;

// The reader's w, one per page. Figures register a redraw in `views`; the
// sliders, presets and drags of any figure go through setW / glideTo.
const store = { w: [1, 1], views: new Set(), tween: 0 };
function publish(w) {
  store.w = w;
  store.views.forEach((draw) => draw());
}
function setW(w) {
  cancelAnimationFrame(store.tween);
  publish(w);
}
function glideTo(p) {
  cancelAnimationFrame(store.tween);
  const from = store.w.slice();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) return publish(p.slice());
  const t0 = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - t0) / 380);
    const e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
    publish(t < 1 ? from.map((f, i) => +(f + (p[i] - f) * e).toFixed(2)) : p.slice());
    if (t < 1) store.tween = requestAnimationFrame(step);
  };
  store.tween = requestAnimationFrame(step);
}

const minus = (v) => (v < 0 ? "\u2212" : "");
const fixed = (v) => minus(v) + Math.abs(v).toFixed(2);
const short = (v) => {
  const s = Math.abs(v).toFixed(2).replace(/\.?0+$/, "");
  return (s === "0" ? "" : minus(v)) + s;
};
// A slider is already on the grid; a drag also gets pulled onto the integers,
// so the presets' (1, 1) and (1, -1) are easy to hit by hand.
const snap = (v, magnet = false) => {
  const c = Math.max(-WLIM, Math.min(WLIM, v));
  if (magnet && Math.abs(c - Math.round(c)) < MAGNET) return Math.round(c);
  return +(Math.round(c / STEP) * STEP).toFixed(2);
};
const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
const h = (z) => (z > 0 ? "york" : "new");

// The bowl 𝓛(w) = (1/n)‖y − Xw‖² makes over the (w₁, w₂) plane, for one-hot
// inputs X (as rows) and their targets y. XᵀX is then diagonal, counting each
// word's examples, so ŵ = (XᵀX)⁻¹Xᵀy averages each word's targets, and 𝓛's
// level sets are ellipses about ŵ along the axes, with radii(L) their two
// semi-axes; 𝓛 bottoms out at low, above zero when examples contradict.
// Levels at or under low have no ring and are dropped.
function bowl(X, y, levels = LEVELS) {
  const n = X.length;
  const count = [0, 1].map((j) => X.reduce((s, x) => s + x[j], 0));
  const what = [0, 1].map((j) => X.reduce((s, x, i) => s + x[j] * y[i], 0) / count[j]);
  const f = (w) => X.reduce((s, x, i) => s + sq(y[i] - dot(w, x)), 0) / n;
  const low = f(what);
  return {
    what, low, loss: f,
    levels: levels.filter((L) => L > low + 1e-9),
    radii: (L) => count.map((c) => Math.sqrt((n * (L - low)) / c)),
  };
}
// The chapter's two examples: ŵ = y, low = 0, and circles of radius √(2L).
const BOWL = bowl(POINTS.map((p) => p.x), TARGETS);

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

// Math in SVG text, set in KaTeX's own faces (the page loads them for the
// chapter's formulas) so the plot's labels match the prose's: parts is a list
// of [text, class] with class one of the .gdot-t-* faces in custom.css.
function tspans(text, parts) {
  text.textContent = "";
  for (const [s, cls] of parts) {
    const t = el("tspan", cls ? { class: cls } : {}, text);
    t.textContent = s;
  }
}

// The half of the square where z = w·x > 0 (Sutherland–Hodgman against one
// edge). Empty when w = 0, since then z is 0 everywhere and h says new.
function clipPositive(w) {
  const sq = [[-LIM, -LIM], [LIM, -LIM], [LIM, LIM], [-LIM, LIM]];
  const out = [];
  for (let i = 0; i < 4; i++) {
    const a = sq[i], b = sq[(i + 1) % 4];
    const za = dot(w, a), zb = dot(w, b);
    if (za > 0) out.push(a);
    if (za > 0 !== zb > 0) {
      const t = za / (za - zb);
      out.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
  }
  return out;
}

// Area two boxes share once each is grown by pad (px).
const overlapArea = (a, b, pad = 2) =>
  Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) + 2 * pad) *
  Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) + 2 * pad);

// Axes through the origin, arrowheads at the positive ends, ticks at ±1, named
// v₁ and v₂ for v the variable, or v⁽¹⁾ and v⁽²⁾ with perExample (the axes
// of ℝⁿ, one per example). Returns the two name labels.
function axes(svg, v, cls, perExample = false) {
  const idx = (i) => (perExample ? [`(${i})`, "gdot-t-sup"] : [String(i), "gdot-t-sub"]);
  const g = el("g", { class: "gdot-axis" }, svg);
  el("line", { x1: sx(-AX), y1: sy(0), x2: sx(AX), y2: sy(0) }, g);
  el("line", { x1: sx(0), y1: sy(-AX), x2: sx(0), y2: sy(AX) }, g);
  el("polygon", { points: `${sx(AX) + 7},${sy(0)} ${sx(AX) - 2},${sy(0) - 3.5} ${sx(AX) - 2},${sy(0) + 3.5}` }, g);
  el("polygon", { points: `${sx(0)},${sy(AX) - 7} ${sx(0) - 3.5},${sy(AX) + 2} ${sx(0) + 3.5},${sy(AX) + 2}` }, g);
  for (const t of [-1, 1]) {
    el("line", { x1: sx(t), y1: sy(0) - 3, x2: sx(t), y2: sy(0) + 3 }, g);
    el("line", { x1: sx(0) - 3, y1: sy(t), x2: sx(0) + 3, y2: sy(t) }, g);
  }
  const a1 = el("text", { class: cls, x: sx(AX) - 4, y: sy(0) - 9, "text-anchor": "middle" }, svg);
  tspans(a1, [[v, "gdot-t-math"], idx(1)]);
  const a2 = el("text", { class: cls, x: sx(0) + 10, y: sy(AX) + 6 }, svg);
  tspans(a2, [[v, "gdot-t-math"], idx(2)]);
  return [a1, a2];
}

function buildPlot(fig) {
  const svg = el("svg", {
    viewBox: `0 0 ${PX} ${PX}`,
    class: "gdot-plot",
    role: "img",
  });
  const defs = el("defs", {}, svg);
  const clipId = "gdot-clip-" + Math.random().toString(36).slice(2, 8);
  el("rect", { x: sx(-LIM), y: sy(LIM), width: 2 * LIM * K, height: 2 * LIM * K }, el("clipPath", { id: clipId }, defs));

  const g = {};
  g.svg = svg;
  el("rect", { class: "gdot-r2", x: sx(-LIM), y: sy(LIM), width: 2 * LIM * K, height: 2 * LIM * K }, svg);
  g.r1 = el("polygon", { class: "gdot-r1" }, svg);

  const [ax1, ax2] = axes(svg, "x", "gdot-axlabel");

  // The boundary z = 0, dashed in w's purple (it is where w·x = 0), clipped
  // to the square, and its label.
  const bnd = el("g", { "clip-path": `url(#${clipId})` }, svg);
  g.line = el("line", { class: "gdot-boundary" }, bnd);
  g.zlabel = el("text", { class: "gdot-zlabel", "text-anchor": "middle" }, svg);
  tspans(g.zlabel, [["z", "gdot-t-math"], [" = 0", "gdot-t-main"]]);

  g.right = el("polygon", { class: "gdot-right" }, svg);

  // The two one-hot inputs. Each label has two spots (new below or above its
  // point, york left or right of its own), the first preferred.
  g.points = POINTS.map((p) => {
    el("circle", { class: "gdot-point", cx: sx(p.x[0]), cy: sy(p.x[1]), r: 5.5 }, svg);
    const t = el("text", { class: "gdot-ptlabel" }, svg);
    tspans(t, [[p.name, "gdot-t-tt"], [` = (${p.x[0]}, ${p.x[1]})`, "gdot-t-main"], ["\u22a4", "gdot-t-sup"]]);
    return t;
  });
  g.ptspots = [
    [[sx(1), sy(0) + 22, "middle"], [sx(1), sy(0) - 11, "middle"]],
    [[sx(0) - 11, sy(1) + 4, "end"], [sx(0) + 11, sy(1) + 4, "start"]],
  ];
  g.axlabels = [ax1, ax2];

  // Decision regions, each a two-line label, placed anew on every render.
  g.regions = [1, 2].map((i) => {
    const t = el("text", { class: "gdot-region", "text-anchor": "middle" }, svg);
    const l1 = el("tspan", { x: 0, dy: "-0.2em" }, t);
    tspans(l1, [["R", "gdot-t-cal"], [String(i), "gdot-t-sub"]]);
    const l2 = el("tspan", { x: 0, dy: "1.2em" }, t);
    tspans(l2, [["next = ", "gdot-t-main"], [i === 1 ? "york" : "new", "gdot-t-tt"]]);
    return { text: t, prev: null };
  });

  // w, the handle at its tip, and its label.
  g.wshaft = el("line", { class: "gdot-wshaft" }, svg);
  g.whead = el("polygon", { class: "gdot-whead" }, svg);
  g.wlabel = el("text", { class: "gdot-wlabel" }, svg);
  g.handle = el("circle", { class: "gdot-handle", r: 15 }, svg);

  fig.textContent = "";
  fig.appendChild(svg);
  return g;
}

function renderPlot(g, w) {
  const n = Math.hypot(w[0], w[1]);
  const zero = n < 1e-9;
  const u = zero ? [0, 0] : [w[0] / n, w[1] / n]; // ŵ
  const d = [-u[1], u[0]]; // along the boundary

  const r1 = clipPositive(w);
  g.r1.setAttribute("points", r1.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" "));

  // The boundary, the right angle it makes with w, and w.
  for (const e of [g.line, g.zlabel, g.right, g.wshaft, g.whead]) e.style.display = zero ? "none" : "";
  let tmax = 0;
  if (!zero) {
    tmax = Math.min(
      Math.abs(d[0]) > 1e-9 ? LIM / Math.abs(d[0]) : Infinity,
      Math.abs(d[1]) > 1e-9 ? LIM / Math.abs(d[1]) : Infinity,
    );
    g.line.setAttribute("x1", sx(-tmax * d[0]));
    g.line.setAttribute("y1", sy(-tmax * d[1]));
    g.line.setAttribute("x2", sx(tmax * d[0]));
    g.line.setAttribute("y2", sy(tmax * d[1]));

    const s = 0.12;
    const q = [[0, 0], [s * u[0], s * u[1]], [s * (u[0] + d[0]), s * (u[1] + d[1])], [s * d[0], s * d[1]]];
    g.right.setAttribute("points", q.map((p) => `${sx(p[0])},${sy(p[1])}`).join(" "));

    // w as an arrow from the origin, the head shrinking when w is short.
    const tip = [sx(w[0]), sy(w[1])];
    const len = n * K;
    const hl = Math.min(11, len * 0.6), hw2 = hl * 0.42;
    const v = [u[0], -u[1]]; // ŵ in screen axes
    const base = [tip[0] - hl * v[0], tip[1] - hl * v[1]];
    g.wshaft.setAttribute("x1", sx(0));
    g.wshaft.setAttribute("y1", sy(0));
    g.wshaft.setAttribute("x2", base[0]);
    g.wshaft.setAttribute("y2", base[1]);
    g.whead.setAttribute(
      "points",
      `${tip[0]},${tip[1]} ${base[0] - hw2 * v[1]},${base[1] + hw2 * v[0]} ${base[0] + hw2 * v[1]},${base[1] - hw2 * v[0]}`,
    );
  }
  g.handle.setAttribute("cx", sx(w[0]));
  g.handle.setAttribute("cy", sy(w[1]));

  // Labels, each placed around what is already down: first the points' and
  // w's, then "z = 0", then the regions'. Any overlap costs more than any
  // preference between free spots; past that, the less covered the better.
  // A spot near the last one gets a small bonus, so labels don't flicker
  // between equally good spots while w is dragged.
  const rect = (b) => ({ x: b.x, y: b.y, w: b.width, h: b.height });
  const obstacles = g.axlabels.map((t) => rect(t.getBBox()));
  for (const p of POINTS) obstacles.push({ x: sx(p.x[0]) - 7, y: sy(p.x[1]) - 7, w: 14, h: 14 });
  const steps = Math.ceil((n * K) / 8);
  if (!zero) for (let i = 1; i <= steps; i++) {
    const f = i / steps;
    obstacles.push({ x: sx(f * w[0]) - 3, y: sy(f * w[1]) - 3, w: 6, h: 6 });
  }
  const penalty = (boxes) => {
    let area = 0, size = 0;
    for (const b of boxes) {
      size += b.w * b.h;
      for (const o of obstacles) area += overlapArea(b, o);
    }
    return area > 0 ? 2 + (4 * area) / size : 0;
  };
  const near = (prev, x, y) => (prev && Math.hypot(prev[0] - x, prev[1] - y) < 8 ? 0.15 : 0);
  const lo = sx(-LIM) + 3, hi = sx(LIM) - 3; // the square, inset, in px (it's symmetric)
  // Whether a box straddles the boundary (so a label would be cut by it).
  const crosses = (b) => {
    if (zero) return false;
    const zs = [[b.x, b.y], [b.x + b.w, b.y], [b.x, b.y + b.h], [b.x + b.w, b.y + b.h]].map(([px, py]) =>
      dot(u, [px / K - VIEW, VIEW - py / K]),
    );
    return Math.min(...zs) < -0.02 && Math.max(...zs) > 0.02;
  };
  // Try a text element at each spot [x, y, anchor, dy?]; keep the best.
  const settle = (text, spots, prefer, prevKey) => {
    let best = null;
    spots.forEach((sp, k) => {
      text.setAttribute("x", sp[0]);
      text.setAttribute("y", sp[1]);
      text.setAttribute("text-anchor", sp[2]);
      text.setAttribute("dy", sp[3] || 0);
      const b = rect(text.getBBox());
      const out = b.x < 1 || b.x + b.w > PX - 1 || b.y < 1 || b.y + b.h > PX - 1 ? 10 : 0;
      const score = prefer(k) - penalty([b]) - (crosses(b) ? 1 : 0) - out + (prevKey === k ? 0.15 : 0);
      if (!best || score > best.score) best = { score, k, b };
    });
    const sp = spots[best.k];
    text.setAttribute("x", sp[0]);
    text.setAttribute("y", sp[1]);
    text.setAttribute("text-anchor", sp[2]);
    text.setAttribute("dy", sp[3] || 0);
    obstacles.push(best.b);
    return best.k;
  };

  g.ptprev = g.ptprev || [];
  g.points.forEach((t, i) => {
    g.ptprev[i] = settle(t, g.ptspots[i], (k) => (k === 0 ? 0.3 : 0), g.ptprev[i]);
  });

  // w's label, just past its tip, preferably along w.
  tspans(g.wlabel, [
    ["w", "gdot-t-bold"],
    [` = (${short(w[0])}, ${short(w[1])})`, "gdot-t-main"],
    ["\u22a4", "gdot-t-sup"],
  ]);
  const wv = zero ? [Math.SQRT1_2, -Math.SQRT1_2] : [u[0], -u[1]]; // ŵ in screen axes
  // Eight ways round the tip, then above and below it running back inward,
  // for a tip at the square's edge.
  const wdirs = [...Array(8).keys()].map((k) => [Math.cos((k * Math.PI) / 4), Math.sin((k * Math.PI) / 4)]);
  const wspots = wdirs.map(([cx, cy]) => [
    sx(w[0]) + 13 * cx,
    sy(w[1]) + 13 * cy,
    cx > 0.38 ? "start" : cx < -0.38 ? "end" : "middle",
    cy > 0.38 ? "0.9em" : cy < -0.38 ? "0" : "0.35em",
  ]);
  for (const [cy, dy] of [[-1, "0"], [1, "0.9em"]]) {
    wspots.push([sx(w[0]) + 6, sy(w[1]) + 11 * cy, "end", dy]);
    wspots.push([sx(w[0]) - 6, sy(w[1]) + 11 * cy, "start", dy]);
    wdirs.push([0, cy]);
    wdirs.push([0, cy]);
  }
  g.wprev = settle(g.wlabel, wspots, (k) => 0.5 * (wdirs[k][0] * wv[0] + wdirs[k][1] * wv[1]), g.wprev);

  // "z = 0" along the boundary, read left to right: preferably near its
  // right-hand end and on the R2 side, as in Figure 1.3.2.3. Being rotated, it
  // is tested as a row of squares along its length.
  if (!zero) {
    const e = d[0] > 1e-9 || (Math.abs(d[0]) <= 1e-9 && d[1] > 0) ? d : [-d[0], -d[1]];
    const ang = (-Math.atan2(e[1], e[0]) * 180) / Math.PI;
    g.zlabel.setAttribute("dy", "0.35em");
    const zb = g.zlabel.getBBox(); // laid out around (0, 0)
    let best = null;
    for (const end of [1, -1]) for (const side of [-1, 1]) for (const back of [0.42, 0.72, 1.02]) {
      const t = end * (tmax - back);
      const c = [t * e[0] + side * 0.17 * u[0], t * e[1] + side * 0.17 * u[1]];
      const boxes = [-0.5, -0.25, 0, 0.25, 0.5].map((f) => {
        const x = sx(c[0] + (f * zb.width * e[0]) / K), y = sy(c[1] + (f * zb.width * e[1]) / K);
        return { x: x - zb.height / 2, y: y - zb.height / 2, w: zb.height, h: zb.height };
      });
      if (boxes.some((b) => b.x < lo || b.x + b.w > hi || b.y < lo || b.y + b.h > hi)) continue;
      const cx = sx(c[0]), cy = sy(c[1]);
      const score = (end > 0 ? 0.3 : 0) + (side < 0 ? 0.2 : 0) - 0.1 * back - penalty(boxes) + near(g.zprev, cx, cy);
      if (!best || score > best.score) best = { score, cx, cy, boxes };
    }
    g.zlabel.style.display = best ? "" : "none";
    if (best) {
      g.zprev = [best.cx, best.cy];
      g.zlabel.setAttribute("transform", `translate(${best.cx} ${best.cy}) rotate(${ang})`);
      obstacles.push(...best.boxes);
    }
  }

  // Region labels: wholly inside their region, as deep in it and as nearly
  // along w (or against it) as a free spot allows.
  g.regions.forEach((reg, i) => {
    const sign = i === 0 ? 1 : -1;
    if (zero && sign > 0) return void (reg.text.style.display = "none");
    reg.text.style.display = "";
    const box = reg.text.getBBox(); // laid out around (0, 0)
    const dir = zero ? [-Math.SQRT1_2, -Math.SQRT1_2] : [sign * u[0], sign * u[1]];
    const depth = (px, py) => dot(dir, [px / K - VIEW, VIEW - py / K]);
    let best = null;
    for (let cy = lo - box.y; cy + box.y + box.height <= hi; cy += 5) {
      for (let cx = lo - box.x; cx + box.x + box.width <= hi; cx += 5) {
        const b = { x: cx + box.x, y: cy + box.y, w: box.width, h: box.height };
        if (!zero && Math.min(depth(b.x, b.y), depth(b.x + b.w, b.y), depth(b.x, b.y + b.h), depth(b.x + b.w, b.y + b.h)) < 0.06) continue;
        const c = [cx / K - VIEW, VIEW - cy / K];
        const r = Math.hypot(c[0], c[1]) || 1e-9;
        const onAxis = (b.x < sx(0) && b.x + b.w > sx(0)) || (b.y < sy(0) && b.y + b.h > sy(0)) ? 0.4 : 0;
        const score =
          (0.5 * dot(dir, c)) / r + 0.5 * Math.min(dot(dir, c), 1) - penalty([b]) - onAxis + near(reg.prev, cx, cy);
        if (!best || score > best.score) best = { score, cx, cy, b };
      }
    }
    if (!best) return void (reg.text.style.display = "none");
    reg.prev = [best.cx, best.cy];
    reg.text.setAttribute("transform", `translate(${best.cx} ${best.cy})`);
    obstacles.push(best.b);
  });

  const z = POINTS.map((p) => dot(w, p.x));
  g.svg.setAttribute(
    "aria-label",
    `The plane of one-hot inputs with w = (${short(w[0])}, ${short(w[1])}). ` +
      `g sends new to ${short(z[0])}, so h says ${h(z[0])}; and york to ${short(z[1])}, so h says ${h(z[1])}.`,
  );
}

// Sliders for w₁ and w₂, and the two w's of Figure 1.3.2.3 as presets.
function buildControls(inside, presetsToo = true) {
  const box = document.createElement("div");
  box.className = "gdot-controls";
  const sliders = [0, 1].map((i) => {
    const label = document.createElement("label");
    label.className = "gdot-slider";
    label.innerHTML = `<span class="gdot-wvar">w<sub>${i + 1}</sub></span>`;
    const input = document.createElement("input");
    Object.assign(input, { type: "range", min: -WLIM, max: WLIM, step: STEP });
    input.setAttribute("aria-label", `w${i + 1}, the ${i ? "second" : "first"} coordinate of the weight vector`);
    input.addEventListener("input", () => {
      const w = store.w.slice();
      w[i] = snap(+input.value);
      setW(w);
    });
    label.appendChild(input);
    box.appendChild(label);
    return input;
  });
  if (!presetsToo) {
    inside.appendChild(box);
    return sliders;
  }
  const presets = document.createElement("div");
  presets.className = "gdot-presets";
  for (const p of PRESETS) {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `<span class="gdot-wvar gdot-bold">w</span> = (${p.map(short).join(", ")})<sup>\u22a4</sup>`;
    b.addEventListener("click", () => glideTo(p));
    presets.appendChild(b);
  }
  const hint = document.createElement("span");
  hint.className = "gdot-hint";
  hint.textContent = "or drag w in either plot";
  presets.appendChild(hint);
  box.appendChild(presets);
  inside.appendChild(box);
  return sliders;
}

// The callout: g_θ's circle opens, through a neck as wide as the circle, into
// the panel below, stroked blue on the left and orange on the right like the
// split circle itself (a function, between its domain and codomain). It is
// drawn behind the math, in the coordinates of .gdot-main.
function buildCallout(main) {
  const svg = el("svg", { class: "gdot-callout", "aria-hidden": "true" });
  const gid = "gdot-split-" + Math.random().toString(36).slice(2, 8);
  const grad = el("linearGradient", { id: gid, gradientUnits: "userSpaceOnUse" }, el("defs", {}, svg));
  const stops = [
    el("stop", { class: "gdot-stop-in", offset: 0 }, grad),
    el("stop", { class: "gdot-stop-in", offset: 0.5 }, grad),
    el("stop", { class: "gdot-stop-out", offset: 0.5 }, grad),
    el("stop", { class: "gdot-stop-out", offset: 1 }, grad),
  ];
  const fill = el("path", { class: "gdot-callout-fill" }, svg);
  const edge = el("path", { class: "gdot-callout-edge", stroke: `url(#${gid})` }, svg);
  main.insertBefore(svg, main.firstChild);

  const circle = main.querySelector(".katex-display .circle-split");
  const inside = main.querySelector(".gdot-inside");
  return function layout() {
    if (!circle || !inside) return;
    const m = main.getBoundingClientRect();
    const c = circle.getBoundingClientRect();
    const p = inside.getBoundingClientRect();
    if (!m.width || !p.width) return;
    // The circle is a pseudo-element outset from its span by --circle-inset
    // (top, left/right, bottom; see custom.css), so rebuild its box from that.
    const cs = getComputedStyle(circle);
    const fs = parseFloat(cs.fontSize);
    const ins = cs.getPropertyValue("--circle-inset").trim().split(/\s+/).map((s) => parseFloat(s) * fs || 0);
    const [it, ix, ib] = [ins[0], ins[1] ?? ins[0], ins[2] ?? ins[0]];
    const L = c.left - m.left + ix, R = c.right - m.left - ix;
    const T = c.top - m.top + it, B = c.bottom - m.top - ib;
    const cx = (L + R) / 2, cy = (T + B) / 2, rx = (R - L) / 2, ry = (B - T) / 2;

    // Inset by half the stroke, so the panel's edge stays inside the cell.
    const pl = p.left - m.left + 0.6, pr = p.right - m.left - 0.6, pt = p.top - m.top, pb = p.bottom - m.top - 0.6;
    const rad = 8;
    const neck = Math.max(rx * 1.6, 22); // half-width where the neck meets the panel
    const nl = Math.max(pl + rad, cx - neck), nr = Math.min(pr - rad, cx + neck);

    // Tangents from the neck's feet to the ellipse, on its outer sides.
    const tangent = (px, py, side) => {
      const qx = (px - cx) / rx, qy = (py - cy) / ry;
      const dq = Math.hypot(qx, qy);
      if (dq <= 1) return [cx + side * rx, cy];
      const phi = Math.atan2(qy, qx), alpha = Math.acos(1 / dq);
      const cands = [phi + alpha, phi - alpha].map((t) => [cx + rx * Math.cos(t), cy + ry * Math.sin(t)]);
      return cands.sort((a, b) => side * (b[0] - a[0]))[0];
    };
    const tl = tangent(nl, pt, -1), tr = tangent(nr, pt, 1);

    const panel =
      `L ${nl} ${pt} L ${pl + rad} ${pt} Q ${pl} ${pt} ${pl} ${pt + rad} L ${pl} ${pb - rad} Q ${pl} ${pb} ${pl + rad} ${pb} ` +
      `L ${pr - rad} ${pb} Q ${pr} ${pb} ${pr} ${pb - rad} L ${pr} ${pt + rad} Q ${pr} ${pt} ${pr - rad} ${pt} L ${nr} ${pt}`;
    edge.setAttribute("d", `M ${tl[0]} ${tl[1]} ${panel} L ${tr[0]} ${tr[1]}`);
    fill.setAttribute("d", `M ${tl[0]} ${tl[1]} ${panel} L ${tr[0]} ${tr[1]} A ${rx} ${ry} 0 1 0 ${tl[0]} ${tl[1]} Z`);
    grad.setAttribute("x1", pl);
    grad.setAttribute("x2", pr);
    const split = Math.min(1, Math.max(0, (cx - pl) / (pr - pl)));
    stops[1].setAttribute("offset", split);
    stops[2].setAttribute("offset", split);
  };
}

// The ink of some KaTeX: the union of its glyphs and SVGs (braces, brackets),
// so that the struts and the vlists' stacking spans do not pad it out, and a
// part hidden with display: none does not count. In client coordinates.
function ink(e) {
  let l = Infinity, t = Infinity, r = -Infinity, b = -Infinity;
  const take = (q) => {
    if (!q.width || !q.height) return;
    l = Math.min(l, q.left), t = Math.min(t, q.top), r = Math.max(r, q.right), b = Math.max(b, q.bottom);
  };
  const range = document.createRange();
  const walk = document.createTreeWalker(e, NodeFilter.SHOW_TEXT);
  for (let n; (n = walk.nextNode()); ) {
    if (!n.data.replace(/[\s\u200b]/g, "")) continue;
    range.selectNodeContents(n);
    take(range.getBoundingClientRect());
  }
  e.querySelectorAll("svg").forEach((v) => take(v.getBoundingClientRect()));
  return l < r ? { l, t, r, b, cx: (l + r) / 2 } : null;
}

// Where an example goes: hovering its tuple in the dataset, its one-hot vector
// in g's panel, or its x⁽ⁱ⁾ or y⁽ⁱ⁾ in 𝓛 draws lines from the dataset, blue
// from x⁽ⁱ⁾ and orange from y⁽ⁱ⁾. Up into g's panel: x⁽ⁱ⁾ to the vector g is
// evaluated on, y⁽ⁱ⁾ to h's output, or, when h gets it wrong, to the label it
// should have produced, which then shows in parentheses after the ✗. Down into
// 𝓛: each to its namesake in the sum. The other example dims (CSS, off
// data-focus), so lines can cross its row. A tap toggles it on a touch screen.
// Drawn in .gdot-main's coordinates, over the callout's fill and under g's
// math, and out of the cell to the dataset and the loss.
const WANT = TARGETS.map(h); // what h should make of new, and of york
function buildLinks(root, main) {
  const svg = el("svg", { class: "gdot-links", "aria-hidden": "true" });
  const callout = main.querySelector(".gdot-callout");
  main.insertBefore(svg, callout ? callout.nextSibling : main.firstChild);
  const links = ["in", "out", "in", "out"].map((k) => ({
    path: el("path", { class: `gdot-link gdot-link-${k}` }, svg),
    ends: [0, 1].map(() => el("circle", { class: `gdot-link-end gdot-link-${k}`, r: 2.4 }, svg)),
  }));
  const q = (c) => root.querySelector("." + c);
  let active = 0;

  function render() {
    svg.classList.toggle("is-on", active > 0);
    if (!active) return;
    const i = active;
    const m = main.getBoundingClientRect();
    const wrong = root.dataset["h" + i] !== WANT[i - 1];
    const pairs = [
      [q(`gdot-dx${i}`), q(`gdot-ex${i}`)],
      [q(`gdot-dy${i}`), q(wrong ? `gdot-fix${i}` : `gdot-ey${i}`)],
      [q(`gdot-dx${i}`), q(`gdot-lx${i}`)],
      [q(`gdot-dy${i}`), q(`gdot-ly${i}`)],
    ];
    pairs.forEach(([from, to], k) => {
      const A = from && ink(from), B = to && ink(to);
      const { path, ends } = links[k];
      if (!A || !B) return path.removeAttribute("d");
      // Out of the dataset's top to a term above it, or its bottom to one
      // below, leaving and arriving vertically.
      const down = B.t + B.b > A.t + A.b;
      const ax = A.cx - m.left, ay = (down ? A.b + 4 : A.t - 4) - m.top;
      const bx = B.cx - m.left, by = (down ? B.t - 4 : B.b + 4) - m.top;
      const bend = (by - ay) / 2;
      path.setAttribute("d", `M ${ax} ${ay} C ${ax} ${ay + bend} ${bx} ${by - bend} ${bx} ${by}`);
      [[ax, ay], [bx, by]].forEach(([x, y], j) => {
        ends[j].setAttribute("cx", x);
        ends[j].setAttribute("cy", y);
      });
    });
  }

  function focus(i) {
    active = i;
    if (i) root.dataset.focus = i;
    else delete root.dataset.focus;
    render();
  }

  const targets = [1, 2].flatMap((i) =>
    [`gdot-d${i}`, `gdot-ex${i}`, `gdot-lx${i}`, `gdot-ly${i}`].map(q).filter(Boolean).map((e) => [i, e]),
  );
  for (const [i, e] of targets) {
    e.addEventListener("pointerenter", (ev) => ev.pointerType === "mouse" && focus(i));
    e.addEventListener("pointerleave", (ev) => ev.pointerType === "mouse" && active === i && focus(0));
    e.addEventListener("pointerup", (ev) => ev.pointerType !== "mouse" && focus(active === i ? 0 : i));
  }
  document.addEventListener("pointerdown", (ev) => {
    if (ev.pointerType !== "mouse" && active && !targets.some(([, e]) => e.contains(ev.target))) focus(0);
  });
  return render;
}

// Dragging: a mouse can grab anywhere on the plane (w's tip jumps there); a
// finger or pen only the handle, so a swipe across the plot still scrolls.
// The plots share sx/sy, so a point of any is read the same way; toW turns
// it into the w it stands for, or null for none (normal-widget.js's plane of
// targets reads the w whose Xw is there).
function draggable(svg, handle, root, toW = (p) => p) {
  let id = null;
  const at = (ev) => {
    const r = svg.getBoundingClientRect();
    const x = (((ev.clientX - r.left) / r.width) * PX) / K - VIEW;
    const y = VIEW - (((ev.clientY - r.top) / r.height) * PX) / K;
    const w = toW([x, y]);
    if (w) setW([snap(w[0], true), snap(w[1], true)]);
  };
  svg.addEventListener("pointerdown", (ev) => {
    if (ev.pointerType !== "mouse" && ev.target !== handle) return;
    if (ev.button > 0) return;
    ev.preventDefault();
    id = ev.pointerId;
    svg.setPointerCapture(id);
    root.classList.add("is-dragging");
    at(ev);
  });
  svg.addEventListener("pointermove", (ev) => {
    if (ev.pointerId === id) at(ev);
  });
  const end = (ev) => {
    if (ev.pointerId !== id) return;
    id = null;
    root.classList.remove("is-dragging");
  };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
}

// A placeholder's text node: \htmlClass{c}{1.00} wraps a single .mord, and a
// negative one, \htmlClass{c}{−2.00}, two (the sign, then the digits), which
// are merged into the first.
const slots = (root, cls) =>
  [...root.querySelectorAll("." + cls)].map((e) => {
    const [m, ...rest] = e.querySelectorAll(":scope > .mord");
    rest.forEach((r) => r.remove());
    return m || e.querySelector(".mord") || e;
  });

// Redraw at most once a frame, however many times w moves in it.
function onFrame(fn) {
  let frame = 0;
  return () => {
    if (frame) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      fn();
    });
  };
}

const syncSliders = (sliders, w) =>
  sliders.forEach((s, i) => {
    if (+s.value !== w[i]) s.value = w[i];
  });

// The bowl from above. Everything but w is drawn once: the dataset is fixed,
// so the loss is too, and only where w stands on it moves. model is a bowl()
// (by default the chapter's two examples'), kept on the plot for its render.
function buildLossPlot(fig, model = BOWL) {
  const svg = el("svg", { viewBox: `0 0 ${PX} ${PX}`, class: "gdot-plot", role: "img" });
  fig.textContent = ""; // in the page from the start: the labels are measured as they go
  fig.appendChild(svg);
  const clipId = "gdot-lclip-" + Math.random().toString(36).slice(2, 8);
  el("rect", { x: sx(-LIM), y: sy(LIM), width: 2 * LIM * K, height: 2 * LIM * K }, el("clipPath", { id: clipId }, el("defs", {}, svg)));
  const g = { svg, model };
  const { what, levels, radii } = model;

  // Filled bands, lightest at the bottom of the bowl: a disc per level, the
  // widest first, over a square in the color beyond the last level.
  const bands = el("g", { "clip-path": `url(#${clipId})` }, svg);
  const shade = (k) => `--p: ${Math.round((100 * k) / levels.length)}%`;
  el("rect", { class: "gdot-band", style: shade(levels.length), x: sx(-LIM), y: sy(LIM), width: 2 * LIM * K, height: 2 * LIM * K }, bands);
  const ring = (cls, L, attrs = {}) => {
    const [rx, ry] = radii(L);
    el("ellipse", { class: cls, cx: sx(what[0]), cy: sy(what[1]), rx: rx * K, ry: ry * K, ...attrs }, bands);
  };
  for (let k = levels.length - 1; k >= 0; k--) ring("gdot-band", levels[k], { style: shade(k) });
  for (const L of levels) ring("gdot-level", L);

  const [a1, a2] = axes(svg, "w", "gdot-axlabel gdot-waxis");
  g.fixed = [a1, a2].map((t) => t.getBBox());

  // Each ring's value, where it crosses the ray from ŵ up and to the left (the
  // way the bowl rises within the square), nudged round its ring off an axis.
  levels.forEach((L, k) => {
    const [rx, ry] = radii(L);
    const tries = [0, -6, 6, -12, 12, -18, 18, -24, 24, -30, 30].map((d) => ((135 + d) * Math.PI) / 180);
    for (const a of tries) {
      const c = [what[0] + rx * Math.cos(a), what[1] + ry * Math.sin(a)];
      if (Math.abs(c[0]) > LIM - 0.12 || Math.abs(c[1]) > LIM - 0.12) continue;
      if (Math.abs(c[0]) * K < 10 || Math.abs(c[1]) * K < 10) continue;
      // along the ring (its tangent, on screen), read left to right
      const deg = (((Math.atan2(-ry * Math.cos(a), -rx * Math.sin(a)) * 180) / Math.PI) % 180 + 180) % 180;
      const t = el("text", {
        class: "gdot-level-label",
        style: shade(k),
        x: sx(c[0]),
        y: sy(c[1]),
        dy: "0.35em",
        "text-anchor": "middle",
        transform: `rotate(${deg > 90 ? deg - 180 : deg} ${sx(c[0])} ${sy(c[1])})`,
      }, svg);
      t.textContent = String(L);
      const b = t.getBBox();
      g.fixed.push({ x: sx(c[0]) - b.height / 2 - 2, y: sy(c[1]) - b.height / 2 - 2, width: b.height + 4, height: b.height + 4 });
      break;
    }
  });

  // ŵ, the bottom of the bowl.
  el("circle", { class: "gdot-what", cx: sx(what[0]), cy: sy(what[1]), r: 3.2 }, svg);
  const hat = el("text", { class: "gdot-whatlabel", x: sx(what[0]) + 8, y: sy(what[1]) + 16 }, svg);
  tspans(hat, [["w", "gdot-t-bold"], ["\u02c6", "gdot-t-hat"]]);
  hat.lastChild.setAttribute("dx", "-0.6em"); // back over the w
  g.fixed.push(hat.getBBox(), { x: sx(what[0]) - 5, y: sy(what[1]) - 5, width: 10, height: 10 });

  // w: dashed down to each axis, the point, its handle, and 𝓛(w).
  g.proj = [el("line", { class: "gdot-proj" }, svg), el("line", { class: "gdot-proj" }, svg)];
  g.point = el("circle", { class: "gdot-lpoint", r: 5.5 }, svg);
  g.readout = el("text", { class: "gdot-readout" }, svg);
  g.handle = el("circle", { class: "gdot-handle", r: 15 }, svg);
  return g;
}

function renderLossPlot(g, w) {
  const [px, py] = [sx(w[0]), sy(w[1])];
  g.proj[0].setAttribute("x1", px);
  g.proj[0].setAttribute("y1", py);
  g.proj[0].setAttribute("x2", px);
  g.proj[0].setAttribute("y2", sy(0));
  g.proj[1].setAttribute("x1", px);
  g.proj[1].setAttribute("y1", py);
  g.proj[1].setAttribute("x2", sx(0));
  g.proj[1].setAttribute("y2", py);
  g.point.setAttribute("cx", px);
  g.point.setAttribute("cy", py);
  g.handle.setAttribute("cx", px);
  g.handle.setAttribute("cy", py);

  // 𝓛(w) beside the point: eight ways round it, up and to the right preferred,
  // clear of the fixed labels and of its own projections, and inside the plot.
  const { what, low } = g.model;
  const L = g.model.loss(w);
  const lines = [
    { x: px - 1, width: 2, y: Math.min(py, sy(0)), height: Math.abs(sy(0) - py) },
    { x: Math.min(px, sx(0)), width: Math.abs(sx(0) - px), y: py - 1, height: 2 },
  ];
  tspans(g.readout, [
    ["L", "gdot-t-scr"],
    ["(", "gdot-t-main"],
    ["w", "gdot-t-bold"],
    [") = ", "gdot-t-main"],
    [fixed(L), "gdot-t-main gdot-lval"],
  ]);
  // Overlap, with `pad` of clearance asked for: 4 from a label, 1 from a
  // line (a text box's descent already keeps the glyphs off it).
  const area = (a, b, pad) =>
    Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x) + pad) *
    Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y) + pad);
  let best = null;
  for (let k = 0; k < 8; k++) {
    const a = (-Math.PI / 4) * k; // 0: right, then counterclockwise on screen
    const [cx, cy] = [Math.cos(a), Math.sin(a)];
    const spot = [px + 12 * cx, py + 12 * cy, cx > 0.38 ? "start" : cx < -0.38 ? "end" : "middle", cy > 0.38 ? "0.9em" : cy < -0.38 ? "0" : "0.35em"];
    g.readout.setAttribute("x", spot[0]);
    g.readout.setAttribute("y", spot[1]);
    g.readout.setAttribute("text-anchor", spot[2]);
    g.readout.setAttribute("dy", spot[3]);
    const b = g.readout.getBBox();
    const out = b.x < 1 || b.x + b.width > PX - 1 || b.y < 1 || b.y + b.height > PX - 1 ? 10 : 0;
    // Each thing it touches costs a flat 2, plus how much of it is covered:
    // near ŵ every spot grazes ŵ's marker, and one that also strikes through
    // a projection must lose to one that doesn't.
    let hit = 0, n = 0;
    for (const [os, pad] of [[g.fixed, 4], [lines, 1]])
      for (const o of os) {
        const h = area(b, o, pad);
        if (h > 0) (hit += h), n++;
      }
    const score = 0.4 * (cx * Math.SQRT1_2 - cy * Math.SQRT1_2) - out - 2 * n - hit / (b.width * b.height) + (g.prev === k ? 0.15 : 0);
    if (!best || score > best.score) best = { score, k, spot };
  }
  g.prev = best.k;
  g.readout.setAttribute("x", best.spot[0]);
  g.readout.setAttribute("y", best.spot[1]);
  g.readout.setAttribute("text-anchor", best.spot[2]);
  g.readout.setAttribute("dy", best.spot[3]);

  g.svg.setAttribute(
    "aria-label",
    `The mean squared error over the plane of weight vectors, lowest (${low ? short(low) : "zero"}) at w = (${what.map(short).join(", ")}). ` +
      `At w = (${short(w[0])}, ${short(w[1])}) it is ${fixed(L)}.`,
  );
}

function mount(root) {
  const main = root.querySelector(".gdot-main");
  const inside = main && main.querySelector(".gdot-inside");
  const xfig = root.querySelector(".gdot-xfig");
  const lfig = root.querySelector(".gdot-lfig");
  const ctl = root.querySelector(".gdot-ctl");
  if (!xfig || !lfig || !ctl) return;
  const plotsOnly = !!root.querySelector(".gdot-plots");

  const W1 = slots(root, "gdot-w1"), W2 = slots(root, "gdot-w2");
  const Z = [slots(root, "gdot-z1"), slots(root, "gdot-z2")];
  const LW = [slots(root, "gdot-lw1"), slots(root, "gdot-lw2")];
  const E = [slots(root, "gdot-l1"), slots(root, "gdot-l2")], T = slots(root, "gdot-ltot");
  const plot = buildPlot(xfig);
  let bowl = buildLossPlot(lfig);
  const callout = inside ? buildCallout(main) : () => {};
  const links = main && !plotsOnly ? buildLinks(root, main) : () => {};
  const layout = () => (callout(), links());
  const sliders = buildControls(ctl, !plotsOnly);

  // A w that is negative is parenthesized where 𝓛 subtracts it: (1 - (−0.50))².
  const sub = (v) => (v < 0 ? `(${fixed(v)})` : fixed(v));
  const draw = onFrame(() => {
    const w = store.w;
    const z = POINTS.map((p) => dot(w, p.x));
    W1.forEach((e) => (e.textContent = fixed(w[0])));
    W2.forEach((e) => (e.textContent = fixed(w[1])));
    Z.forEach((es, i) => es.forEach((e) => (e.textContent = fixed(z[i]))));
    LW.forEach((es, i) => es.forEach((e) => (e.textContent = sub(w[i]))));
    E.forEach((es, i) => es.forEach((e) => (e.textContent = fixed(sq(TARGETS[i] - w[i])))));
    T.forEach((e) => (e.textContent = fixed(loss(w))));
    root.dataset.h1 = h(z[0]);
    root.dataset.h2 = h(z[1]);
    syncSliders(sliders, w);
    renderPlot(plot, w);
    renderLossPlot(bowl, w);
    layout(); // the panel's math can change width
  });
  store.views.add(draw);
  draggable(plot.svg, plot.handle, root);
  draggable(bowl.svg, bowl.handle, root);

  if (main) new ResizeObserver(() => layout()).observe(main);
  // Label sizes and the circle's box depend on KaTeX's webfonts; the bowl's
  // fixed labels were measured as it was built, so it is built again.
  document.fonts.ready.then(() => {
    bowl = buildLossPlot(lfig);
    draggable(bowl.svg, bowl.handle, root);
    renderPlot(plot, store.w);
    renderLossPlot(bowl, store.w);
    layout();
  });
  draw();
}

document.querySelectorAll(".gdot:not(.gdot-ne, .gdot-ortho)").forEach(mount);

export {
  PX, K, LIM, WLIM, AX, sx, sy, POINTS, TARGETS,
  store, setW, snap, short, fixed, el, tspans, overlapArea, axes,
  buildControls, buildCallout, draggable, slots, onFrame, syncSliders,
  buildPlot, renderPlot, bowl, buildLossPlot, renderLossPlot,
};
