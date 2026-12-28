// The normal equations' figure of §1.3.4 (src/book.md): XᵀXw = Xᵀy, and what
// they say in the space of targets ℝⁿ, an axis per example. Batched, the n
// predictions are one vector, Xw = w₁x₁ + w₂x₂, a combination of X's columns,
// so every prediction any w makes lies in col(X); the targets are another, y.
// 𝓛(w) = (1/n)‖y − Xw‖², so the best w puts Xw as near y as col(X) allows: at
// y's projection onto it, where the residual y − Xw is orthogonal to every
// column, Xᵀ(y − Xw) = 0, which rearranged is the normal equations.
//
// A toggle in the top right picks one of two datasets. ℝ²: the chapter's two
// examples, (new, york) and (york, new). X = I, so col(X) is all of ℝ² and
// some w fits both: Xw = y. ℝ³: the same and a third, (york, york), which
// contradicts the second. col(X) is a plane in ℝ³ that y is off, so no w fits
// all three; the best, ŵ = (1, 0), leaves a residual y − Xŵ perpendicular to
// the plane, and for any other w, y − Xw is the hypotenuse of a right triangle
// with it, so longer.
//
// The figure is laid out as §1.3.3's design recipe is (gdot-widget.js), full
// bleed: the pipeline, its circled g_θ opening into a panel. At the top of
// the panel, the dataset shown and the toggle. Then the recipe: 𝓛 defined,
// and step three, one derivation from the argmin of the mean of the per-
// example squared errors to the same over the whole dataset at once, the
// squared length of one vector, (1/n)‖y − Xw‖², its n evaluations batched
// into one matrix-vector product; then Xw as X's columns combined, worked
// through for the reader's w to 𝓛. Beside it, its plots for the same w, each
// captioned with its space in the markup: by 𝓛's definition, the input plane
// ("output space": its decision regions and w; the inputs are the same two
// one-hot vectors either way, york just carrying two examples in ℝ³) and the
// sliders under it; and by step three, side by side, the bowl of the dataset
// shown ("loss space"), whose bottom ŵ is the w the normal equations pick
// (in ℝ², 𝓛 reaches 0 there; in ℝ³, its rings are ellipses, york's two
// examples counting double along w₂, about ŵ = (1, ), and it bottoms out at
// 2/3, the contradiction no w can fit), and the plot of ℝⁿ ("observation
// space") described above. Under the recipe, the normal equations.
//
// Markup: a <div class="gdot gdot-ne" data-dim="2"> holding a .gdot-main of
// the pipeline's display math and a .gdot-inside, the panel, holding
//   .gdot-ne-head           the toggle's row (the toggle is put last in it);
//   .gdot-dim2, .gdot-dim3  each dataset's display math, anywhere in the
//                           panel (CSS shows the ones data-dim names);
//   .gdot-xfig, .gdot-lfig  optional, filled with the input plane and the
//                           bowl;
//   .gdot-ctl               filled with sliders for w;
//   .gdot-cfig              filled with the plot of the dataset shown;
//   .gdot-ne-hint           optional, filled with how to drag and turn it.
// Without a .gdot-ne-head the toggle is put first in the .gdot-ne; without a
// .gdot-ne-hint the hint goes under the sliders; without a .gdot-inside
// there is no callout. The math is typeset at build time by mdbook-katex,
// and its live numbers are placeholders whose text is swapped here, as in
// gdot-widget.js: gdot-w1 / gdot-w2 (w) and, within each dataset's blocks,
// gdot-lw1 / gdot-lw2 (w where it follows a sign, parenthesized when
// negative), gdot-ltot (𝓛) and gdot-r1 … gdot-r3 (the residual y − Xw). The relation between the normal equations' sides is
// typeset both ways, as gdot-neq (=) and gdot-nne (≠), with gdot-nok (a ✓)
// after it, CSS showing the right ones off data-normal ("holds" | "fails").
// The w is the page's own, shared with gdot-widget.js's figures, and so are
// the plot helpers and the callout it imports from there. The design
// recipe's leader lines are theme/js/custom.js's; a change of dataset, which
// moves them, asks it to redraw them (the event "lead:redraw"). Styling:
// `.gdot-ne` and what follows it in theme/css/custom.css. ortho-widget.js's
// figure, on the ℝ³ dataset, imports its stage and helpers from here.

import {
  PX, K, LIM, WLIM, AX, sx, sy, POINTS, TARGETS,
  store, setW, snap, short, fixed, el, tspans, overlapArea, axes,
  buildControls, buildCallout, draggable, slots, onFrame, syncSliders,
  buildPlot, renderPlot, bowl, buildLossPlot, renderLossPlot,
} from "./gdot-widget.js";

const dotn = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const add = (a, b) => a.map((v, i) => v + b[i]);
const scale = (a, s) => a.map((v) => v * s);
const norm = (a) => Math.hypot(...a);
const unit = (a) => {
  const n = norm(a);
  return n < 1e-9 ? null : scale(a, 1 / n);
};
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// w₁a + w₂b = p, for a, b and p in the plane; null when a and b are parallel.
function solve2(a, b, p) {
  const det = a[0] * b[1] - a[1] * b[0];
  if (Math.abs(det) < 1e-9) return null;
  return [(p[0] * b[1] - p[1] * b[0]) / det, (a[0] * p[1] - a[1] * p[0]) / det];
}

// A dataset batched: X's rows are the inputs x⁽ⁱ⁾ and its columns x₁, x₂;
// ŵ solves the normal equations, and Xŵ is y's projection onto col(X). Its
// bowl is 𝓛 over the (w₁, w₂) plane, for the figure's own loss plot.
function dataset(X, y) {
  const cols = [0, 1].map((j) => X.map((row) => row[j]));
  const XtX = cols.map((a) => cols.map((b) => dotn(a, b)));
  const Xty = cols.map((a) => dotn(a, y));
  const mul = (w) => X.map((row) => row[0] * w[0] + row[1] * w[1]);
  const what = solve2([XtX[0][0], XtX[1][0]], [XtX[0][1], XtX[1][1]], Xty);
  return {
    y, cols, mul, yhat: mul(what), bowl: bowl(X, y),
    holds: (w) => XtX.every((row, i) => Math.abs(row[0] * w[0] + row[1] * w[1] - Xty[i]) < 1e-6),
  };
}
const X2 = POINTS.map((p) => p.x);
const DATA = {
  2: dataset(X2, TARGETS),
  3: dataset([...X2, POINTS[1].x], [...TARGETS, 1]), // and (york, york)
};

// --- Drawing, in px of the 300 × 300 viewBox ---------------------------------

const setLine = (l, [x0, y0], [x1, y1]) => {
  l.setAttribute("x1", x0);
  l.setAttribute("y1", y0);
  l.setAttribute("x2", x1);
  l.setAttribute("y2", y1);
};
const at = (c, [x, y]) => {
  c.setAttribute("cx", x);
  c.setAttribute("cy", y);
};
const points = (e, qs) => e.setAttribute("points", qs.map((q) => q.join(",")).join(" "));

// An arrow from a to b as a shaft and a head, the head shrinking on a short
// arrow; both hidden when there is no arrow to draw.
function arrow({ shaft, head }, [x0, y0], [x1, y1], hl0 = 11) {
  const len = Math.hypot(x1 - x0, y1 - y0);
  shaft.style.display = head.style.display = len < 0.5 ? "none" : "";
  if (len < 0.5) return;
  const v = [(x1 - x0) / len, (y1 - y0) / len];
  const hl = Math.min(hl0, len * 0.6), hw = hl * 0.42;
  const base = [x1 - hl * v[0], y1 - hl * v[1]];
  setLine(shaft, [x0, y0], base);
  points(head, [[x1, y1], [base[0] - hw * v[1], base[1] + hw * v[0]], [base[0] + hw * v[1], base[1] - hw * v[0]]]);
}
const vec = (parent, cls) => ({ shaft: el("line", { class: `${cls}shaft` }, parent), head: el("polygon", { class: `${cls}head` }, parent) });

// Labels, each placed at the best of its spots [x, y, anchor, dy, …] around
// what is already down, which it then joins, as in gdot-widget.js: any
// overlap costs more than any preference between free spots, and the spot it
// had last time gets a small bonus, so labels hold still under a drag.
const rect = (b) => ({ x: b.x, y: b.y, w: b.width, h: b.height });
function labeler() {
  const obstacles = [];
  const put = (text, sp) => {
    text.setAttribute("x", sp[0]);
    text.setAttribute("y", sp[1]);
    text.setAttribute("text-anchor", sp[2]);
    text.setAttribute("dy", sp[3]);
  };
  return {
    text: (t) => obstacles.push(rect(t.getBBox())),
    box: (b) => obstacles.push(b),
    // a segment, as a row of small squares
    seg: ([x0, y0], [x1, y1]) => {
      const n = Math.ceil(Math.hypot(x1 - x0, y1 - y0) / 8);
      for (let i = 0; i <= n; i++) {
        const f = n ? i / n : 0;
        obstacles.push({ x: x0 + f * (x1 - x0) - 3, y: y0 + f * (y1 - y0) - 3, w: 6, h: 6 });
      }
    },
    settle: (text, spots, prefer, prev) => {
      let best = null;
      spots.forEach((sp, k) => {
        put(text, sp);
        const b = rect(text.getBBox());
        const out = b.x < 1 || b.x + b.w > PX - 1 || b.y < 1 || b.y + b.h > PX - 1 ? 10 : 0;
        let area = 0;
        for (const o of obstacles) area += overlapArea(b, o);
        const score = prefer(k) - (area > 0 ? 2 + (4 * area) / (b.w * b.h) : 0) - out + (prev === k ? 0.15 : 0);
        if (!best || score > best.score) best = { score, k, b };
      });
      put(text, spots[best.k]);
      obstacles.push(best.b);
      return best.k;
    },
  };
}
const anchor = (cx) => (cx > 0.38 ? "start" : cx < -0.38 ? "end" : "middle");
const baseline = (cy) => (cy > 0.38 ? "0.9em" : cy < -0.38 ? "0" : "0.35em");
// Eight ways round a point, each spot also carrying its direction (screen axes).
const around = ([x, y], d) =>
  [...Array(8).keys()].map((k) => {
    const [cx, cy] = [Math.cos((k * Math.PI) / 4), Math.sin((k * Math.PI) / 4)];
    return [x + d * cx, y + d * cy, anchor(cx), baseline(cy), cx, cy];
  });
// Prefer the spots that go along v.
const lean = (spots, v, s = 0.5) => (k) => s * (spots[k][4] * v[0] + spots[k][5] * v[1]);

function buildLabels(parent, dim) {
  const t = (cls, parts) => {
    const e = el("text", { class: cls }, parent);
    tspans(e, parts);
    return e;
  };
  const lab = {
    cols: [1, 2].map((j) => t("gdot-ptlabel", [["x", "gdot-t-bold"], [String(j), "gdot-t-sub"]])),
    col: t("gdot-collabel", [
      ["col", "gdot-t-main"], ["(", "gdot-t-main"], ["X", "gdot-t-math"], [")", "gdot-t-main"],
      ...(dim === 2 ? [[" = ", "gdot-t-main"], ["R", "gdot-t-bb"], ["2", "gdot-t-sup"]] : []),
    ]),
    y: t("gdot-ylabel", [["y", "gdot-t-bold"]]),
    res: t("gdot-reslabel", [["y", "gdot-t-bold"], [" \u2212 ", "gdot-t-main"], ["X", "gdot-t-math"], ["w", "gdot-t-bold"]]),
    w: t("gdot-wlabel", [["X", "gdot-t-math"], ["w", "gdot-t-bold"]]),
  };
  if (dim === 3) {
    lab.hat = t("gdot-wlabel", [["X", "gdot-t-math"], ["w", "gdot-t-bold"], ["\u02c6", "gdot-t-hat"]]);
    lab.hat.lastChild.setAttribute("dx", "-0.6em"); // back over the w
    lab.axes = [1, 2, 3].map((i) => t("gdot-axlabel", [["y", "gdot-t-math"], [`(${i})`, "gdot-t-sup"]]));
  }
  return lab;
}

// The labels both plots share, in px: X's columns at their tips (preferably
// on the side away from the other column), y, Xŵ if drawn, Xw, the residual
// beside its middle if there is one, and col(X) at the best of colSpots.
function placeLabels(g, L, { O, cols, Y, H, W, fit, colSpots }) {
  const away = (q, from) => unit(sub(q, from)) || [Math.SQRT1_2, -Math.SQRT1_2];
  g.prev = g.prev || {};
  cols.forEach((c, j) => {
    const s = around(c, 11);
    g.prev["c" + j] = L.settle(g.lab.cols[j], s, lean(s, away(O, cols[1 - j]), 0.3), g.prev["c" + j]);
  });
  let s = around(Y, 11);
  g.prev.y = L.settle(g.lab.y, s, lean(s, away(Y, O)), g.prev.y);
  if (H) {
    // Xŵ is x₁'s tip here, where the axis, the leg and the perpendicular
    // meet too, so it may stand off a little further.
    s = [...around(H, 10), ...around(H, 20)];
    const pull = lean(s, away(H, Y));
    g.prev.h = L.settle(g.lab.hat, s, (k) => pull(k) - (k >= 8 ? 0.15 : 0), g.prev.h);
  }
  s = around(W, 12);
  g.prev.w = L.settle(g.lab.w, s, lean(s, away(W, O)), g.prev.w);
  if (!fit) {
    const u = away(Y, W);
    const spots = [];
    for (const f of [0.5, 0.35, 0.65]) for (const side of [1, -1]) {
      const [nx, ny] = [-u[1] * side, u[0] * side];
      spots.push([W[0] + f * (Y[0] - W[0]) + 9 * nx, W[1] + f * (Y[1] - W[1]) + 9 * ny, anchor(nx), baseline(ny), f]);
    }
    g.prev.r = L.settle(g.lab.res, spots, (k) => -Math.abs(spots[k][4] - 0.5), g.prev.r);
  }
  g.prev.col = L.settle(g.lab.col, colSpots, (k) => (k === 0 ? 0.2 : 0), g.prev.col);
}

// --- ℝ²: the plane of targets ---------------------------------------------------
// col(X) shaded (all of the square, X being invertible), X's columns x₁ and
// x₂ in blue, Xw = w₁x₁ + w₂x₂ in w's purple with the rest of its
// parallelogram dashed, y in orange, and the residual y − Xw between them in
// 𝓛's green. Drawn to the same scale as gdot-widget.js's plots.

const S = (p) => [sx(p[0]), sy(p[1])];

function buildPlane(fig) {
  const D = DATA[2];
  const svg = el("svg", { viewBox: `0 0 ${PX} ${PX}`, class: "gdot-plot", role: "img" });
  fig.appendChild(svg);
  const g = { svg };
  el("rect", { class: "gdot-col", x: sx(-LIM), y: sy(LIM), width: 2 * LIM * K, height: 2 * LIM * K }, svg);
  g.axlabels = axes(svg, "y", "gdot-axlabel", true);
  D.cols.forEach((c) => arrow(vec(svg, "gdot-col"), S([0, 0]), S(c), 9));
  g.proj = [0, 1].map(() => el("line", { class: "gdot-proj" }, svg));
  g.feet = [0, 1].map(() => el("circle", { class: "gdot-foot", r: 2.6 }, svg));
  arrow(vec(svg, "gdot-y"), S([0, 0]), S(D.y));
  g.res = el("line", { class: "gdot-res" }, svg);
  g.w = vec(svg, "gdot-w");
  g.lab = buildLabels(svg, 2);
  g.handle = el("circle", { class: "gdot-handle", r: 15 }, svg);
  return g;
}

function renderPlane(g, w) {
  const D = DATA[2];
  const p = D.mul(w);
  const fit = norm(sub(D.y, p)) < 1e-9;
  const [O, W, Y] = [S([0, 0]), S(p), S(D.y)];
  const cols = D.cols.map(S);
  const feet = D.cols.map((c, j) => S(scale(c, w[j])));
  arrow(g.w, O, W);
  at(g.handle, W);
  g.proj.forEach((l, j) => setLine(l, W, feet[j]));
  g.feet.forEach((c, j) => at(c, feet[j]));
  g.res.style.display = g.lab.res.style.display = fit ? "none" : "";
  setLine(g.res, W, Y);

  // The axes count as obstacles, the columns lying along them.
  const L = labeler();
  g.axlabels.forEach(L.text);
  L.box({ x: sx(-AX), y: sy(0) - 1, w: 2 * AX * K, h: 2 });
  L.box({ x: sx(0) - 1, y: sy(AX), w: 2, h: 2 * AX * K });
  [W, Y, ...cols].forEach((q) => L.seg(O, q));
  feet.forEach((f) => L.seg(W, f));
  if (!fit) L.seg(W, Y);
  const [lo, hi] = [sx(-LIM) + 6, sx(LIM) - 6];
  const colSpots = [[lo, lo, "start", "0.9em"], [hi, lo, "end", "0.9em"], [lo, hi, "start", "0"], [hi, hi, "end", "0"]];
  placeLabels(g, L, { O, cols, Y, W, fit, colSpots });

  g.svg.setAttribute(
    "aria-label",
    `The plane of targets, one axis per example, all of it the column space of X. ` +
      `Xw = (${short(p[0])}, ${short(p[1])}) and y = (${D.y.map(short).join(", ")}), ` +
      (fit ? `so Xw = y and the normal equations hold.` : `so the residual y - Xw is (${sub(D.y, p).map(short).join(", ")}) and the normal equations do not hold.`),
  );
}

// --- ℝ³: the space of targets ---------------------------------------------------
// The same marks in an orthographic view that the reader can turn: col(X), a
// plane, as the patch of every Xw the sliders reach, ruled at integer w; y
// off it; and Xŵ, y's projection onto it, ringed, joined to y by a dashed
// perpendicular and to Xw by a dashed leg, with the right angle between them
// marked. What lies behind the plane (from where the eye is) shows through it,
// dimmed; labels go on top of everything.

const K3 = 68; // px per unit: the patch nearly fills the square as it starts (clipped to it, turned)
const C3 = PX / 2;
const AX3 = 2;
// The view turns about y⁽²⁾, kept upright, with y⁽³⁾ and y⁽¹⁾ the other two
// axes of the turntable, in that order (so the frame stays right-handed).
// It starts a little to the side and a little above, where every part of
// the picture shows: y at nearly full length, col(X) about 30° from edge on,
// and the perpendicular from y to Xŵ long and as far from y's own arrow as it
// gets, the two meeting at only 35° in ℝ³. (Seen face on, col(X) hides the
// triangle y, Xŵ, Xw, and seen face on, the triangle hides col(X).)
const TURN = [2, 0, 1];
const VIEW0 = { az: (-15 * Math.PI) / 180, elev: (15 * Math.PI) / 180 };

// The view from azimuth az and elevation elev on that turntable: eye, the
// unit vector toward the viewer, and P, a point's px.
function camera({ az, elev }) {
  const [ca, sa, ce, se] = [Math.cos(az), Math.sin(az), Math.cos(elev), Math.sin(elev)];
  const data = (v) => {
    const d = [0, 0, 0];
    TURN.forEach((i, k) => (d[i] = v[k]));
    return d;
  };
  const right = data([-sa, ca, 0]), up = data([-se * ca, -se * sa, ce]);
  return { eye: data([ce * ca, ce * sa, se]), P: (p) => [C3 + K3 * dotn(p, right), C3 - K3 * dotn(p, up)] };
}

// The stage this figure shares with ortho-widget.js's, which shows the same
// dataset: an svg in fig holding, back to front, what lies behind col(X), its
// patch and rules, the axes that lie in it, g.mid for the figure's own marks
// in the plane, and g.front for what lies in front of it. The figure appends
// its labels and handle after. view is where it starts, and where a
// double-click turns it back to.
function buildStage(fig, view) {
  const D = DATA[3];
  const svg = el("svg", { viewBox: `0 0 ${PX} ${PX}`, class: "gdot-plot gdot-plot3", role: "img" });
  fig.appendChild(svg);
  const g = { svg, view0: view, view: { ...view }, n: unit(cross(D.cols[0], D.cols[1])) };
  g.back = el("g", { class: "gdot-behind" }, svg);
  g.patch = el("polygon", { class: "gdot-patch" }, svg);
  g.grid = [];
  for (const k of [-1, 0, 1]) for (const j of [0, 1]) g.grid.push({ k, j, l: el("line", { class: "gdot-patchgrid" }, svg) });
  g.flat = el("g", {}, svg); // the axes that lie in the plane, if any
  g.mid = el("g", {}, svg);
  g.front = el("g", {}, svg);
  // Each half of each axis, and what hangs off the plane toward y, go behind
  // it or in front on every render.
  g.axes = [0, 1, 2].map(() => {
    const pos = el("g", { class: "gdot-axis" }), neg = el("g", { class: "gdot-axis" });
    return { pos, neg, arrow: vec(pos, ""), tick: el("line", {}, pos), back: el("line", {}, neg) };
  });
  return g;
}

function buildSpace(fig) {
  const D = DATA[3];
  const g = buildStage(fig, VIEW0);
  const mid = g.mid;
  g.cols = D.cols.map(() => vec(mid, "gdot-col"));
  g.proj = [0, 1].map(() => el("line", { class: "gdot-proj" }, mid));
  g.feet = [0, 1].map(() => el("circle", { class: "gdot-foot", r: 2.6 }, mid));
  g.leg = el("line", { class: "gdot-perp" }, mid);
  g.hat = el("circle", { class: "gdot-yhat", r: 3.4 }, mid);
  g.w = vec(mid, "gdot-w");
  g.perp = el("line", { class: "gdot-perp" });
  g.right = el("polyline", { class: "gdot-right" });
  g.y = { shaft: el("line", { class: "gdot-yshaft" }), head: el("polygon", { class: "gdot-yhead" }) };
  g.res = el("line", { class: "gdot-res" });
  g.lab = buildLabels(el("g", {}, g.svg), 3);
  g.handle = el("circle", { class: "gdot-handle", r: 15 }, g.svg);
  return g;
}

const axis = (i, t) => {
  const e = [0, 0, 0];
  e[i] = t;
  return e;
};

// The stage turned to g.view and drawn: each half of each axis behind col(X)
// or in front of it, and the patch of col(X) with its rules. Returns the
// camera's P, layer(s) for the group a mark goes in that is s off the plane
// (along n; 0 is in it), the origin's px, a labeler that already avoids the
// axes, and the patch's corners in px.
function renderStage(g) {
  const D = DATA[3];
  const { eye, P } = camera(g.view);
  const n = g.n;
  const facing = Math.sign(dotn(n, eye)) || 1;
  const layer = (s) => (Math.abs(s) < 1e-9 ? g.flat : s * facing > 0 ? g.front : g.back);
  const O = P([0, 0, 0]);
  const L = labeler();

  g.axes.forEach((a, i) => {
    const tip = P(axis(i, AX3)), back = P(axis(i, -AX3));
    arrow(a.arrow, O, tip, 7);
    setLine(a.back, O, back);
    const t = P(axis(i, 1)), d = unit(sub(tip, O)) || [1, 0]; // a tick at 1, across the axis
    setLine(a.tick, [t[0] - 3 * d[1], t[1] + 3 * d[0]], [t[0] + 3 * d[1], t[1] - 3 * d[0]]);
    layer(n[i]).appendChild(a.pos);
    layer(-n[i]).appendChild(a.neg);
    L.seg(O, tip);
    L.seg(O, back);
  });

  const corners = [[-WLIM, -WLIM], [WLIM, -WLIM], [WLIM, WLIM], [-WLIM, WLIM]].map((q) => P(D.mul(q)));
  points(g.patch, corners);
  g.grid.forEach(({ k, j, l }) => {
    const a = [k, k], b = [k, k];
    a[1 - j] = -WLIM;
    b[1 - j] = WLIM;
    setLine(l, P(D.mul(a)), P(D.mul(b)));
  });
  return { P, layer, O, L, corners };
}

// The axes' names, past their tips if there is room, once the figure's own
// marks are in L.
function placeAxisLabels(g, L, P, O) {
  g.prev = g.prev || {};
  g.lab.axes.forEach((t, i) => {
    const tip = P(axis(i, AX3)), d = unit(sub(tip, O)) || [1, 0];
    const spots = [[tip[0] + 13 * d[0], tip[1] + 13 * d[1], anchor(d[0]), baseline(d[1])], ...around(tip, 11)];
    g.prev["a" + i] = L.settle(t, spots, (k) => (k === 0 ? 0.3 : 0), g.prev["a" + i]);
  });
}

function renderSpace(g, w) {
  const D = DATA[3];
  const { P, layer, O, L, corners } = renderStage(g);
  const n = g.n;

  const p = D.mul(w);
  const [W, Y, H] = [P(p), P(D.y), P(D.yhat)];
  const cols = D.cols.map(P);
  const feet = D.cols.map((c, j) => P(scale(c, w[j])));
  cols.forEach((c, j) => arrow(g.cols[j], O, c, 9));
  g.proj.forEach((l, j) => setLine(l, W, feet[j]));
  g.feet.forEach((c, j) => at(c, feet[j]));
  arrow(g.w, O, W);
  at(g.handle, W);
  at(g.hat, H);
  const best = norm(sub(p, D.yhat)) < 1e-9;
  g.leg.style.display = best ? "none" : "";
  setLine(g.leg, H, W);

  // Off the plane, on y's side of it: the perpendicular from y to Xŵ, the
  // right angle it makes with the leg to Xw, y, and the residual.
  setLine(g.perp, H, Y);
  const rh = unit(sub(D.y, D.yhat)), th = unit(sub(p, D.yhat)) || unit(D.cols[0]);
  const s = 0.2;
  points(g.right, [add(D.yhat, scale(rh, s)), add(D.yhat, scale(add(rh, th), s)), add(D.yhat, scale(th, s))].map(P));
  arrow(g.y, O, Y);
  setLine(g.res, W, Y);
  const side = layer(dotn(n, D.y));
  for (const e of [g.perp, g.right, g.y.shaft, g.y.head, g.res]) side.appendChild(e);

  [W, Y, ...cols].forEach((q) => L.seg(O, q));
  feet.forEach((f) => L.seg(W, f));
  L.seg(W, Y);
  L.seg(H, Y);
  L.box({ x: H[0] - 5, y: H[1] - 5, w: 10, h: 10 });
  placeAxisLabels(g, L, P, O);
  // col(X) inside the patch, near one of its corners.
  const colSpots = corners.map((c) => [c[0] + 0.22 * (O[0] - c[0]), c[1] + 0.22 * (O[1] - c[1]), "middle", "0.35em"]);
  placeLabels(g, L, { O, cols, Y, H, W, fit: false, colSpots });

  const r = sub(D.y, p);
  g.svg.setAttribute(
    "aria-label",
    `The space of targets, one axis per example, with the column space of X a plane in it. ` +
      `Xw = (${p.map(short).join(", ")}) and y = (${D.y.map(short).join(", ")}), off the plane, ` +
      `so the residual y - Xw is (${r.map(short).join(", ")}). ` +
      (best ? `It is perpendicular to the plane: Xw is the projection of y, and the normal equations hold.` : `The projection of y onto the plane is (${D.yhat.map(short).join(", ")}).`),
  );
}

// In ℝ³ a mouse drags Xw by its handle and turns the view from anywhere
// else (a double-click turns it back); a finger or pen only drags the handle,
// so a swipe across the plot still scrolls. Xw stays in col(X): the pointer
// is read as w₁P(x₁) + w₂P(x₂) on screen.
function steer(g, root, redraw) {
  let id = null, mode = null, last = null;
  const moveW = (ev) => {
    const r = g.svg.getBoundingClientRect();
    const q = [((ev.clientX - r.left) / r.width) * PX, ((ev.clientY - r.top) / r.height) * PX];
    const { P } = camera(g.view);
    const O = P([0, 0, 0]);
    const w = solve2(sub(P(DATA[3].cols[0]), O), sub(P(DATA[3].cols[1]), O), sub(q, O));
    if (w) setW([snap(w[0], true), snap(w[1], true)]);
  };
  g.svg.addEventListener("pointerdown", (ev) => {
    const onHandle = ev.target === g.handle;
    if ((ev.pointerType !== "mouse" && !onHandle) || ev.button > 0) return;
    ev.preventDefault();
    id = ev.pointerId;
    mode = onHandle ? "w" : "turn";
    last = [ev.clientX, ev.clientY];
    g.svg.setPointerCapture(id);
    root.classList.add(onHandle ? "is-dragging" : "is-turning");
    if (onHandle) moveW(ev);
  });
  g.svg.addEventListener("pointermove", (ev) => {
    if (ev.pointerId !== id) return;
    if (mode === "w") return moveW(ev);
    const r = g.svg.getBoundingClientRect();
    const k = (1.6 * Math.PI) / r.width; // a full width of drag turns it 288°
    g.view.az -= (ev.clientX - last[0]) * k;
    g.view.elev = Math.max(-0.2, Math.min(1.45, g.view.elev + (ev.clientY - last[1]) * k));
    last = [ev.clientX, ev.clientY];
    redraw();
  });
  const end = (ev) => {
    if (ev.pointerId !== id) return;
    id = null;
    root.classList.remove("is-dragging", "is-turning");
  };
  g.svg.addEventListener("pointerup", end);
  g.svg.addEventListener("pointercancel", end);
  g.svg.addEventListener("dblclick", () => {
    Object.assign(g.view, g.view0);
    redraw();
  });
}

// Each dataset's live numbers in the math, from its blocks: w after a sign,
// the residual y − Xw an entry per example, and 𝓛.
function lossSlots(root, d) {
  const blocks = [...root.querySelectorAll(`.gdot-dim${d}`)];
  const all = (cls) => blocks.flatMap((b) => slots(b, cls));
  const n = DATA[d].y.length;
  return {
    LW: [1, 2].map((j) => all(`gdot-lw${j}`)),
    R: [...Array(n).keys()].map((i) => all(`gdot-r${i + 1}`)),
    T: all("gdot-ltot"),
  };
}

function fillLoss(live, D, w) {
  const r = sub(D.y, D.mul(w)).map((v) => (Math.abs(v) < 1e-9 ? 0 : v));
  // A w that is negative is parenthesized after a sign: + (−0.50)x₂.
  const paren = (v) => (v < 0 ? `(${fixed(v)})` : fixed(v));
  live.LW.forEach((es, j) => es.forEach((e) => (e.textContent = paren(w[j]))));
  live.R.forEach((es, i) => es.forEach((e) => (e.textContent = fixed(r[i]))));
  live.T.forEach((e) => (e.textContent = fixed(D.bowl.loss(w))));
}

function mountNormal(root) {
  const fig = root.querySelector(".gdot-cfig");
  const ctl = root.querySelector(".gdot-ctl");
  if (!fig || !ctl) return;
  fig.textContent = "";
  const boxes = { 2: document.createElement("div"), 3: document.createElement("div") };
  fig.append(boxes[2], boxes[3]);
  const plots = { 2: buildPlane(boxes[2]), 3: buildSpace(boxes[3]) };
  const sliders = buildControls(ctl, false);
  // The input plane, and the bowl, rebuilt for each dataset (and once the
  // fonts are in: its fixed labels are measured as it is built).
  const xfig = root.querySelector(".gdot-xfig");
  const lfig = root.querySelector(".gdot-lfig");
  const xplot = xfig && buildPlot(xfig);
  let lplot = null;
  const rebuildBowl = () => {
    if (!lfig) return;
    lplot = buildLossPlot(lfig, DATA[dim].bowl);
    draggable(lplot.svg, lplot.handle, root);
  };
  // g_θ's circle opening into the panel, as in §1.3.3's design recipe.
  const main = root.querySelector(".gdot-main");
  const callout = main && main.querySelector(".gdot-inside") ? buildCallout(main) : () => {};
  if (main) new ResizeObserver(() => callout()).observe(main);

  // Under the sliders, the hint offers dragging as another way to set w;
  // in a slot of its own (under the bowl and the plot of ℝⁿ), it says what
  // dragging in them does.
  let hint = root.querySelector(".gdot-ne-hint");
  const own = !!hint;
  if (!hint) {
    hint = document.createElement("p");
    hint.className = "gdot-hint gdot-ne-hint";
    ctl.appendChild(hint);
  }

  const toggle = document.createElement("div");
  toggle.className = "gdot-dimtoggle";
  toggle.setAttribute("role", "group");
  toggle.setAttribute("aria-label", "Dataset");
  const buttons = [2, 3].map((d) => {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = `<span class="gdot-bb">R</span><sup>${d}</sup>`;
    b.title = d === 2 ? "Two examples: y in \u211d\u00b2" : "Three examples: y in \u211d\u00b3";
    b.setAttribute("aria-label", d === 2 ? "Two examples, targets in R2" : "Three examples, targets in R3");
    b.addEventListener("click", () => setDim(d));
    toggle.appendChild(b);
    return b;
  });
  const head = root.querySelector(".gdot-ne-head");
  if (head) head.appendChild(toggle);
  else root.insertBefore(toggle, root.firstChild);

  let dim = root.dataset.dim === "3" ? 3 : 2;
  const W1 = slots(root, "gdot-w1"), W2 = slots(root, "gdot-w2");
  const live = { 2: lossSlots(root, 2), 3: lossSlots(root, 3) };
  const fill = (w) => {
    W1.forEach((e) => (e.textContent = fixed(w[0])));
    W2.forEach((e) => (e.textContent = fixed(w[1])));
    fillLoss(live[2], DATA[2], w);
    fillLoss(live[3], DATA[3], w);
  };
  // Each row of the panel holds its math as wide as any w makes it (w at its
  // most negative, every sign and parenthesis shown), so that dragging w
  // never wraps the plots beside it under it, or back; but no wider than the
  // row, where the two are stacked anyway. So does each centered formula
  // with live numbers in it, set from the left of that width, so that it
  // does not slide as its widest line grows and shrinks. Measured with the
  // numbers swapped in and out before the browser paints, and held in em, so
  // that it holds when CSS sets the math smaller in a narrower panel.
  const cells = [...root.querySelectorAll(".gdot-inside > .dual > :first-child")];
  const liveSlots = [...W1, ...W2, ...[2, 3].flatMap((d) => Object.values(live[d]).flat(2))];
  const formulas = [...new Set(liveSlots.map((e) => e.closest(".katex-html")))]
    .filter((h) => h && h.children.length === 1)
    .map((h) => h.firstElementChild);
  const pin = () => {
    const boxes = [...cells, ...formulas];
    boxes.forEach((c) => (c.style.minWidth = ""));
    fill([-WLIM, -WLIM]);
    // (and 0.15em more: KaTeX's vlists reach a pixel or two past its boxes)
    const ems = boxes.map((c) => c.getBoundingClientRect().width / parseFloat(getComputedStyle(c).fontSize) + 0.15);
    fill(store.w);
    boxes.forEach((c, i) => (c.style.minWidth = `min(${ems[i].toFixed(3)}em, 100%)`));
    formulas.forEach((f) => (f.style.textAlign = "left"));
  };
  const draw = onFrame(() => {
    const w = store.w;
    fill(w);
    root.dataset.normal = DATA[dim].holds(w) ? "holds" : "fails";
    syncSliders(sliders, w);
    (dim === 2 ? renderPlane : renderSpace)(plots[dim], w);
    if (xplot) renderPlot(xplot, w);
    if (lplot) renderLossPlot(lplot, w);
    callout(); // the panel's math can change width
  });
  function setDim(d) {
    dim = d;
    root.dataset.dim = d;
    boxes[2].hidden = d !== 2;
    boxes[3].hidden = d !== 3;
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(i + 2 === d)));
    const turn = "drag elsewhere in \u211d\u00b3 to turn it, double-click to reset";
    if (own) {
      const what = lfig ? "w or Xw" : "Xw";
      hint.textContent = d === 2 ? `drag ${what} to move w` : `drag ${what} to move w; ${turn}`;
    }
    else {
      const what = xplot || lfig ? "w or Xw in any plot" : "Xw in the plot";
      hint.textContent = d === 2 ? `or drag ${what}` : `or drag ${what}; ${turn}`;
    }
    pin();
    rebuildBowl();
    draw();
    // The other dataset's math moves what the leader lines join.
    document.dispatchEvent(new Event("lead:redraw"));
  }
  store.views.add(draw);
  draggable(plots[2].svg, plots[2].handle, root, (q) => solve2(DATA[2].cols[0], DATA[2].cols[1], q));
  steer(plots[3], root, draw);
  if (xplot) draggable(xplot.svg, xplot.handle, root);
  // Label sizes, and the circle's box, depend on KaTeX's webfonts.
  document.fonts.ready.then(() => {
    pin();
    rebuildBowl();
    draw();
  });
  setDim(dim);
}

document.querySelectorAll(".gdot-ne").forEach(mountNormal);

// What ortho-widget.js's figure, on the same dataset and stage, shares.
export {
  DATA, VIEW0, dotn, sub, add, scale, norm, unit, setLine, at, points, arrow, vec,
  labeler, around, anchor, baseline, buildLabels, placeLabels,
  buildStage, renderStage, placeAxisLabels, steer,
};
