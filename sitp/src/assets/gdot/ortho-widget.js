// The residual against X's columns, a figure of §1.3.4 (src/book.md): the
// normal equations read a row at a time. Xᵀ(y − Xw) = 0 has one row per
// column xⱼ of X, xⱼᵀ(y − Xw) = 0, and each says the residual y − Xw is
// orthogonal to that column. Every vector of col(X) is a combination of the
// columns, so a residual orthogonal to each is orthogonal to all of col(X):
// Xw is then the foot of the perpendicular from y, y's projection onto
// col(X), and the w that puts it there solves XᵀXw = Xᵀy.
//
// The dataset is normal-widget.js's three examples, targets in ℝ³, where
// col(X) is a plane that y is off, drawn on the same stage. Through Xw run
// the plane's two lines along x₁ and x₂, dashed; on each, the residual casts
// a shadow, its part along that column, out to the foot of the perpendicular
// dropped from y to the line (dashed too, the right angle at its foot
// marked). A shadow's signed length is xⱼᵀ(y − Xw)/‖xⱼ‖, a row of the normal
// equations over the column's length, so a row holds just when its shadow is
// gone, and y − Xw then meets that line at a right angle (marked in green).
// Both gone, Xw is Xŵ, ringed, and y − Xw stands perpendicular to the plane.
// The columns being orthogonal here, each row has one wⱼ alone in it (w₁ = 1
// zeroes the first, w₂ = 0 the second), and each shadow ends where its wⱼ
// has to go; columns at an angle share the w's between the rows, which is
// what solving XᵀXw = Xᵀy untangles.
//
// Markup: a <div class="gdot gdot-ortho"> around a .gdot-ne-grid of
//   .gdot-ne-math  display math with placeholders whose text is swapped
//                  here, as in gdot-widget.js: gdot-w1 / gdot-w2 (w),
//                  gdot-o-r1 … gdot-o-r3 (y − Xw), gdot-o-d1 / gdot-o-d2
//                  (each row of Xᵀ(y − Xw)); and typeset marks shown by CSS:
//                  gdot-o-ok1 / gdot-o-ok2 (a ✓ after each row, off data-o1 /
//                  data-o2, "0" | "not") and, where the rows are stacked,
//                  normal-widget.js's gdot-neq / gdot-nne / gdot-nok, off
//                  data-normal ("holds" | "fails");
//   .gdot-ne-side  holding .gdot-ofig, filled with the plot, and .gdot-ctl,
//                  with sliders for w.
// The w is the page's own, shared with the other figures. Styling: the
// .gdot-ne panel's classes, and `.gdot-ortho` and what follows it in
// theme/css/custom.css.

import { PX, WLIM, store, fixed, short, el, buildControls, slots, onFrame, syncSliders } from "./gdot-widget.js";
import {
  DATA, dotn, sub, add, scale, norm, unit, setLine, at, points, arrow, vec,
  buildLabels, placeLabels, buildStage, renderStage, placeAxisLabels, steer,
} from "./normal-widget.js";

const D = DATA[3];
// Turned further toward face on than normal-widget.js's view, so the
// shadows, which lie in the plane, have room, and still oblique enough that
// y − Xw is seen leaving it.
const VIEW = { az: (-28 * Math.PI) / 180, elev: (8 * Math.PI) / 180 };
const RIGHT = 0.2; // a right angle's mark, in data units
const clean = (v) => (Math.abs(v) < 1e-9 ? 0 : v);

function build(fig) {
  const g = buildStage(fig, VIEW);
  const mid = g.mid;
  g.guides = [0, 1].map(() => el("line", { class: "gdot-guide" }, mid));
  g.shadows = [0, 1].map(() => el("line", { class: "gdot-shadow" }, mid));
  g.cols = D.cols.map(() => vec(mid, "gdot-col"));
  g.hat = el("circle", { class: "gdot-yhat", r: 3.4 }, mid);
  g.w = vec(mid, "gdot-w");
  // Off the plane, on y's side, so behind it or in front on every render.
  g.drops = [0, 1].map(() => el("line", { class: "gdot-perp" }));
  g.corners = [0, 1].map(() => el("polyline", { class: "gdot-right" }));
  g.oks = [0, 1].map(() => el("polyline", { class: "gdot-rightok" }));
  g.y = { shaft: el("line", { class: "gdot-yshaft" }), head: el("polygon", { class: "gdot-yhead" }) };
  g.res = vec(null, "gdot-res");
  g.lab = buildLabels(el("g", {}, g.svg), 3);
  g.handle = el("circle", { class: "gdot-handle", r: 15 }, g.svg);
  return g;
}

// A right angle at q between directions u and v (in ℝ³), its legs s long.
const corner = (P, q, u, v, s) => [add(q, scale(u, s)), add(q, scale(add(u, v), s)), add(q, scale(v, s))].map(P);

function render(g, w) {
  const { P, layer, O, L, corners } = renderStage(g);
  const p = D.mul(w), r = sub(D.y, p);
  const d = D.cols.map((c) => clean(dotn(c, r)));
  const feet = D.cols.map((c, j) => add(p, scale(c, d[j] / dotn(c, c))));
  const [W, Y, H] = [P(p), P(D.y), P(D.yhat)];
  const cols = D.cols.map(P);
  const F = feet.map(P);

  // In the plane: through Xw, the line along each column, across the patch,
  // and on it the residual's shadow.
  const ends = [0, 1].map((j) => {
    const a = w.slice(), b = w.slice();
    a[j] = -WLIM;
    b[j] = WLIM;
    return [P(D.mul(a)), P(D.mul(b))];
  });
  g.guides.forEach((l, j) => setLine(l, ...ends[j]));
  g.shadows.forEach((l, j) => {
    l.style.display = d[j] ? "" : "none";
    setLine(l, W, F[j]);
  });
  cols.forEach((c, j) => arrow(g.cols[j], O, c, 9));
  arrow(g.w, O, W);
  at(g.handle, W);
  at(g.hat, H);

  // Off it: y, the residual, and for each column either the perpendicular
  // from y to its line with the right angle at its foot, or, the shadow gone
  // and the perpendicular now the residual itself, the right angle that the
  // residual makes with the line. That one's leg along the line points into
  // the patch.
  const rh = unit(r);
  D.cols.forEach((c, j) => {
    const zero = !d[j];
    g.drops[j].style.display = g.corners[j].style.display = zero ? "none" : "";
    g.oks[j].style.display = zero ? "" : "none";
    if (zero) {
      points(g.oks[j], corner(P, p, rh, scale(unit(c), w[j] > 0 ? -1 : 1), RIGHT));
    } else {
      setLine(g.drops[j], Y, F[j]);
      const len = norm(sub(p, feet[j]));
      points(g.corners[j], corner(P, feet[j], unit(sub(D.y, feet[j])), unit(sub(p, feet[j])), Math.min(RIGHT, 0.5 * len)));
    }
  });
  arrow(g.y, O, Y);
  arrow(g.res, W, Y, 9);
  const side = layer(dotn(g.n, D.y));
  for (const e of [...g.drops, ...g.corners, ...g.oks, g.y.shaft, g.y.head, g.res.shaft, g.res.head]) side.appendChild(e);

  [W, Y, ...cols].forEach((q) => L.seg(O, q));
  ends.forEach(([a, b]) => L.seg(a, b));
  L.seg(W, Y);
  F.forEach((f, j) => d[j] && L.seg(Y, f));
  L.box({ x: H[0] - 5, y: H[1] - 5, w: 10, h: 10 });
  placeAxisLabels(g, L, P, O);
  const colSpots = corners.map((c) => [c[0] + 0.22 * (O[0] - c[0]), c[1] + 0.22 * (O[1] - c[1]), "middle", "0.35em"]);
  placeLabels(g, L, { O, cols, Y, H, W, fit: false, colSpots });

  const says = (j) =>
    d[j] ? `${short(d[j])}, so the residual is not orthogonal to x${j + 1}` : `0, so the residual is orthogonal to x${j + 1}`;
  g.svg.setAttribute(
    "aria-label",
    `The space of targets, one axis per example, with the column space of X a plane in it and y off it. ` +
      `Xw = (${p.map(short).join(", ")}) and the residual y - Xw = (${r.map(short).join(", ")}). ` +
      `Its dot product with x1 is ${says(0)}; with x2, ${says(1)}. ` +
      (d[0] || d[1]
        ? `The projection of y onto the plane is (${D.yhat.map(short).join(", ")}).`
        : `So it is perpendicular to the plane: Xw is the projection of y, and the normal equations hold.`),
  );
  return d;
}

function mountOrtho(root) {
  const fig = root.querySelector(".gdot-ofig");
  const ctl = root.querySelector(".gdot-ctl");
  if (!fig || !ctl) return;
  fig.textContent = "";
  const plot = build(fig);
  const sliders = buildControls(ctl, false);
  const hint = document.createElement("p");
  hint.className = "gdot-hint gdot-ne-hint";
  hint.textContent = "or drag Xw; drag elsewhere to turn, double-click to reset";
  ctl.appendChild(hint);

  const W1 = slots(root, "gdot-w1"), W2 = slots(root, "gdot-w2");
  const R = [1, 2, 3].map((i) => slots(root, `gdot-o-r${i}`));
  const Dots = [1, 2].map((j) => slots(root, `gdot-o-d${j}`));
  const draw = onFrame(() => {
    const w = store.w;
    const r = sub(D.y, D.mul(w)).map(clean);
    W1.forEach((e) => (e.textContent = fixed(w[0])));
    W2.forEach((e) => (e.textContent = fixed(w[1])));
    R.forEach((es, i) => es.forEach((e) => (e.textContent = fixed(r[i]))));
    syncSliders(sliders, w);
    const d = render(plot, w);
    Dots.forEach((es, j) => es.forEach((e) => (e.textContent = fixed(d[j]))));
    root.dataset.o1 = d[0] ? "not" : "0";
    root.dataset.o2 = d[1] ? "not" : "0";
    root.dataset.normal = d[0] || d[1] ? "fails" : "holds";
  });
  store.views.add(draw);
  steer(plot, root, draw);
  // Label sizes depend on KaTeX's webfonts.
  document.fonts.ready.then(draw);
  draw();
}

document.querySelectorAll(".gdot-ortho").forEach(mountOrtho);
