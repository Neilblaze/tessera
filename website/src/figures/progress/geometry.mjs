// Fig 3, progress over milestones drawn as a linear stage. Static paths are built once here.
import * as k from "../kit/iso-kit.mjs";
import { K, STEPS } from "./model.mjs";

export const WIDTH = 600;
export const HEIGHT = 300;
export const AZIMUTH = 56;

export const BASE = { x: -170, y: -46, w: 326, d: 98, r: 9 };
const BASE_H = 10;
const FOOT_H = 5;

// the ruler runs from 0 at x = -120 to 1 at x = 120
export const X0 = -120;
export const X1 = 120;
export const xOf = (share) => X0 + (X1 - X0) * share;

const BED = { x: -156, y: -14, w: 304, d: 28, r: 2 };
const BED_TOP = 3;
const RAIL_TOP = 6.5;
const RAILS = [-11, 7];
const RULER = { x: -128, y: 15, w: 256, d: 8, r: 1 };
const RULER_TOP = 6.6;
const POST_Y = -27;
const POST_TOP = 30;
const LAMP_TOP = 37.6;
const DUCT = { x: -150, y: -41, w: 290, d: 6, r: 1.5 };

// the step plate: a hole for each step, 0 to STEPS, and a peg in the current one
const HOLE_FROM = -104;
const HOLE_GAP = 15;
export const holeX = (step) => HOLE_FROM + HOLE_GAP * step;
const STRIP = { x: HOLE_FROM - 8, y: 30, w: HOLE_GAP * STEPS + 16, d: 11, r: 2 };
const HOLE_Y = STRIP.y + STRIP.d / 2;
export const COUNTER = { x: 104, y: 29, w: 13, d: 15, h: 11 };

export const P = k.fitProjection(
  [...k.boxCorners(BASE, -BASE_H - FOOT_H, 0), [xOf(0.25), POST_Y, LAMP_TOP + 1], [xOf(1), POST_Y, LAMP_TOP + 1], [xOf(0), 0, 22]],
  WIDTH,
  HEIGHT,
  { pad: 26, azimuth: AZIMUTH },
);

const at = (point) => k.iso(point, P);
const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const D = (points, style) => k.dotsSvg(points, style);
const slab = (plan, z, h, steps = 3, bevel = 0) => k.slabOf(plan, z, h, P, steps, bevel);
const cyl = (x, y, r, z, h, steps = 28, bevel = 0) => k.cylinder(x, y, r, z, h, P, steps, bevel);
const byDepth = (points) => [...points].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));
export const move = (dx, dy, dz) => k.translateAlong(P, [dx, dy, dz]);

function base() {
  const out = [`<path class="iso-halo" d="${k.haloOf(BASE, -BASE_H - FOOT_H, BASE_H, P)}"/>`];
  for (const [x, y] of byDepth(k.corners(BASE, 22))) {
    out.push(S(cyl(x, y, 7.5, -BASE_H - FOOT_H, 1.6, 32), { tone: "lo" }));
    out.push(S(cyl(x, y, 5.8, -BASE_H - FOOT_H + 1.6, FOOT_H - 1.6, 32), { tone: "mid" }));
  }
  out.push(S(slab(BASE, -BASE_H, BASE_H, 8, 1.6), { tone: "mid", inner: L(k.sideSeam(BASE, -BASE_H + 3.2, P, 8), { tone: "faint" }) }));
  out.push(L(k.planOutline(k.insetPlan(BASE, 5), 0, P), { tone: "lo" }));
  const screws = k.corners(BASE, 11);
  out.push(L(screws.map(([x, y]) => k.ring(x, y, 2.3, 0, P, 18)).join(""), { tone: "lo" }));
  out.push(D(screws.map(([x, y]) => at([x, y, 0])), { size: 0.55 }));
  return out.join("");
}

// a cable duct along the back that the posts stand in front of
function duct() {
  const out = [];
  out.push(S(slab(DUCT, 0, 5, 3, 0.5), { tone: "mid", inner: L(k.sideSeam(DUCT, 2.5, P, 3), { tone: "faint" }) }));
  const screws = [];
  for (let x = DUCT.x + 6; x < DUCT.x + DUCT.w - 3; x += 30) screws.push(at([x, DUCT.y + DUCT.d / 2, 5]));
  out.push(D(screws, { size: 0.45 }));
  return out.join("");
}

function post(index) {
  const x = xOf((index + 1) / K);
  const y = POST_Y;
  const out = [];
  const foot = { x: x - 6, y: y - 5, w: 12, d: 10, r: 1.4 };
  out.push(S(slab(foot, 0, 2.2, 3, 0.4), { tone: "lo" }));
  out.push(D([at([foot.x + 1.8, foot.y + foot.d - 1.8, 2.2]), at([foot.x + foot.w - 1.8, foot.y + foot.d - 1.8, 2.2]), at([foot.x + foot.w - 1.8, foot.y + 1.8, 2.2])], { size: 0.42 }));
  out.push(S(cyl(x, y, 3.6, 2.2, 2.4, 28, 0.4), { tone: "mid" }));
  out.push(S(cyl(x, y, 2.1, 4.6, POST_TOP - 4.6, 22), { tone: "mid", crease: "none", inner: L(k.sideArc(x, y, 2.1, 12, P, 12) + k.sideArc(x, y, 2.1, 22, P, 12), { tone: "faint" }) }));
  // the lamp: a knurled housing, a bezel and a lens that latches on
  out.push(S(cyl(x, y, 4.6, POST_TOP, 1.4, 36, 0.3), { tone: "mid" }));
  out.push(S(cyl(x, y, 4.1, POST_TOP + 1.4, 4.6, 36), { tone: "mid" }));
  out.push(L(k.knurl(x, y, 4.1, POST_TOP + 1.6, POST_TOP + 4.2, 30, P, 0.3), { tone: "lo" }));
  out.push(L(k.sideArc(x, y, 4.1, POST_TOP + 4.2, P, 24), { tone: "faint" }));
  // the latch: a block clamped to the column and a trip lever reaching toward the rails,
  // which the rider knocks over as it passes
  out.push(S(slab({ x: x - 3.2, y: y + 1.2, w: 6.4, d: 4.2, r: 0.8 }, 9, 6, 2, 0.4), { tone: "mid" }));
  out.push(D([at([x - 1.8, y + 5.4 - 0.01, 12]), at([x + 1.8, y + 5.4 - 0.01, 12])], { size: 0.4 }));
  out.push(S(slab({ x: x - 0.9, y: y + 5.4, w: 1.8, d: 6.6, r: 0.4 }, 10.6, 1.8, 2), { tone: "mid" }));
  out.push(S(cyl(x, y + 12, 1.4, 9.6, 3.6, 16), { tone: "hi", crease: "lo" }));
  out.push(`<g class="progress-lamp" data-part="lamp${index + 1}">${S(cyl(x, y, 3.2, POST_TOP + 6, LAMP_TOP - POST_TOP - 6, 32, 0.4), { tone: "hi", crease: "lo" })}${L(k.ring(x, y, 1.8, LAMP_TOP, P, 24), { tone: "faint" })}</g>`);
  return out.join("");
}

function bed() {
  const out = [];
  out.push(S(slab(BED, 0, BED_TOP, 3, 0.5), { tone: "mid", inner: L(k.sideSeam(BED, 1.5, P, 3), { tone: "faint" }) }));
  for (const y of RAILS) {
    const plan = { x: BED.x + 8, y, w: BED.w - 16, d: 4, r: 0.6 };
    out.push(S(slab(plan, BED_TOP, RAIL_TOP - BED_TOP, 2, 0.4), { tone: "mid" }));
    const screws = [];
    for (let x = plan.x + 5; x < plan.x + plan.w - 2; x += 24) screws.push(at([x, y + 2, RAIL_TOP]));
    out.push(D(screws, { size: 0.4 }));
  }
  for (const x of [BED.x + 1.5, BED.x + BED.w - 7.5]) {
    out.push(S(slab({ x, y: -13, w: 6, d: 26, r: 1 }, BED_TOP, 9, 2, 0.5), { tone: "mid" }));
    out.push(D([at([x + 3, -8, BED_TOP + 9]), at([x + 3, 8, BED_TOP + 9])], { size: 0.45 }));
  }
  // rubber bumpers on the inner faces of the stops
  out.push(S(cyl(BED.x + 7.5 + 1.2, 0, 2.2, RAIL_TOP + 1.2, 2.6, 18), { tone: "lo" }));
  out.push(S(cyl(BED.x + BED.w - 7.5 - 1.2, 0, 2.2, RAIL_TOP + 1.2, 2.6, 18), { tone: "lo" }));
  return out.join("");
}

function ruler() {
  const out = [];
  out.push(S(slab(RULER, 0, RULER_TOP, 3, 0.5), { tone: "mid" }));
  const minor = [];
  const major = [];
  const zero = [];
  for (let step = 0; step <= 20; step++) {
    const x = xOf(step / 20);
    const big = step % 5 === 0;
    const d = k.lineOnTop([x, RULER.y + 0.8], [x, RULER.y + 0.8 + (big ? 4.6 : 2.4)], RULER_TOP, P);
    (step === 0 ? zero : big ? major : minor).push(d);
  }
  out.push(L(k.lineOnTop([RULER.x + 3, RULER.y + 0.8], [RULER.x + RULER.w - 3, RULER.y + 0.8], RULER_TOP, P), { tone: "faint" }));
  out.push(L(minor.join(""), { tone: "lo" }), L(major.join(""), { tone: "mid" }), L(zero.join(""), { tone: "hi" }));
  out.push(D([at([RULER.x + 2.4, RULER.y + 4, RULER_TOP]), at([RULER.x + RULER.w - 2.4, RULER.y + 4, RULER_TOP])], { size: 0.45 }));
  for (const x of [RULER.x - 5, RULER.x + RULER.w]) {
    out.push(S(slab({ x, y: RULER.y - 1, w: 5, d: RULER.d + 2, r: 1 }, 0, RULER_TOP + 1.6, 2, 0.4), { tone: "mid" }));
    out.push(D([at([x + 2.5, RULER.y + RULER.d / 2, RULER_TOP + 1.6])], { size: 0.45 }));
  }
  return out.join("");
}

// the carriage, built with its front face (its index) at x = 0
function carriage() {
  const plan = { x: -22, y: -13, w: 22, d: 26, r: 2 };
  const out = [];
  out.push(`<path class="iso-halo progress-shadow" d="${k.haloOf(k.insetPlan(plan, 3), RAIL_TOP, 0.1, P)}"/>`);
  for (const y of RAILS) {
    const bush = { x: plan.x + 2, y: y - 1.2, w: plan.w - 4, d: 6.4, r: 0.8 };
    out.push(S(slab(bush, RAIL_TOP - 0.01, 1.2, 2), { tone: "mid", crease: "none" }));
  }
  out.push(S(slab(plan, RAIL_TOP + 1.2, 3.2, 4, 0.6), { tone: "hi", crease: "lo", inner: L(k.sideSeam(plan, RAIL_TOP + 2.8, P, 4), { tone: "faint" }) }));
  const top = RAIL_TOP + 4.4;
  out.push(D(k.corners(plan, 3).map(([x, y]) => at([x, y, top])), { size: 0.45 }));
  // the index tongue that reaches over the ruler
  const tongue = { x: -1.8, y: plan.y + plan.d - 0.01, w: 1.8, d: 9.4, r: 0.4 };
  out.push(S(slab(tongue, RAIL_TOP + 1.2, 0.8, 2), { tone: "hi", crease: "lo" }));
  out.push(L(k.lineOnTop([-0.9, tongue.y], [-0.9, tongue.y + tongue.d], RAIL_TOP + 2, P), { tone: "hi" }));
  // the lamp on top: base, housing, then the lit lens
  out.push(S(cyl(-11, 0, 4.4, top, 1.6, 32, 0.3), { tone: "mid" }));
  out.push(S(cyl(-11, 0, 3.4, top + 1.6, 4.6, 32), { tone: "mid", inner: L(k.sideArc(-11, 0, 3.4, top + 3.6, P, 20), { tone: "faint" }) }));
  out.push(S(cyl(-11, 0, 2.8, top + 6.2, 1.6, 28, 0.3), { tone: "hi", lit: true }));
  out.push(L(k.ring(-11, 0, 1.4, top + 7.8, P, 20), { tone: "lit" }));
  // a knurled handle on the back face
  out.push(S(slab({ x: plan.x - 2.6, y: -1.4, w: 2.6, d: 2.8, r: 0.6 }, RAIL_TOP + 1.2, 2, 2), { tone: "mid", crease: "none" }));
  return out.join("");
}

// the max-hold rider, built with its back face at x = 0: it is pushed, and stays
function rider() {
  const plan = { x: 0, y: -12, w: 8, d: 24, r: 1.4 };
  const out = [];
  for (const y of RAILS) out.push(S(slab({ x: 1, y: y - 0.8, w: 6, d: 5.6, r: 0.6 }, RAIL_TOP - 0.01, 1, 2), { tone: "lo", crease: "none" }));
  out.push(S(slab(plan, RAIL_TOP + 1, 3, 3, 0.5), { tone: "hi", crease: "lo" }));
  out.push(L(k.lineOnTop([plan.x, -6], [plan.x + plan.w, -6], RAIL_TOP + 4, P) + k.lineOnTop([plan.x, 6], [plan.x + plan.w, 6], RAIL_TOP + 4, P), { tone: "faint" }));
  out.push(S(cyl(4, 0, 2.4, RAIL_TOP + 4, 3.4, 22), { tone: "mid" }));
  out.push(L(k.knurl(4, 0, 2.4, RAIL_TOP + 4, RAIL_TOP + 7.4, 18, P, 0.3), { tone: "lo" }));
  out.push(D([at([4, 0, RAIL_TOP + 7.4])], { size: 0.5, tone: "hi" }));
  const tongue = { x: 0, y: plan.y + plan.d - 0.01, w: 1.8, d: 10.4, r: 0.4 };
  out.push(S(slab(tongue, RAIL_TOP + 1, 0.8, 2), { tone: "hi", crease: "lo" }));
  out.push(L(k.lineOnTop([0.9, tongue.y], [0.9, tongue.y + tongue.d], RAIL_TOP + 1.8, P), { tone: "hi" }));
  return out.join("");
}

function stepPlate() {
  const out = [];
  out.push(S(slab(STRIP, 0, 0.8, 4), { tone: "lo", crease: "none" }));
  const rings = [];
  for (let step = 0; step <= STEPS; step++) rings.push(k.ring(holeX(step), HOLE_Y, 2.2, 0.8, P, 20));
  out.push(L(rings.join(""), { tone: "lo" }));
  out.push(L(k.ring(holeX(0), HOLE_Y, 3.4, 0.8, P, 24), { tone: "faint" }));
  out.push(D([at([STRIP.x + 2.6, HOLE_Y, 0.8]), at([STRIP.x + STRIP.w - 2.6, HOLE_Y, 0.8])], { size: 0.45 }));
  return out.join("");
}

// the peg that marks the step, built in hole 0
function peg() {
  const x = holeX(0);
  return S(cyl(x, HOLE_Y, 2.2, 0.8, 3.6, 22, 0.3), { tone: "hi", crease: "lo" }) + D([at([x, HOLE_Y, 4.4])], { size: 0.5, tone: "hi" });
}

function counter() {
  const plan = { ...COUNTER, r: 1.6 };
  const face = plan.y + plan.d;
  const out = [];
  out.push(S(slab(plan, 0, COUNTER.h, 4, 0.6), { tone: "mid", inner: L(k.sideSeam(plan, 2.6, P, 4), { tone: "faint" }) }));
  out.push(L(k.planOutline(k.insetPlan(plan, 1.8), COUNTER.h, P, 3), { tone: "faint" }));
  out.push(D(k.corners(plan, 2.6).map(([x, y]) => at([x, y, COUNTER.h])), { size: 0.42 }));
  out.push(S(cyl(plan.x + plan.w / 2, plan.y + 5.4, 2.1, COUNTER.h, 1.6, 20, 0.3), { tone: "mid" }));
  const m = k.sideMatrix([plan.x, face], COUNTER.h, P, "left");
  const win = { u0: 2.2, u1: plan.w - 2.2, v0: 3, v1: 8.4 };
  const rect = (inset) => `M${win.u0 + inset} ${win.v0 + inset}H${win.u1 - inset}V${win.v1 - inset}H${win.u0 + inset}Z`;
  out.push(`<g transform="${m}"><path class="progress-window" d="${rect(0)}"/><path class="iso-line" data-tone="lo" d="${rect(0)}"/><path class="iso-line" data-tone="faint" d="${rect(0.6)}"/><text data-part="count" class="iso-face-text progress-count" data-tone="hi" x="${(win.u0 + win.u1) / 2}" y="${win.v1 - 1.3}" font-size="3.9" text-anchor="middle">00</text></g>`);
  return out.join("");
}

function labelPlate() {
  const plan = { x: -160, y: 31, w: 40, d: 12, r: 1.5 };
  const out = [];
  out.push(S(slab(plan, 0, 0.8, 4), { tone: "lo", crease: "none" }));
  out.push(L(k.planOutline(k.insetPlan(plan, 1.6), 0.8, P, 3), { tone: "faint" }));
  out.push(L(k.lineOnTop([plan.x + 5, plan.y + 4], [plan.x + 27, plan.y + 4], 0.8, P), { tone: "lo", free: true }));
  out.push(L(k.lineOnTop([plan.x + 5, plan.y + 6.2], [plan.x + 20, plan.y + 6.2], 0.8, P), { tone: "lo", free: true }));
  out.push(L(k.lineOnTop([plan.x + 5, plan.y + 8.4], [plan.x + 24, plan.y + 8.4], 0.8, P), { tone: "lo", free: true }));
  out.push(D([at([plan.x + plan.w - 4, plan.y + 4, 0.8]), at([plan.x + plan.w - 4, plan.y + plan.d - 4, 0.8])], { size: 0.45 }));
  return out.join("");
}

export const ART = {
  back: [base(), duct(), ...Array.from({ length: K }, (_, index) => post(index)), bed(), ruler()].join(""),
  carriage: carriage(),
  rider: rider(),
  front: [stepPlate(), counter(), labelPlate()].join(""),
  peg: peg(),
};

export const LABEL =
  "A linear stage on a base plate. A carriage with a lamp, standing for an agent run, rides two rails and stops wherever the share of milestones holding after the current step puts it, on a ruler from 0 to 1. It pushes a rider ahead of it that stays at the furthest point reached, and four milestone posts behind the rails, at a quarter, a half, three quarters and one, each have a lamp that latches on when the rider reaches it. A peg on a plate in front marks the step.";
