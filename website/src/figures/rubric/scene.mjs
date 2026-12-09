// Every static path of Fig 1, computed once. The scene is plain data, layers of items,
// so the standalone build (strings) and the React figure (JSX) draw the same thing.
//
// item kinds
//   { k: "s", paths, tone, crease, lit, flat, inner: [line items], cls } a solid
//   { k: "l", d, tone, free }                                         a line
//   { k: "d", points, size, tone }                                    dots
//   { k: "p", d, cls }                                                a plain path (halo, hole)
//   { k: "t", transform, text, size }                                 the one engraved word
//   { k: "clip", id, d, items }                                       items clipped to d
import * as k from "../kit/iso-kit.mjs";
import { WEIGHTS } from "./model.mjs";
import {
  ARM, ARM_TOP, ARM_Z, BASE, BASE_H, BED, BED_TOP, CARD, CARD_H, CARD_TOP, COLUMN, DIAL, DIAL_FROM, DIAL_H, DIAL_R,
  DIAL_SPAN, DIAL_TOP, DIAL_Z, FOOT_H, GEARBOX, GEARBOX_H, HOLE_R, HOLE_Y, HOUSING_R, HOUSING_Z, P, PIN_LEN, PIN_R,
  PIN_REST, PILLOW, COIL_R, PITCH, RACK, RACK_TOP, RAILS, RAIL_H, ROW_FROM, ROW_X, SADDLE, SADDLE_TOP, SADDLE_Z, SHAFT, SHAFT_TOP,
  SHAFT_Z, TOOTH_GAP, TOOTH_H, TOOTH_W, at,
} from "./view.mjs";

// solids carry the shape they were built from, so the audit can check what is drawn
const slab = (plan, z, h, _P, steps = 8, bevel = 0) => ({ paths: k.slabOf(plan, z, h, P, steps, bevel), geo: ["slab", plan, z, h, steps] });
const cyl = (cx, cy, r, z, h, _P, steps = 32, bevel = 0) => ({ paths: k.cylinder(cx, cy, r, z, h, P, steps, bevel), geo: ["cylinder", cx, cy, r, z, h] });
const ext = (ring, z, h) => ({ paths: k.extrude(ring, z, h, P), geo: ["extruded", ring, z, h] });
const S = (built, o = {}) => ({ k: "s", paths: built.paths, geo: built.geo, tone: o.tone ?? "mid", crease: o.crease ?? "faint", lit: !!o.lit, flat: !!o.flat, inner: o.inner ?? [], cls: o.cls });
const L = (d, o = {}) => ({ k: "l", d, tone: o.tone ?? "lo", free: o.free });
const D = (points, o = {}) => ({ k: "d", points, size: o.size ?? 0.5, tone: o.tone ?? "mid" });
const H = (d, cls = "iso-halo") => ({ k: "p", d, cls });
const byDepth = (points) => [...points].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));
const top = (points, z) => points.map(([x, y]) => at([x, y, z]));

// a small part count, for the report: every solid is one part
let parts = 0;
const count = (items) => {
  parts += items.filter((item) => item.k === "s").length;
  return items;
};

// ---------------------------------------------------------------- base and frame
function base() {
  const out = [H(k.haloOf(BASE, -BASE_H - FOOT_H, BASE_H, P))];
  for (const [x, y] of byDepth(k.corners(BASE, 22))) {
    out.push(S(cyl(x, y, 7, -BASE_H - FOOT_H, 1.6, P, 28), { tone: "lo" }));
    out.push(S(cyl(x, y, 5.4, -BASE_H - FOOT_H + 1.6, FOOT_H - 1.6, P, 28)));
  }
  out.push(S(slab(BASE, -BASE_H, BASE_H, P, 8, 1.6), { inner: [L(k.sideSeam(BASE, -3.2, P, 8), { tone: "faint" })] }));
  out.push(L(k.planOutline(k.insetPlan(BASE, 5), 0, P), { tone: "lo" }));
  const screws = k.corners(BASE, 10);
  out.push(L(screws.map(([x, y]) => k.ring(x, y, 2.2, 0, P, 16)).join("")));
  out.push(D(top(screws, 0), { size: 0.5 }));

  // a bench rule along the left edge
  const rule = { x: BASE.x + 9.6, y: -52, w: 5, d: 92, r: 0.6 };
  out.push(S(slab(rule, 0, 0.6, P, 2), { tone: "lo", crease: "none" }));
  const marks = k.topTicks(rule.y + 2, rule.y + rule.d - 2, 2, 5, rule.x + rule.w, 0.6, [-1.4, -2.8], P, "y");
  out.push(L(marks.minor, { tone: "lo" }), L(marks.major, { tone: "mid" }));
  out.push(D(top([[rule.x + 1.4, rule.y + 1.2], [rule.x + 1.4, rule.y + rule.d - 1.2]], 0.6), { size: 0.4 }));

  // label plate, front right: three rule lines that stand for its text
  const plate = { x: 84, y: 24, w: 46, d: 20, r: 1.6 };
  out.push(S(slab(plate, 0, 0.8, P, 4), { tone: "lo", crease: "faint" }));
  out.push(L(k.planOutline(k.insetPlan(plate, 1.6), 0.8, P, 4), { tone: "faint" }));
  out.push(L(k.lineOnTop([plate.x + 6, plate.y + 6.5], [plate.x + 31, plate.y + 6.5], 0.8, P), { free: true }));
  out.push(L(k.lineOnTop([plate.x + 6, plate.y + 10], [plate.x + 38, plate.y + 10], 0.8, P), { free: true }));
  out.push(L(k.lineOnTop([plate.x + 6, plate.y + 13.5], [plate.x + 24, plate.y + 13.5], 0.8, P), { free: true }));
  out.push(D(top([[plate.x + 3.4, plate.y + plate.d / 2], [plate.x + plate.w - 3.4, plate.y + plate.d / 2]], 0.8), { size: 0.45 }));
  return count(out);
}

// the square drive shaft, its pillow block and bearing, the two rails and their stops
function frame() {
  const out = [];
  const pillow = PILLOW;
  out.push(S(slab(pillow, 0, 13, P, 3, 0.5)));
  out.push(L(k.planOutline(k.insetPlan(pillow, 2.2), 13, P, 3), { tone: "faint" }));
  out.push(D(top([[pillow.x + 6, pillow.y + 3], [pillow.x + 6, pillow.y + pillow.d - 3]], 13), { size: 0.45 }));
  return count(out);
}

function shaft() {
  return count([S(slab(SHAFT, SHAFT_Z, SHAFT_TOP - SHAFT_Z, P, 2), { tone: "mid", crease: "lo" })]);
}

function frame2() {
  const out = [];
  // the return spring's anchor screw on the pillow block
  out.push(D([at([PILLOW.x + PILLOW.w, SHAFT.y + SHAFT.d / 2 + COIL_R, (SHAFT_Z + SHAFT_TOP) / 2])], { size: 0.7, tone: "hi" }));
  const bearing = { x: 104, y: -77, w: 4, d: 10, r: 0.8 };
  out.push(S(slab(bearing, 2, 10, P, 2, 0.4)));
  // gearbox under the dial
  out.push(S(slab(GEARBOX, 0, GEARBOX_H, P, 4, 0.8), { inner: [L(k.sideSeam(GEARBOX, 12, P, 4), { tone: "faint" })] }));
  out.push(L(k.planOutline(k.insetPlan(GEARBOX, 2.4), GEARBOX_H, P, 4), { tone: "faint" }));
  out.push(D(top(k.corners(GEARBOX, 4), GEARBOX_H), { size: 0.45 }));
  // an oil cup on the gearbox lid
  const cup = [GEARBOX.x + 5.4, GEARBOX.y + GEARBOX.d - 5.4];
  out.push(S(cyl(cup[0], cup[1], 1.4, GEARBOX_H, 2.6, P, 16), { crease: "none" }));
  out.push(S(cyl(cup[0], cup[1], 2.4, GEARBOX_H + 2.6, 1.8, P, 20), { crease: "lo" }));
  out.push(L(k.knurl(cup[0], cup[1], 2.4, GEARBOX_H + 2.6, GEARBOX_H + 4.4, 16, P, 0.25)));
  // rails with screw rows, a stop at each end: the left one is behind the rails' ends,
  // the right one in front of them
  const stop = (x) => {
    const plan = { x, y: RAILS[0].y - 2, w: 5, d: RAILS[1].y + RAILS[1].d - RAILS[0].y + 4, r: 1.2 };
    out.push(S(slab(plan, 0, 9, P, 3, 0.5)));
    out.push(D(top([[x + 2.5, plan.y + 3], [x + 2.5, plan.y + plan.d - 3]], 9), { size: 0.45 }));
  };
  stop(RAILS[0].x - 5);
  for (const rail of RAILS) {
    out.push(S(slab(rail, 0, RAIL_H, P, 3, 0.4)));
    const screws = [];
    for (let x = rail.x + 10; x < rail.x + rail.w - 4; x += 20) screws.push([x, rail.y + rail.d / 2]);
    out.push(D(top(screws, RAIL_H), { size: 0.4 }));
  }
  stop(RAILS[0].x + RAILS[0].w);
  return count(out);
}

// --------------------------------------------------------------- the card bed
function bed() {
  const out = [H(k.haloOf(k.insetPlan(BED, 2), 0, 1, P), "iso-halo rb-soft")];
  out.push(S(slab(BED, 0, BED_TOP, P, 5, 0.8), { inner: [L(k.sideSeam(BED, 3.4, P, 5), { tone: "faint" })] }));
  out.push(D(top(k.corners(BED, 4.2), BED_TOP), { size: 0.45 }));

  // chad drawer in the bed's front face, with a bar pull
  const drawer = { x: -36, y: BED.y + BED.d, w: 38, d: 1.6, r: 0.6 };
  out.push(S(slab(drawer, 2.2, 5.8, P, 2, 0.3)));
  out.push(S(slab({ x: -26, y: drawer.y + drawer.d, w: 14, d: 2, r: 0.8 }, 4, 2, P, 3, 0.25)));
  out.push(D(top([[drawer.x + 3, drawer.y + 0.8], [drawer.x + drawer.w - 3, drawer.y + 0.8]], 8), { size: 0.4 }));

  // ruler along the card's back edge, its long ticks on the row edges
  const strip = { x: ROW_FROM - 2, y: CARD.y - 6.4, w: PITCH * WEIGHTS.length + 4, d: 4.2, r: 0.6 };
  out.push(S(slab(strip, BED_TOP, 0.6, P, 2), { tone: "lo", crease: "none" }));
  const ticks = k.topTicks(ROW_FROM, ROW_FROM + PITCH * WEIGHTS.length, 2.2, 10, strip.y + strip.d, BED_TOP + 0.6, [-1.3, -2.8], P);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));

  // card stops at the left, a clamp bar with two thumb screws at the right
  for (const y of [-24, 16]) out.push(S(cyl(CARD.x - 1.6, y, 1.6, BED_TOP, 3.2, P, 16), { crease: "lo" }));

  return count(out);
}

// the card itself: a cut corner, row edges, printed text, the punch targets
function cardRing() {
  const { x, y, w, d } = CARD;
  return [
    [x + 5, y],
    [x + w, y],
    [x + w, y + d],
    [x, y + d],
    [x, y + 5],
  ];
}

function card() {
  const out = [];
  out.push(S(ext(cardRing(), BED_TOP, CARD_H), { tone: "hi", crease: "lo", cls: "rb-card" }));
  const z = CARD_TOP;
  const edges = [];
  for (let i = 1; i < WEIGHTS.length; i++) edges.push(k.lineOnTop([ROW_FROM + PITCH * i, CARD.y], [ROW_FROM + PITCH * i, CARD.y + CARD.d], z, P));
  out.push(L(edges.join(""), { tone: "faint" }));
  // two lines of print per row, the criterion's wording
  const print = [];
  const lengths = [
    [22, 18, 9],
    [20, 13, 0],
    [22, 21, 15],
    [16, 0, 0],
    [21, 17, 6],
  ];
  ROW_X.forEach((cx, i) => {
    lengths[i].forEach((len, j) => {
      if (!len) return;
      const lx = cx - 6.4 + j * 3.4;
      print.push(k.lineOnTop([lx, CARD.y + 6], [lx, CARD.y + 6 + len], z, P));
    });
  });
  out.push(L(print.join(""), { tone: "mid", free: true }));
  // the target each punch lands on, and a short index line from it to the rack edge
  out.push(L(ROW_X.map((cx) => k.ring(cx, HOLE_Y, 3.4, z, P, 28)).join(""), { tone: "lo" }));
  out.push(L(ROW_X.map((cx) => k.lineOnTop([cx, HOLE_Y + 3.4], [cx, CARD.y + CARD.d], z, P)).join(""), { tone: "faint" }));

  // clamp bar across the card's right end
  const bar = { x: CARD.x + CARD.w - 3, y: CARD.y + 3, w: 9, d: CARD.d - 6, r: 1.4 };
  out.push(S(slab(bar, CARD_TOP, 2.4, P, 3, 0.4)));
  for (const y of [bar.y + 9, bar.y + bar.d - 9]) {
    const cx = bar.x + bar.w / 2;
    out.push(S(cyl(cx, y, 2.6, CARD_TOP + 2.4, 3.6, P, 24), { crease: "lo" }));
    out.push(L(k.knurl(cx, y, 2.6, CARD_TOP + 2.4, CARD_TOP + 6, 22, P)));
    out.push(D(top([[cx, y]], CARD_TOP + 6), { size: 0.5, tone: "hi" }));
  }
  return count(out);
}

// the weight rack: one brass tooth per point, one notch per penalty point
export const TEETH = [];
function rack() {
  const out = [];
  const end = (x) => out.push(S(slab({ x, y: RACK.y - 0.6, w: 3.2, d: RACK.d + 1.2, r: 0.8 }, BED_TOP, RACK_TOP - BED_TOP + 2.4, P, 2, 0.3)));
  end(RACK.x - 3.2);
  out.push(S(slab(RACK, BED_TOP, RACK_TOP - BED_TOP, P, 2, 0.4)));
  const edges = [];
  for (let i = 1; i < WEIGHTS.length; i++) edges.push(k.lineOnTop([ROW_FROM + PITCH * i, RACK.y], [ROW_FROM + PITCH * i, RACK.y + RACK.d], RACK_TOP, P));
  out.push(L(edges.join(""), { tone: "faint" }));
  out.push(D(top([[RACK.x + 2.2, RACK.y + RACK.d / 2], [RACK.x + RACK.w - 2.2, RACK.y + RACK.d / 2]], RACK_TOP), { size: 0.45 }));
  end(RACK.x + RACK.w);
  const notches = [];
  WEIGHTS.forEach((w, i) => {
    const n = Math.abs(w);
    const span = n * TOOTH_GAP - (TOOTH_GAP - TOOTH_W);
    for (let j = 0; j < n; j++) {
      const plan = { x: ROW_X[i] - span / 2 + j * TOOTH_GAP, y: RACK.y + 1.8, w: TOOTH_W, d: RACK.d - 3.6, r: 0.5 };
      if (w > 0) {
        out.push(S(slab(plan, RACK_TOP, TOOTH_H, P, 2, 0.3), { tone: "hi", crease: "lo" }));
        TEETH.push(plan);
      } else notches.push(plan);
    }
  });
  // a notch is a pocket cut into the rack: its floor, the two far walls you see into, its rim
  const deep = 1.3;
  notches.forEach(({ x, y, w, d }, index) => {
    const z = RACK_TOP;
    const floor = k.pathOf([at([x, y, z]), at([x + w, y, z]), at([x + w, y + d, z]), at([x, y + d, z])], true);
    const back = k.pathOf([at([x, y, z]), at([x + w, y, z]), at([x + w, y, z - deep]), at([x, y, z - deep])], true);
    const left = k.pathOf([at([x, y, z]), at([x, y + d, z]), at([x, y + d, z - deep]), at([x, y, z - deep])], true);
    // the inside is clipped to the opening, so no wall shows past the rim
    out.push({ k: "clip", id: `notch-${index}`, d: floor, items: [H(floor, "rb-notch"), H(back, "rb-wall-back"), H(left, "rb-wall-left")] });
    out.push(L(floor, { tone: "mid" }));
  });
  return count(out);
}

// a punched hole per row, shown by the live code
function holes() {
  return ROW_X.map((cx) => {
    const d = k.ring(cx, HOLE_Y, HOLE_R, CARD_TOP, P, 28);
    return [H(d, "rb-hole"), L(d, { tone: "mid" })];
  });
}

// -------------------------------------------------------------- the carriage
// built at x = 0: the saddle on the rails and the pawl box on the shaft
function carriageBack() {
  const out = [];
  out.push(H(k.haloOf(k.insetPlan(SADDLE, 2), SADDLE_Z, 0.1, P), "iso-halo rb-soft"));
  const pawl = { x: -5, y: SHAFT.y - 2, w: 10, d: SADDLE.y - SHAFT.y + 2, r: 1.2 };
  out.push(S(slab(pawl, SHAFT_TOP, 7, P, 3, 0.4)));
  out.push(L(k.planOutline(k.insetPlan(pawl, 1.6), SHAFT_TOP + 7, P, 3), { tone: "faint" }));
  out.push(D(top([[pawl.x + 2.4, pawl.y + 2.4], [pawl.x + pawl.w - 2.4, pawl.y + 2.4]], SHAFT_TOP + 7), { size: 0.4 }));
  const blocks = [];
  for (const rail of RAILS) for (const x of [SADDLE.x + 1, SADDLE.x + SADDLE.w - 9]) blocks.push({ x, y: rail.y - 1.2, w: 8, d: rail.d + 2.4, r: 1 });
  for (const plan of blocks.sort((a, b) => k.depthOf([a.x, a.y, 0], P) - k.depthOf([b.x, b.y, 0], P))) out.push(S(slab(plan, RAIL_H, SADDLE_Z - RAIL_H, P, 2, 0.3), { tone: "lo" }));
  out.push(S(slab(SADDLE, SADDLE_Z, SADDLE_TOP - SADDLE_Z, P, 4, 0.6), { inner: [L(k.sideSeam(SADDLE, SADDLE_Z + 1.6, P, 4), { tone: "faint" })] }));
  out.push(D(top(k.corners(SADDLE, 2.8), SADDLE_TOP), { size: 0.45 }));
  return count(out);
}

// column, arm, punch head and feeler, drawn over the card
function carriageFront() {
  const out = [];
  out.push(S(slab(COLUMN, SADDLE_TOP, ARM_Z - SADDLE_TOP, P, 3, 0.5), { inner: [L(k.sideSeam(COLUMN, SADDLE_TOP + 3, P, 3), { tone: "faint" })] }));
  // clamp knob on the saddle
  out.push(S(cyl(6.2, SADDLE.y + SADDLE.d - 3.2, 2.1, SADDLE_TOP, 1, P, 18), { tone: "lo" }));
  out.push(S(cyl(6.2, SADDLE.y + SADDLE.d - 3.2, 1.7, SADDLE_TOP + 1, 3.4, P, 18), { crease: "lo" }));
  out.push(L(k.knurl(6.2, SADDLE.y + SADDLE.d - 3.2, 1.7, SADDLE_TOP + 1, SADDLE_TOP + 4.4, 16, P)));
  // index pointer over the ruler
  const pointer = { x: -1.8, y: SADDLE.y + SADDLE.d - 1.5, w: 3.6, d: CARD.y - 3.2 - SADDLE.y - SADDLE.d + 1.5, r: 0.3 };
  out.push(S(slab(pointer, SADDLE_TOP, 0.8, P, 2), { crease: "none" }));
  out.push(L(k.lineOnTop([0, pointer.y + 1.5], [0, pointer.y + pointer.d], SADDLE_TOP + 0.8, P), { tone: "hi", free: "end" }));
  // a gusset under the arm
  out.push(S(slab({ x: -4, y: COLUMN.y + COLUMN.d, w: 8, d: 5, r: 0.8 }, ARM_Z - 7, 7, P, 2, 0.3)));
  return count(out);
}

// the pin, built with its tip at PIN_REST and moved down by the live code
function pin() {
  return count([S(cyl(0, HOLE_Y, PIN_R, PIN_REST, PIN_LEN, P, 18), { tone: "hi", crease: "none" }), L(k.ring(0, HOLE_Y, PIN_R * 0.55, PIN_REST, P, 12), { tone: "lo" })]);
}

function head() {
  const out = [];
  out.push(S(cyl(0, HOLE_Y, 3.2, COLLAR_Z, 3, P, 22), { crease: "lo" }));
  out.push(S(cyl(0, HOLE_Y, HOUSING_R, HOUSING_Z, ARM_Z - HOUSING_Z, P, 32, 0.4), { inner: [L(k.sideArc(0, HOLE_Y, HOUSING_R, HOUSING_Z + 4, P, 20), { tone: "faint" })] }));
  out.push(L(k.knurl(0, HOLE_Y, HOUSING_R, ARM_Z - 4, ARM_Z, 34, P, 0.3), { tone: "faint" }));
  return count(out);
}

function arm() {
  const out = [];
  out.push(S(slab(ARM, ARM_Z, ARM_TOP - ARM_Z, P, 3, 0.6), { inner: [L(k.sideSeam(ARM, ARM_Z + 2, P, 3), { tone: "faint" })] }));
  out.push(D(top([[-2.4, ARM.y + 13], [2.4, ARM.y + 13], [-2.4, HOLE_Y - 8.4], [2.4, HOLE_Y - 8.4]], ARM_TOP), { size: 0.45 }));
  // a knurled handle at the arm's back end, to run the carriage by hand
  out.push(S(cyl(0, ARM.y + 6, 2, ARM_TOP, 1.6, P, 18), { tone: "lo" }));
  out.push(S(cyl(0, ARM.y + 6, 3, ARM_TOP + 1.6, 4, P, 24, 0.3), { crease: "lo" }));
  out.push(L(k.knurl(0, ARM.y + 6, 3, ARM_TOP + 1.6, ARM_TOP + 5.6, 24, P, 0.25)));
  // the punch's actuator cap on top of the arm, over the pin
  out.push(S(cyl(0, HOLE_Y, 4.4, ARM_TOP, 2, P, 28), { tone: "lo" }));
  out.push(S(cyl(0, HOLE_Y, 3.4, ARM_TOP + 2, 4.4, P, 28, 0.4), { crease: "lo" }));
  out.push(L(k.knurl(0, HOLE_Y, 3.4, ARM_TOP + 2, ARM_TOP + 6.4, 26, P)));
  out.push(L(k.ring(0, HOLE_Y, 1.4, ARM_TOP + 6.4, P, 14), { tone: "mid" }));
  return count(out);
}

// ------------------------------------------------------------------- the dial
function dial() {
  const out = [];
  const [x, y] = DIAL;
  out.push(S(cyl(x, y, 6, GEARBOX_H, 2, P, 28), { tone: "lo" }));
  out.push(S(cyl(x, y, 3.6, GEARBOX_H + 2, DIAL_Z - GEARBOX_H - 6, P, 22), { crease: "none" }));
  out.push(L(k.sideArc(x, y, 3.6, GEARBOX_H + 8, P, 14), { tone: "faint" }));
  out.push(S(cyl(x, y, 5.4, DIAL_Z - 4, 4, P, 28), { crease: "lo" }));
  out.push(S(cyl(x, y, DIAL_R, DIAL_Z, DIAL_H, P, 72, 0.8), { tone: "hi", crease: "lo", inner: [L(k.sideArc(x, y, DIAL_R, DIAL_TOP - 3.4, P, 44), { tone: "faint" })] }));
  out.push(L(k.knurl(x, y, DIAL_R, DIAL_TOP - 3.4, DIAL_TOP, 96, P, 0.3)));
  out.push(L(k.ring(x, y, DIAL_R - 2.2, DIAL_TOP, P, 72)));
  const ticks = k.radialTicks(x, y, DIAL_R - 2.2, 40, 5, DIAL_TOP, [1.3, 2.9], P, DIAL_FROM, DIAL_SPAN);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
  // the zero and full scale marks, longer and in hi
  const mark = (a, len) => {
    const sx = Math.sin(a);
    const sy = -Math.cos(a);
    const r = DIAL_R - 2.2;
    return k.lineOnTop([x + sx * (r - len), y + sy * (r - len)], [x + sx * r, y + sy * r], DIAL_TOP, P);
  };
  out.push(L(mark(DIAL_FROM, 3.8) + mark(DIAL_FROM + DIAL_SPAN, 3.8), { tone: "hi" }));
  // crown and lug on the side away from the arm
  out.push(S(slab({ x: x + DIAL_R - 0.2, y: y - 2.4, w: 4.2, d: 4.8, r: 1.2 }, DIAL_Z + 1.6, 5, P, 3)));
  out.push(S(slab({ x: x + DIAL_R + 3.6, y: y - 3.4, w: 2.8, d: 6.8, r: 1.3 }, DIAL_Z + 0.8, 6.6, P, 3, 0.3)));
  // the one engraved word in the drawing
  out.push({ k: "t", transform: k.topMatrix([x, y + 8.6], DIAL_TOP, P, "x"), text: "score", size: 2.5 });
  return count(out);
}

function hub() {
  const [x, y] = DIAL;
  return [L(k.ring(x, y, 1.8, DIAL_TOP + 0.2, P, 16), { tone: "mid" }), D(top([[x, y]], DIAL_TOP + 0.2), { size: 0.7, tone: "hi" })];
}

// the clip on the pin: a band from the front arc of the collar's bottom rim down to the
// front arc of the hole under the pin, in carriage coordinates (built at x = 0). Above the
// band the collar hides the pin, below it the card does.
function frontArc(r, z) {
  const ring = k.circleRing(0, HOLE_Y, r, 64).map(([px, py]) => at([px, py, z]));
  let left = 0;
  let right = 0;
  ring.forEach((p, i) => {
    if (p[0] < ring[left][0]) left = i;
    if (p[0] > ring[right][0]) right = i;
  });
  const n = ring.length;
  const walk = (step) => {
    const out = [];
    for (let i = left; ; i = (i + step + n) % n) {
      out.push(ring[i]);
      if (i === right) break;
    }
    return out;
  };
  const a = walk(1);
  const b = walk(-1);
  const mean = (list) => list.reduce((sum, p) => sum + p[1], 0) / list.length;
  return mean(a) > mean(b) ? a : b;
}
export const COLLAR_Z = HOUSING_Z - 3;
function pinClip() {
  const upper = frontArc(3.2, COLLAR_Z);
  const lower = frontArc(HOLE_R - 0.1, CARD_TOP).reverse();
  return k.pathOf([...upper, ...lower], true);
}

export const SCENE = {
  base: base(),
  frame: frame(),
  shaft: shaft(),
  frame2: frame2(),
  carriageBack: carriageBack(),
  bed: bed(),
  card: card(),
  rack: rack(),
  holes: holes(),
  carriageFront: carriageFront(),
  pin: pin(),
  head: head(),
  arm: arm(),
  dial: dial(),
  hub: hub(),
  pinClip: pinClip(),
};

// holes and the needle are live; count the needle and the pin's clip as parts too
export const PARTS = parts + 1;
