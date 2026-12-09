// Fig 2, a cascade drawn as a two station sorter. Static paths are built once; the live code rebuilds what changes shape.
import * as k from "../kit/iso-kit.mjs";

export const WIDTH = 600;
export const HEIGHT = 340;
export const AZIMUTH = 54;

// base plate, z up from its top face
export const BASE = { x: -170, y: -52, w: 274, d: 124, r: 9 };
export const BASE_H = 10;
export const FOOT_H = 5;

// the track bed, two guide rails and the floor the tokens slide on
export const BED = { x: -164, y: -9, w: 228, d: 18, r: 2 };
export const FLOOR = 4;
export const RAIL_TOP = 7;
export const TRACK_END = BED.x + BED.w;

// a token is one criterion
export const TOKEN_R = 5.6;
export const TOKEN_H = 2.6;

// the magazine the tokens stack in, and the feed that pushes the bottom one out
export const MAG = -128;
export const FEED_FACE = -150;
export const PLATE_REST = MAG - TOKEN_R - 0.6;
export const FEED_STROKE = 13.6;

// two stations, each a gauge on a bridge, and a gate after each
export const S1 = { x: -86, post: 15, postR: 2.2, collarR: 3.4, top: 38, bar: 6, puckR: 12, puckH: 7, sleeveR: 2, sleeve: 8, rodR: 0.8, tipR: 1.8, tipH: 1.2, rest: 9, housing: 0 };
export const S2 = { x: 14, post: 18, postR: 2.8, collarR: 4.2, top: 48, bar: 8, puckR: 17, puckH: 8, sleeveR: 2.6, sleeve: 10, rodR: 1, tipR: 2.4, tipH: 1.4, rest: 10, housing: 6 };
for (const station of [S1, S2]) {
  station.gauge = station.top + station.bar + station.housing;
  station.face = station.gauge + station.puckH;
  station.drop = station.rest - (FLOOR + TOKEN_H + 0.2);
}

export const G1 = -50;
export const G2 = 40;
export const GAP = 8;
// a gate: actuator behind the track, a carriage on two guide rails, a rod between them
export const ACT = { y: -44, d: 12, h: 12, face: -32 };
export const CAR = { y: -20, d: 12, z0: FLOOR, z1: 8.5 };
export const STROKE = 17.4;
export const LANE = 15;

// trays, one per stage: a lane at the back and three rows of four seats
export const TRAY_COLS = [-10, 4, 18, 32];
export const TRAY_ROWS = [55, 41, 27];
export const trayOf = (gate) => ({ x: gate - 18, y: 9, w: 58, d: 53, r: 3 });
export const slotOf = (gate, slot) => [gate + TRAY_COLS[slot % 4], TRAY_ROWS[Math.floor(slot / 4)]];

// the threshold slide on the front of the plate, 0.50 at the left end and 1.00 at the right
export const RULE_FROM = -146;
export const RULE_TO = -80;
export const riderX = (threshold) => RULE_FROM + ((threshold - 0.5) / 0.5) * (RULE_TO - RULE_FROM);
export const thresholdAtX = (x) => 0.5 + ((x - RULE_FROM) / (RULE_TO - RULE_FROM)) * 0.5;
const SLIDE = { x: -156, y: 30, w: 86, d: 6, r: 1 };

// the dial: confidence 0.5 to 1 over 240 degrees, centred on the side away from the viewer
const RAD = Math.PI / 180;
const DIAL_MID = (AZIMUTH - 90) * RAD;
const DIAL_SPAN = 240 * RAD;
export const angleOf = (confidence) => DIAL_MID + ((confidence - 0.75) / 0.5) * DIAL_SPAN;
export const NEEDLE_REST = 0.5;

export const P = k.fitProjection(
  [
    ...k.boxCorners(BASE, -BASE_H - FOOT_H, 0),
    [S2.x, -S2.puckR, S2.face + 1],
    [S2.x, S2.puckR, S2.face + 1],
    [MAG, 0, 48],
  ],
  WIDTH,
  HEIGHT,
  { pad: 28, azimuth: AZIMUTH },
);

const at = (point) => k.iso(point, P);
const S = (paths, style) => k.solidSvg(paths, style);
const L = (d, style) => k.lineSvg(d, style);
const D = (points, style) => k.dotsSvg(points, style);
const slab = (plan, z, h, steps = 3, bevel = 0) => k.slabOf(plan, z, h, P, steps, bevel);
const cyl = (x, y, r, z, h, steps = 28, bevel = 0) => k.cylinder(x, y, r, z, h, P, steps, bevel);
const byDepth = (points) => [...points].sort((a, b) => k.depthOf([a[0], a[1], 0], P) - k.depthOf([b[0], b[1], 0], P));
export const move = (dx, dy, dz) => k.translateAlong(P, [dx, dy, dz]);
export const depthAt = (x, y, z) => k.depthOf([x, y, z], P);

// a solid whose paths the live code rewrites: every shade path is always there
export function liveSolid(paths, part, { tone = "mid", crease = "faint", lit = false } = {}) {
  const shades = [0, 1, 2, 3].map((shade) => `<path class="iso-shade" data-shade="${shade}" d="${paths.shades[shade] || ""}"/>`).join("");
  return `<g class="iso-solid" data-part="${part}"${lit ? " data-lit" : ""}><path class="iso-fill" d="${paths.fill}"/>${shades}<path class="iso-top" d="${paths.top}"/><path class="iso-line iso-crease" data-tone="${crease}" d="${paths.crease || ""}"/><path class="iso-line iso-edge" data-tone="${tone}" d="${paths.outline}"/></g>`;
}

// ---------- base ----------
function base() {
  const out = [`<path class="iso-halo" d="${k.haloOf(BASE, -BASE_H - FOOT_H, BASE_H, P)}"/>`];
  for (const [x, y] of byDepth(k.corners(BASE, 24))) {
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

function tray(gate) {
  const plan = trayOf(gate);
  const out = [];
  out.push(S(slab(plan, 0, FLOOR, 6, 0.8), { tone: "mid", inner: L(k.sideSeam(plan, 1.4, P, 6), { tone: "faint" }) }));
  out.push(L(k.planOutline({ x: plan.x + 3, y: plan.y + 1.2, w: plan.w - 6, d: LANE + TOKEN_R + 1 - plan.y - 1.2, r: 2 }, FLOOR, P, 4), { tone: "faint" }));
  const seats = [];
  for (let slot = 0; slot < 12; slot++) {
    const [x, y] = slotOf(gate, slot);
    seats.push(k.ring(x, y, TOKEN_R + 0.7, FLOOR, P, 36));
  }
  out.push(L(seats.join(""), { tone: "lo" }));
  const screws = [
    [plan.x + 3.4, plan.y + plan.d - 3.4],
    [plan.x + plan.w - 3.4, plan.y + plan.d - 3.4],
    [plan.x + plan.w - 3.4, plan.y + 3.4],
  ];
  out.push(D(screws.map(([x, y]) => at([x, y, FLOOR])), { size: 0.5 }));
  return out.join("");
}

// ---------- gates, behind the track ----------
function actuator(gate) {
  const body = { x: gate - 6.5, y: ACT.y, w: 13, d: ACT.d, r: 2 };
  const foot = { x: gate - 9, y: ACT.y - 1, w: 18, d: ACT.d + 2, r: 1.5 };
  const out = [];
  out.push(S(slab(foot, 0, 1.6, 3, 0.4), { tone: "lo" }));
  out.push(D([at([foot.x + 1.6, foot.y + foot.d - 1.6, 1.6]), at([foot.x + foot.w - 1.6, foot.y + foot.d - 1.6, 1.6]), at([foot.x + foot.w - 1.6, foot.y + 1.6, 1.6])], { size: 0.45 }));
  out.push(S(slab(body, 1.6, ACT.h - 1.6, 4, 0.6), { tone: "mid", inner: L(k.sideSeam(body, 7.4, P, 4), { tone: "faint" }) }));
  out.push(L(k.planOutline(k.insetPlan(body, 2.4), ACT.h, P, 3), { tone: "faint" }));
  out.push(D([at([gate - 4, ACT.y + 2.8, ACT.h]), at([gate + 4, ACT.y + 2.8, ACT.h]), at([gate - 4, ACT.y + ACT.d - 2.8, ACT.h]), at([gate + 4, ACT.y + ACT.d - 2.8, ACT.h])], { size: 0.45 }));
  // a port boss on top, where the air line would land
  out.push(S(cyl(gate, ACT.y + ACT.d / 2, 1.8, ACT.h, 1.4, 20), { tone: "mid" }));
  out.push(L(k.ring(gate, ACT.y + ACT.d / 2, 0.8, ACT.h + 1.4, P, 14), { tone: "lo" }));
  // the gland the rod leaves through
  out.push(S(slab({ x: gate - 2.6, y: ACT.face - 0.01, w: 5.2, d: 1.4, r: 0.6 }, 3.6, 4.4, 2), { tone: "mid" }));
  return out.join("");
}

function guides(gate) {
  const out = [];
  for (const x of [gate - 6, gate + 4]) {
    out.push(S(slab({ x, y: ACT.face + 1.4, w: 2, d: -9 - ACT.face - 1.4 - 0.6, r: 0.4 }, 0, FLOOR, 2), { tone: "mid", crease: "faint" }));
    out.push(D([at([x + 1, ACT.face + 3.6, FLOOR]), at([x + 1, -12, FLOOR])], { size: 0.4 }));
  }
  return out.join("");
}

const GLAND = ACT.face + 1.4;
export const ROD_RISE = [5.4, 7.0];
export const rodOf = (gate, stroke) => slab({ x: gate - 0.9, y: GLAND, w: 1.8, d: CAR.y + stroke - GLAND, r: 0.6 }, ROD_RISE[0], ROD_RISE[1] - ROD_RISE[0], 2);

function carriage(gate) {
  const plan = { x: gate - 7, y: CAR.y, w: 14, d: CAR.d, r: 1.4 };
  const out = [];
  out.push(S(slab(plan, CAR.z0, CAR.z1 - CAR.z0, 3, 0.5), { tone: "mid", crease: "faint" }));
  out.push(L(k.lineOnTop([plan.x, plan.y + 4], [plan.x + plan.w, plan.y + 4], CAR.z1, P), { tone: "faint" }));
  out.push(D([at([gate - 4.4, plan.y + 2.4, CAR.z1]), at([gate + 4.4, plan.y + 2.4, CAR.z1])], { size: 0.45 }));
  // the pusher pad on the front face
  out.push(S(slab({ x: gate - 6.2, y: plan.y + plan.d - 0.01, w: 12.4, d: 0.9, r: 0.3 }, CAR.z0 + 0.4, CAR.z1 - CAR.z0 - 1, 2), { tone: "hi", crease: "lo" }));
  return out.join("");
}

// ---------- the track ----------
function bed() {
  const out = [];
  out.push(S(slab(BED, 0, FLOOR, 3, 0.6), { tone: "mid", inner: L(k.sideSeam(BED, 1.6, P, 3), { tone: "faint" }) }));
  return out.join("");
}

const railRuns = () => {
  const runs = [];
  let from = FEED_FACE;
  for (const gate of [G1, G2]) {
    runs.push([from, gate - GAP]);
    from = gate + GAP;
  }
  runs.push([from, TRACK_END]);
  return runs;
};

function rail(y0) {
  const out = [];
  for (const [from, to] of railRuns()) {
    const plan = { x: from, y: y0, w: to - from, d: 2.5, r: 0.5 };
    out.push(S(slab(plan, FLOOR, RAIL_TOP - FLOOR, 2, 0.4), { tone: "mid" }));
    const length = to - from;
    const screws = [from + 3, to - 3];
    if (length > 40) screws.splice(1, 0, (from + to) / 2);
    out.push(D(screws.map((x) => at([x, y0 + 1.25, RAIL_TOP])), { size: 0.42 }));
  }
  return out.join("");
}

function endStop() {
  const plan = { x: TRACK_END - 5, y: -6.5, w: 5, d: 13, r: 0.8 };
  return S(slab(plan, FLOOR, 7, 2, 0.4), { tone: "mid" }) + D([at([TRACK_END - 2.5, -3, FLOOR + 7]), at([TRACK_END - 2.5, 3, FLOOR + 7])], { size: 0.45 });
}

// ---------- feed and magazine ----------
function feedHousing() {
  const plan = { x: BED.x + 2, y: -9, w: FEED_FACE - BED.x - 2, d: 18, r: 1.5 };
  const out = [];
  out.push(S(slab(plan, FLOOR, 10, 3, 0.6), { tone: "mid", inner: L(k.sideSeam(plan, FLOOR + 5, P, 3), { tone: "faint" }) }));
  out.push(D([at([plan.x + 3, -5.5, FLOOR + 10]), at([plan.x + 3, 5.5, FLOOR + 10]), at([plan.x + plan.w - 3, -5.5, FLOOR + 10]), at([plan.x + plan.w - 3, 5.5, FLOOR + 10])], { size: 0.45 }));
  out.push(S(cyl(plan.x + plan.w / 2, 0, 2.2, FLOOR + 10, 1.4, 20), { tone: "mid" }));
  out.push(L(k.ring(plan.x + plan.w / 2, 0, 1, FLOOR + 11.4, P, 14), { tone: "lo" }));
  return out.join("");
}

export const FEED_ROD = [4.7, 5.9];
export const feedRodOf = (stroke) => slab({ x: FEED_FACE, y: -1, w: PLATE_REST - 3 + stroke - FEED_FACE, d: 2, r: 0.5 }, FEED_ROD[0], FEED_ROD[1] - FEED_ROD[0], 2);

function feedPlate() {
  const plan = { x: PLATE_REST - 3, y: -6, w: 3, d: 12, r: 0.6 };
  return S(slab(plan, FLOOR + 0.2, 2.2, 2, 0.3), { tone: "mid" });
}

const MAG_TOP = 44;
const MAG_POST_R = 1.1;
const HANG = [MAG - 7.6, 0];

function magazineBack() {
  const out = [];
  out.push(S(cyl(MAG, -7.75, MAG_POST_R, RAIL_TOP, MAG_TOP - RAIL_TOP, 16), { tone: "mid", crease: "none" }));
  return out.join("");
}

function magazineHang() {
  const bottom = FLOOR + TOKEN_H + 0.3;
  return S(cyl(HANG[0], HANG[1], MAG_POST_R, bottom, MAG_TOP - bottom, 16), { tone: "mid", crease: "none" });
}

function magazineFront() {
  return S(cyl(MAG, 7.75, MAG_POST_R, RAIL_TOP, MAG_TOP - RAIL_TOP, 16), { tone: "mid", crease: "none" }) + L(k.sideArc(MAG, 7.75, MAG_POST_R, 26, P, 10), { tone: "faint" });
}

function magazineCap() {
  const plan = { x: MAG - 10.2, y: -10.6, w: 13.4, d: 21.2, r: 2.4 };
  const out = [];
  out.push(S(slab(plan, MAG_TOP, 3.2, 4, 0.5), { tone: "mid" }));
  out.push(D([at([MAG, -7.75, MAG_TOP + 3.2]), at([MAG, 7.75, MAG_TOP + 3.2]), at([HANG[0], 0, MAG_TOP + 3.2])], { size: 0.5 }));
  out.push(L(k.ring(MAG - 2.4, 0, 2.6, MAG_TOP + 3.2, P, 24), { tone: "faint" }));
  return out.join("");
}

// ---------- stations ----------
function postAt(station, y) {
  const { x, postR, collarR, top } = station;
  const out = [];
  out.push(S(cyl(x, y, collarR, 0, 2.6, 28, 0.4), { tone: "mid" }));
  out.push(D([at([x, y + collarR - 0.9, 2.6])], { size: 0.4 }));
  out.push(S(cyl(x, y, postR, 2.6, top - 2.6, 24), { tone: "mid", crease: "none", inner: L(k.sideArc(x, y, postR, top * 0.42, P, 12) + k.sideArc(x, y, postR, top * 0.72, P, 12), { tone: "faint" }) }));
  return out.join("");
}

function plungerSleeve(station) {
  const { x, sleeveR, sleeve, top } = station;
  const out = [];
  out.push(S(cyl(x, 0, sleeveR, top - sleeve, sleeve, 22), { tone: "mid", crease: "none", inner: L(k.sideArc(x, 0, sleeveR, top - sleeve + 2, P, 12), { tone: "faint" }) }));
  // lock screw on the near side of the sleeve
  const z = top - sleeve / 2;
  out.push(S(slab({ x: x - 0.9, y: sleeveR - 0.3, w: 1.8, d: 2, r: 0.4 }, z - 0.9, 1.8, 2), { tone: "mid", crease: "none" }));
  out.push(S(cyl(x, sleeveR + 2.6, 1.3, z - 1.5, 3, 16), { tone: "mid" }));
  out.push(L(k.knurl(x, sleeveR + 2.6, 1.3, z - 1.5, z + 1.5, 12, P, 0.3), { tone: "lo" }));
  return out.join("");
}

// the plunger, built at rest and moved down by `drop` while it reads a token
function plunger(station) {
  const { x, rodR, tipR, tipH, rest, top, sleeve } = station;
  const out = [];
  out.push(S(cyl(x, 0, rodR, rest + tipH, top - sleeve / 2 - rest - tipH, 14), { tone: "hi", crease: "none" }));
  out.push(S(cyl(x, 0, tipR, rest, tipH, 20, 0.3), { tone: "hi", crease: "lo" }));
  return out.join("");
}

function bridge(station) {
  const { x, post, top, bar, housing, puckR, puckH, gauge, face } = station;
  const out = [];
  const plan = { x: x - 5, y: -post - 4.6, w: 10, d: post * 2 + 9.2, r: 1.8 };
  if (station === S2) {
    plan.x = x - 6.5;
    plan.w = 13;
  }
  out.push(S(slab(plan, top, bar, 3, 0.6), { tone: "mid", inner: L(k.sideSeam(plan, top + bar / 2, P, 3), { tone: "faint" }) }));
  out.push(D([at([x, -post, top + bar]), at([x, post, top + bar])], { size: 0.55 }));
  out.push(L(k.ring(x, -post, 1.4, top + bar, P, 14) + k.ring(x, post, 1.4, top + bar, P, 14), { tone: "lo" }));
  if (housing) {
    const body = { x: x - 9, y: -11, w: 18, d: 22, r: 2.4 };
    out.push(S(slab(body, top + bar, housing, 4, 0.6), { tone: "mid" }));
    out.push(L(k.planOutline(k.insetPlan(body, 1.8), top + bar + housing, P, 3), { tone: "faint" }));
    out.push(D(k.corners(body, 3).map(([px, py]) => at([px, py, top + bar + housing])), { size: 0.45 }));
  }
  // the gauge puck: knurled bezel band, bezel ring, scale and a crown on the +x side
  out.push(S(cyl(x, 0, puckR + 0.8, gauge, 1.6, 56, 0.3), { tone: "mid" }));
  out.push(S(cyl(x, 0, puckR, gauge + 1.6, puckH - 1.6, 56, 0.8), { tone: "hi", crease: "lo" }));
  const band = face - puckH * 0.45;
  out.push(L(k.knurl(x, 0, puckR, band, face, Math.round(puckR * 6), P, 0.3), { tone: "lo" }));
  out.push(L(k.sideArc(x, 0, puckR, band, P, 48), { tone: "faint" }));
  const ringR = puckR - 2.2;
  out.push(L(k.ring(x, 0, ringR, face, P, 72), { tone: "lo" }));
  const lengths = puckR > 14 ? [1.2, 2.6] : [0.9, 1.9];
  const ticks = k.radialTicks(x, 0, ringR, 50, 10, face, lengths, P, angleOf(0.5), DIAL_SPAN);
  out.push(L(ticks.minor, { tone: "lo" }), L(ticks.major, { tone: "mid" }));
  // the crown sits on the side away from the scale gap
  out.push(S(slab({ x: x + puckR - 0.6, y: -2, w: 4, d: 4, r: 1 }, gauge + 2.4, 4, 2), { tone: "mid" }));
  out.push(S(slab({ x: x + puckR + 3, y: -2.8, w: 2.4, d: 5.6, r: 1 }, gauge + 1.6, 5.6, 2), { tone: "mid" }));
  out.push(L(k.ring(x, 0, 1.5, face, P, 16), { tone: "mid" }));
  return out.join("");
}

// ---------- the threshold slide ----------
function slide() {
  const out = [];
  out.push(S(slab(SLIDE, 0, 3, 2, 0.4), { tone: "mid" }));
  for (const x of [SLIDE.x - 4, SLIDE.x + SLIDE.w]) {
    out.push(S(slab({ x, y: SLIDE.y - 2, w: 4, d: SLIDE.d + 4, r: 0.8 }, 0, 5.4, 2, 0.4), { tone: "mid" }));
    out.push(D([at([x + 2, SLIDE.y + SLIDE.d / 2, 5.4])], { size: 0.45 }));
  }
  const strip = { x: SLIDE.x, y: SLIDE.y + SLIDE.d + 1.6, w: SLIDE.w, d: 7, r: 1 };
  out.push(S(slab(strip, 0, 0.6, 3), { tone: "lo", crease: "none" }));
  const minor = [];
  const major = [];
  for (let step = 0; step <= 10; step++) {
    const x = RULE_FROM + (step / 10) * (RULE_TO - RULE_FROM);
    const big = step % 5 === 0;
    (big ? major : minor).push(k.lineOnTop([x, strip.y + 0.8], [x, strip.y + 0.8 + (big ? 3.8 : 2.2)], 0.6, P));
  }
  out.push(L(minor.join(""), { tone: "lo" }), L(major.join(""), { tone: "mid" }));
  out.push(D([at([strip.x + 2, strip.y + 3.5, 0.6]), at([strip.x + strip.w - 2, strip.y + 3.5, 0.6])], { size: 0.45 }));
  out.push(k.faceTextSvg(k.topMatrix([strip.x + 3.6, strip.y + 5.6], 0.6, P, "x"), "τ", { size: 3.2, tone: "mid" }));
  return out.join("");
}

// the rider, built at x = 0 and moved along the slide
function rider() {
  const out = [];
  const y0 = SLIDE.y - 3;
  out.push(S(slab({ x: -5, y: y0, w: 10, d: SLIDE.d + 6, r: 1.4 }, 1, 5.6, 3, 0.5), { tone: "hi", crease: "lo", inner: L(k.sideSeam({ x: -5, y: y0, w: 10, d: SLIDE.d + 6, r: 1.4 }, 3, P, 3), { tone: "faint" }) }));
  out.push(D([at([-3.2, y0 + 1.8, 6.6]), at([3.2, y0 + 1.8, 6.6])], { size: 0.42 }));
  const tongue = { x: -1.3, y: y0 + SLIDE.d + 6 - 0.01, w: 2.6, d: 5.6, r: 0.6 };
  out.push(S(slab(tongue, 1, 0.8, 2), { tone: "hi", crease: "lo" }));
  out.push(L(k.lineOnTop([0, tongue.y], [0, tongue.y + tongue.d], 1.8, P), { tone: "hi" }));
  out.push(S(cyl(0, SLIDE.y + 2.4, 2.8, 6.6, 3.4, 24), { tone: "mid" }));
  out.push(L(k.knurl(0, SLIDE.y + 2.4, 2.8, 6.6, 10, 20, P, 0.3), { tone: "lo" }));
  out.push(D([at([0, SLIDE.y + 2.4, 10])], { size: 0.5, tone: "hi" }));
  return out.join("");
}

// a tally counter at the right of each tray, its two digits in a window on the front face
export const COUNTER = { dx: 44, y: 45, w: 12, d: 15, h: 11 };
function counter(gate, name) {
  const plan = { x: gate + COUNTER.dx, y: COUNTER.y, w: COUNTER.w, d: COUNTER.d, r: 1.6 };
  const face = plan.y + plan.d;
  const out = [];
  out.push(S(slab(plan, 0, COUNTER.h, 4, 0.6), { tone: "mid", inner: L(k.sideSeam(plan, 2.6, P, 4), { tone: "faint" }) }));
  out.push(L(k.planOutline(k.insetPlan(plan, 1.8), COUNTER.h, P, 3), { tone: "faint" }));
  out.push(D(k.corners(plan, 2.6).map(([x, y]) => at([x, y, COUNTER.h])), { size: 0.42 }));
  const cx = plan.x + plan.w / 2;
  out.push(S(cyl(cx, plan.y + 5.4, 2.1, COUNTER.h, 1.6, 20, 0.3), { tone: "hi", crease: "lo" }));
  const m = k.sideMatrix([plan.x, face], COUNTER.h, P, "left");
  const win = { u0: 2.2, u1: plan.w - 2.2, v0: 3, v1: 8.4 };
  const rect = (inset) => `M${win.u0 + inset} ${win.v0 + inset}H${win.u1 - inset}V${win.v1 - inset}H${win.u0 + inset}Z`;
  out.push(`<g transform="${m}"><path class="iso-solid-window" d="${rect(0)}"/><path class="iso-line" data-tone="lo" d="${rect(0)}"/><path class="iso-line" data-tone="faint" d="${rect(0.6)}"/><text data-part="${name}" class="iso-face-text cascade-count" data-tone="hi" x="${(win.u0 + win.u1) / 2}" y="${win.v1 - 1.3}" font-size="3.9" text-anchor="middle">00</text></g>`);
  return out.join("");
}

function labelPlate() {
  const plan = { x: -150, y: 54, w: 44, d: 13, r: 1.5 };
  const out = [];
  out.push(S(slab(plan, 0, 0.8, 4), { tone: "lo", crease: "none" }));
  out.push(L(k.planOutline(k.insetPlan(plan, 1.6), 0.8, P, 3), { tone: "faint" }));
  out.push(L(k.lineOnTop([plan.x + 5, plan.y + 4.4], [plan.x + 30, plan.y + 4.4], 0.8, P), { tone: "lo", free: true }));
  out.push(L(k.lineOnTop([plan.x + 5, plan.y + 6.8], [plan.x + 22, plan.y + 6.8], 0.8, P), { tone: "lo", free: true }));
  out.push(L(k.lineOnTop([plan.x + 5, plan.y + 9.2], [plan.x + 26, plan.y + 9.2], 0.8, P), { tone: "lo", free: true }));
  out.push(D([at([plan.x + plan.w - 4, plan.y + 4, 0.8]), at([plan.x + plan.w - 4, plan.y + plan.d - 4, 0.8])], { size: 0.45 }));
  return out.join("");
}

// ---------- the tokens ----------
// built at the origin on the floor and moved with translate
export function tokenSvg(index) {
  const solid = S(cyl(0, 0, TOKEN_R, FLOOR, TOKEN_H, 32, 0.5), { tone: "hi", crease: "lo" });
  const marks = L(k.ring(0, 0, TOKEN_R - 2, FLOOR + TOKEN_H, P, 28), { tone: "faint" }) + D([at([0, 0, FLOOR + TOKEN_H])], { size: 0.5, tone: "mid" });
  return `<g data-part="token" data-index="${index}">${solid}${marks}</g>`;
}

// ---------- the parts that change shape ----------
const tipOf = (station, confidence, length) => {
  const angle = angleOf(confidence);
  return [station.x + Math.sin(angle) * length, -Math.cos(angle) * length];
};

export function needleOf(station, confidence) {
  const angle = angleOf(confidence);
  const tail = 2.6;
  const reach = station.puckR - 3;
  return k.lineOnTop([station.x - Math.sin(angle) * tail, Math.cos(angle) * tail], tipOf(station, confidence, reach), station.face + 0.2, P);
}

export function setHandOf(threshold) {
  const station = S1;
  const inner = station.puckR - 6;
  const outer = station.puckR - 2.2;
  return k.lineOnTop(tipOf(station, threshold, inner), tipOf(station, threshold, outer), station.face + 0.1, P);
}

export const setHandDot = (threshold) => at([...tipOf(S1, threshold, S1.puckR - 6), S1.face + 0.1]);

// ---------- the drawing, in painter's order ----------
const dynamic = (paths, part, style) => liveSolid(paths, part, style);

export const ART = {
  back: [
    base(),
    tray(G1),
    tray(G2),
    actuator(G1),
    actuator(G2),
    guides(G1),
    guides(G2),
    postAt(S1, -S1.post),
    postAt(S2, -S2.post),
    bed(),
    rail(-9),
    feedHousing(),
    magazineBack(),
  ].join(""),
  rods: [dynamic(rodOf(G1, 0), "rod1"), dynamic(rodOf(G2, 0), "rod2"), dynamic(feedRodOf(0), "feedRod")].join(""),
  carriage1: carriage(G1),
  carriage2: carriage(G2),
  feedPlate: feedPlate(),
  hang: magazineHang(),
  plunger1: plunger(S1),
  plunger2: plunger(S2),
  sleeves: plungerSleeve(S1) + plungerSleeve(S2),
  front: [rail(6.5), endStop(), magazineFront(), postAt(S1, S1.post), postAt(S2, S2.post)].join(""),
  top: [bridge(S1), bridge(S2), magazineCap()].join(""),
  slide: slide() + labelPlate() + counter(G1, "count1") + counter(G2, "count2"),
  rider: rider(),
};

export const LABEL =
  "A two station sorter on a base plate. Tokens, one for each criterion of a response, stack in a magazine and are fed one at a time along a track. A small gauge on the first bridge reads each token's confidence, and when the needle reaches the set hand a gate pushes the token sideways into the first tray. Tokens it is not sure of roll on to a larger gauge on a second bridge, whose gate pushes every one it reads into the second tray. A slide on the front of the plate sets the threshold.";
