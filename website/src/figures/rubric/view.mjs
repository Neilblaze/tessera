// World layout and camera for Fig 1. World units are about 1 px, x and y on the floor,
// z up. The card's rows run along x, so the carriage travels left to right on screen.
import { boxCorners, coil, fitProjection, iso, lineOnTop, translateAlong } from "../kit/iso-kit.mjs";
import { WEIGHTS } from "./model.mjs";

export const WIDTH = 680;
export const HEIGHT = 340;
export const AZ = 56;

// base plate on feet
export const BASE = { x: -128, y: -86, w: 278, d: 136, r: 9 };
export const BASE_H = 9;
export const FOOT_H = 5;

// the bed the card lies on
export const BED = { x: -82, y: -42, w: 144, d: 86, r: 4 };
export const BED_TOP = 10;

// the rubric card, one row per criterion, 22 apart, row edges on multiples of 22
export const PITCH = 22;
export const ROW_FROM = -66;
export const ROW_X = WEIGHTS.map((_, i) => ROW_FROM + PITCH * i + PITCH / 2);
export const CARD = { x: -68, y: -34, w: 114, d: 60, r: 1.2 };
export const CARD_H = 0.8;
export const CARD_TOP = BED_TOP + CARD_H;
export const HOLE_Y = 8; // where the pin punches
export const HOLE_R = 2.3;
export const PIN_R = 1.5;

// the weight rack in front of the card: a tooth per point, a notch per penalty point
export const RACK = { x: -66, y: 30, w: 110, d: 9, r: 0.8 };
export const RACK_TOP = BED_TOP + 2;
export const TOOTH_H = 4;
export const TOOTH_W = 3.6;
export const TOOTH_GAP = 5.4;

// rails and the square drive shaft behind the bed
export const RAILS = [
  { x: -100, y: -61, w: 198, d: 5, r: 1 },
  { x: -100, y: -52, w: 198, d: 5, r: 1 },
];
export const RAIL_H = 4;
export const SHAFT = { x: -104, y: -74, w: 208, d: 4, r: 0.4 };
export const PILLOW = { x: -116, y: -80, w: 12, d: 16, r: 1.6 };
export const COIL_R = 3.7;
export const COIL_TURNS = 15;
export const SHAFT_Z = 5;
export const SHAFT_TOP = SHAFT_Z + 4;

// the carriage, built at x = 0 and moved along x
export const SADDLE = { x: -10, y: -66, w: 20, d: 22, r: 2 };
export const SADDLE_Z = RAIL_H + 3; // on four bearing blocks
export const SADDLE_TOP = SADDLE_Z + 4;
export const COLUMN = { x: -6, y: -62, w: 12, d: 12, r: 1.6 };
export const ARM = { x: -5, y: -63, w: 10, d: 78, r: 1.6 };
export const ARM_Z = 44;
export const ARM_TOP = ARM_Z + 6;
export const HOUSING_R = 5;
export const HOUSING_Z = 31;
export const PIN_LEN = 26;
export const PIN_REST = CARD_TOP + 6.5; // tip height with the pin up
export const PIN_STOP = CARD_TOP; // tip resting on an intact card
export const PIN_THROUGH = CARD_TOP - 4.2; // tip through the card, into the die

// where the carriage waits before and after a pass
export const HOME = ROW_X[0] - PITCH - 4;

// the gearbox and the score dial at the right end of the shaft
export const GEARBOX = { x: 108, y: -84, w: 26, d: 24, r: 2.5 };
export const GEARBOX_H = 18;
export const DIAL = [121, -72];
export const DIAL_R = 21;
export const DIAL_Z = 36;
export const DIAL_H = 8;
export const DIAL_TOP = DIAL_Z + DIAL_H;

export const P = fitProjection(
  [
    ...boxCorners(BASE, -BASE_H - FOOT_H, 0),
    [0, ARM.y, ARM_TOP + 6],
    [HOME, ARM.y, ARM_TOP + 6],
    [HOME, ARM.y + ARM.d, ARM_TOP + 6],
    [ARM.x, ARM.y + ARM.d, ARM_TOP + 6],
    [BASE.x + BASE.w, BASE.y + BASE.d, -BASE_H - FOOT_H],
    [DIAL[0] - DIAL_R, DIAL[1] - DIAL_R, DIAL_TOP],
    [DIAL[0] + DIAL_R, DIAL[1] + DIAL_R, DIAL_TOP],
    [DIAL[0] + DIAL_R, DIAL[1] - DIAL_R, DIAL_TOP],
  ],
  WIDTH,
  HEIGHT,
  { pad: 26, azimuth: AZ },
);

export const at = (point) => iso(point, P);

// carriage and pin moves, as screen translates
export const carriageAt = (x) => translateAlong(P, [x, 0, 0]);
export const pinAt = (tip) => translateAlong(P, [0, 0, tip - PIN_REST]);

// the return spring round the shaft, from the pillow block to the pawl box
export const coilAt = (x) => coil(PILLOW.x + PILLOW.w, x - 5, [SHAFT.y + SHAFT.d / 2, (SHAFT_Z + SHAFT_TOP) / 2], COIL_R, COIL_TURNS, "x", P, 14);

// the dial: 0 to 1 over 300 degrees, centred on screen up. Angle 0 points to -y and
// grows clockwise seen from above, as radialTicks has it.
const UP = ((AZ - 90) * Math.PI) / 180;
export const DIAL_SPAN = (300 * Math.PI) / 180;
export const DIAL_FROM = UP - DIAL_SPAN / 2;
export function needleAt(value) {
  const angle = DIAL_FROM + value * DIAL_SPAN;
  const [x, y] = DIAL;
  const sx = Math.sin(angle);
  const sy = -Math.cos(angle);
  return lineOnTop([x - sx * 4.2, y - sy * 4.2], [x + sx * (DIAL_R - 5.2), y + sy * (DIAL_R - 5.2)], DIAL_TOP + 0.2, P);
}
