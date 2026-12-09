// The cascade's rule, as tessera's Cascade applies it (src/tessera/graders/cascade.py).
// A criterion settles at the first stage whose confidence is at least that stage's
// threshold. The last stage answers whatever is left. Two stages here, a small judge
// and a large one, and one threshold for the small one, 0.75 by default.

// what the small judge said about each of a response's twelve criteria, as confidences
export const SMALL = [0.97, 0.62, 0.88, 0.91, 0.79, 0.55, 0.99, 0.84, 0.71, 0.93, 0.76, 0.86];
// what the large judge says about the same criteria, for the ones that reach it
export const LARGE = [0.98, 0.91, 0.95, 0.97, 0.93, 0.88, 0.99, 0.96, 0.94, 0.98, 0.92, 0.97];

export const COUNT = SMALL.length;
export const THRESHOLD = 0.75;
export const LOWEST = 0.5;
export const HIGHEST = 1;
export const STEP = 0.01;

const hundredth = (value) => Math.round(value * 100) / 100;

export const clampThreshold = (value) => hundredth(Math.min(HIGHEST, Math.max(LOWEST, value)));

// Cascade.sure for the small judge: an answer stands when its confidence reaches the threshold
export const sure = (index, threshold) => SMALL[index] >= threshold;

// the stage that settles criterion i, 0 for the small judge and 1 for the large one
export const stageOf = (index, threshold) => (sure(index, threshold) ? 0 : 1);

export function countsAt(threshold) {
  let settled = 0;
  for (let index = 0; index < COUNT; index++) if (sure(index, threshold)) settled++;
  return { settled, escalated: COUNT - settled };
}

// where each criterion lands: its stage and its place in that stage's tray, in order
export function placesAt(threshold) {
  const filled = [0, 0];
  return SMALL.map((_, index) => {
    const stage = stageOf(index, threshold);
    return { stage, slot: filled[stage]++ };
  });
}

export function readoutAt(threshold) {
  const { settled, escalated } = countsAt(threshold);
  return `τ ${threshold.toFixed(2)} · ${settled} settled by the small judge · ${escalated} escalated`;
}

export function spokenAt(threshold) {
  const { settled, escalated } = countsAt(threshold);
  return `Threshold ${threshold.toFixed(2)}: the small judge settles ${settled} of ${COUNT} criteria and escalates ${escalated} to the large judge`;
}
