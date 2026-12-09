// Progress rate, from AgentBoard, as tessera implements it (src/tessera/agents/progress.py).
// With K milestones, the progress after step t is the most, over steps i <= t, of the
// share of milestones holding after step i. tessera finds the first step each milestone
// was reached and counts those reached by t, which is the same number for any run in
// which a milestone once reached is reached again whenever the run moves past it, as here.

export const K = 4;
// which milestones hold after each step of one fixed run, ten steps long. It slips back
// twice, at steps 5 and 8, and never reaches the fourth milestone.
export const HOLDING = [[], [1], [1], [1, 2], [1], [1, 2], [1, 2, 3], [1, 3], [1, 2, 3], [1, 2, 3]];
export const STEPS = HOLDING.length;

// the share holding right after step t (t from 1), and 0 before the run starts
export const nowAt = (t) => (t < 1 ? 0 : HOLDING[t - 1].length / K);

// AgentBoard: r_t = max over i <= t of the share holding after step i
export function progressAt(t) {
  let best = 0;
  for (let i = 1; i <= t; i++) best = Math.max(best, nowAt(i));
  return best;
}

// tessera: the first step by which each milestone was reached, then the share reached by t
export const FIRST = Array.from({ length: K }, (_, k) => {
  const index = HOLDING.findIndex((set) => set.includes(k + 1));
  return index < 0 ? null : index + 1;
});
export const curveAt = (t) => FIRST.filter((step) => step !== null && step <= t).length / K;

// the two agree at every step of this run
for (let t = 0; t <= STEPS; t++) {
  if (Math.abs(curveAt(t) - progressAt(t)) > 1e-9) throw new Error(`progress disagrees at step ${t}`);
}

export const RATE = progressAt(STEPS);
export const latchedAt = (t) => Array.from({ length: K }, (_, k) => progressAt(t) >= (k + 1) / K - 1e-9);

export const readoutAt = (t) => `step ${t} · now ${nowAt(t).toFixed(2)} · progress ${progressAt(t).toFixed(2)}`;
export const spokenAt = (t) =>
  t < 1
    ? "Before the first step, progress 0"
    : `Step ${t} of ${STEPS}: ${HOLDING[t - 1].length} of ${K} milestones hold now, progress so far ${progressAt(t).toFixed(2)}`;
