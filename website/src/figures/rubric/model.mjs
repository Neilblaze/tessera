// The truth behind Fig 1: a rubric of weighted criteria, yes or no verdicts, and
// tessera's weighted score (src/tessera/scoring.py, weighted_score), nothing else.

// five criteria, the last one a mistake (a penalty)
export const WEIGHTS = [3, 2, 2, 1, -2];

// the two cards the idle tour reads, one after the other
//   first: four of five met, no mistake          6 / 8 = 0.75
//   second: the same points, and the mistake     4 / 8 = 0.50
export const PASSES = [
  [1, 1, 0, 1, 0],
  [1, 0, 1, 1, 1],
];

// the sum of the positive weights, the score's denominator, 8
export const POSITIVE = WEIGHTS.filter((w) => w > 0).reduce((a, w) => a + w, 0);
export const NEGATIVE = WEIGHTS.filter((w) => w < 0).reduce((a, w) => a - w, 0);

const clip = (value) => Math.max(0, Math.min(1, value));

// weighted_score for graded yes or no verdicts, with no critical criteria:
//   s = clip( sum w v / sum of positive w )        when any weight is positive
//   s = clip( 1 + sum w v / sum of |negative w| )  when there are only penalties
export function scoreOf(verdicts, weights = WEIGHTS) {
  let raw = 0;
  let positive = 0;
  let negative = 0;
  weights.forEach((w, i) => {
    raw += w * verdicts[i];
    if (w > 0) positive += w;
    else negative -= w;
  });
  if (positive > 0) return { score: clip(raw / positive), raw, max: positive };
  if (negative > 0) return { score: clip(1 + raw / negative), raw, max: 0 };
  return { score: 0, raw, max: 0 };
}

// the points the counter holds after reading the first `read` rows: the sum of w v so
// far. The dial is ruled in eighths of the positive total, so once the whole card is
// read, where the needle stops is the score.
export function pointsOf(verdicts, read, weights = WEIGHTS) {
  let raw = 0;
  for (let i = 0; i < read; i++) raw += weights[i] * verdicts[i];
  return raw;
}

export const dialOf = (raw) => clip(raw / POSITIVE);

const MINUS = "−";
export const signed = (w) => (w > 0 ? `+${w}` : `${MINUS}${-w}`);
export const two = (value) => (Math.round(value * 100) / 100).toFixed(2);

// what one row says once read
export function rowWord(i, verdict) {
  const w = WEIGHTS[i];
  if (w > 0) return `${signed(w)} ${verdict ? "met" : "missed"}`;
  return `${signed(w)} ${verdict ? "found" : "clear"}`;
}

// "3 of 4 met", counting the criteria worth points
export function metOf(verdicts) {
  let met = 0;
  let of = 0;
  WEIGHTS.forEach((w, i) => {
    if (w > 0) {
      of += 1;
      met += verdicts[i];
    }
  });
  return `${met} of ${of} met`;
}

export function penaltyOf(verdicts) {
  let lost = 0;
  WEIGHTS.forEach((w, i) => {
    if (w < 0 && verdicts[i]) lost += -w;
  });
  return lost;
}

export function summaryOf(verdicts) {
  const { score } = scoreOf(verdicts);
  const lost = penaltyOf(verdicts);
  return `score ${two(score)} · ${metOf(verdicts)}${lost ? ` · ${MINUS}${lost}` : ""}`;
}

// the idle tour, a pure function of time ----------------------------------------
// one pass: wait at home, then for each row travel, drop the pin, hold, lift; then
// go home while the card is cleared.
export const T = {
  home: 1.1, // resting at home before a pass
  travel: 0.62, // carriage to the next row
  drop: 0.34, // pin goes down
  hold: 0.5, // pin stays down, the verdict is read
  lift: 0.26, // pin comes back up
  back: 1.3, // carriage returns home
  show: 2.2, // the finished card is shown, score on the dial
};
const ROW_TIME = T.travel + T.drop + T.hold + T.lift;
export const PASS_TIME = T.home + WEIGHTS.length * ROW_TIME + T.show + T.back;

// where the tour is at time t: which pass, the carriage stop (-1 is home), whether the
// pin is down, how many rows are read, and the phase word
export function tourAt(t) {
  const n = WEIGHTS.length;
  const passIndex = Math.floor(t / PASS_TIME) % PASSES.length;
  const verdicts = PASSES[passIndex];
  let at = t % PASS_TIME;
  if (at < T.home) return { pass: passIndex, verdicts, stop: -1, down: false, read: 0, phase: "home" };
  at -= T.home;
  for (let i = 0; i < n; i++) {
    if (at < ROW_TIME) {
      const down = at >= T.travel && at < T.travel + T.drop + T.hold;
      const read = at >= T.travel + T.drop * 0.6 ? i + 1 : i;
      return { pass: passIndex, verdicts, stop: i, down, read, phase: at < T.travel ? "travel" : "row" };
    }
    at -= ROW_TIME;
  }
  if (at < T.show) return { pass: passIndex, verdicts, stop: n - 1, down: false, read: n, phase: "done" };
  return { pass: passIndex, verdicts, stop: -1, down: false, read: n, phase: "back" };
}
