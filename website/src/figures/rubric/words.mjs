// The words around Fig 1. Every number here comes from model.mjs.
import { PASSES, POSITIVE, WEIGHTS, scoreOf, two } from "./model.mjs";

const [first, second] = PASSES.map((v) => two(scoreOf(v).score));
const penalty = -WEIGHTS[WEIGHTS.length - 1];

export const TITLE = "Grading a rubric";
export const HINT = "Point at a row · click to flip it";

export const KEYS = [
  { mark: "raised", label: "Teeth: the points a criterion is worth" },
  { mark: "dim", label: "Notches: a mistake's penalty" },
  { mark: "edge", label: "Needle: the weighted score" },
];

export const CAPTION =
  `A rubric card in a reader. Each row is a criterion, weighted ${WEIGHTS.slice(0, -1).join(", ")} and \u2212${penalty}. ` +
  `The carriage is the judge: its pin punches through a row that is met and stops on one that is not. ` +
  `Each punch turns the dial by the row's weight over the ${POSITIVE} positive points, so it stops at the score, ` +
  `${first} for the first card, and ${second} for the second, where the mistake is found and takes ${penalty} back.`;

export const LABEL =
  "A punch card rubric reader on a bench. A card of five rows, one per criterion, lies on a bed, with brass teeth in front of each row for its weight and two notches for the penalty row. " +
  "A carriage on rails carries a punch over the card from row to row. Its pin goes through rows that are met and stops on rows that are not, and a dial at the end counts the points into a score from 0 to 1.";
