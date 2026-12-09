import * as M from "./model.mjs";
import * as G from "./geometry.mjs";

export function progressBody() {
  return [
    G.ART.back,
    `<g data-part="carriage" transform="${G.move(G.xOf(0), 0, 0)}">${G.ART.carriage}</g>`,
    `<g data-part="rider" transform="${G.move(G.xOf(0), 0, 0)}">${G.ART.rider}</g>`,
    G.ART.front,
    `<g data-part="peg">${G.ART.peg}</g>`,
  ].join("");
}

export const PROGRESS_PLATE = {
  fig: "Fig 3",
  title: "Progress over milestones",
  hint: "Drag or ← → to step the run",
  readout: M.readoutAt(0),
  keys: [
    { mark: "lit", label: "The run, at the share of milestones holding now" },
    { mark: "raised", label: "The rider: the most it has held, never pushed back" },
    { mark: "edge", label: "Milestone lamps, latched once reached" },
  ],
  caption: `With K milestones, progress after step t is the most, over the steps up to t, of the share of milestones holding. This run has K = ${M.K} and slips back at steps 5 and 8: the carriage backs off and the rider stays. It ends at ${M.RATE.toFixed(2)}, where success rate would say 0.`,
};
