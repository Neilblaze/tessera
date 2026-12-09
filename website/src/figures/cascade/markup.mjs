import * as M from "./model.mjs";
import * as G from "./geometry.mjs";

const needle = (name, station) =>
  `<path data-part="${name}" class="iso-line cascade-needle" data-tone="hi" data-free="" d="${G.needleOf(station, G.NEEDLE_REST)}"/>`;

export function cascadeBody() {
  const [hx, hy] = G.setHandDot(M.THRESHOLD);
  const tokens = M.SMALL.map((_, index) => G.tokenSvg(index)).join("");
  return [
    `<g data-layer="back">${G.ART.back}</g>`,
    G.ART.rods,
    `<g data-part="car1">${G.ART.carriage1}</g>`,
    `<g data-part="car2">${G.ART.carriage2}</g>`,
    `<g data-part="plate">${G.ART.feedPlate}</g>`,
    G.ART.hang,
    `<g data-layer="a">${tokens}</g>`,
    `<g data-part="plunger1">${G.ART.plunger1}</g>`,
    `<g data-part="plunger2">${G.ART.plunger2}</g>`,
    G.ART.sleeves,
    G.ART.front,
    `<g data-layer="b"></g>`,
    G.ART.top,
    `<path data-part="hand" class="iso-line cascade-hand" data-tone="mid" d="${G.setHandOf(M.THRESHOLD)}"/>`,
    `<circle data-part="handDot" class="cascade-hand-dot" cx="${hx.toFixed(1)}" cy="${hy.toFixed(1)}" r="0.9"/>`,
    needle("needle1", G.S1),
    needle("needle2", G.S2),
    G.ART.slide,
    `<g data-part="rider" transform="${G.move(G.riderX(M.THRESHOLD), 0, 0)}">${G.ART.rider}</g>`,
  ].join("");
}

export const CASCADE_PLATE = {
  fig: "Fig 2",
  title: "A cascade",
  hint: "Drag or ← → to set the threshold",
  readout: M.readoutAt(M.THRESHOLD),
  keys: [
    { mark: "lit", label: "The criterion being judged" },
    { mark: "raised", label: "Small judge, then large judge" },
    { mark: "edge", label: "Set hand and slide: the threshold τ" },
  ],
  caption: `Twelve criteria of one response go through the small judge first. Each one whose confidence reaches τ stands there and the gate pushes it into the first tray. The rest go on to the large judge, which answers whatever is left. At the default τ of 0.75 the small judge settles ${M.countsAt(0.75).settled} and escalates ${M.countsAt(0.75).escalated}.`,
};
