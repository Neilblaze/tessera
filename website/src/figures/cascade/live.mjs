// The live sorter: one loop writes attributes on the nodes the static markup already holds.
import * as M from "./model.mjs";
import * as G from "./geometry.mjs";

const TOUR_BACK = 3.6;
const LONGEST = 1 / 30;
const FADE_OUT = 0.16;
const FADE_IN = 0.24;
// the threshold the tour sets once a response is sorted, so the trays sort again
const SWEEP = [
  [0.0, 0.75],
  [1.4, 0.88],
  [3.2, 0.6],
  [5.0, 0.75],
];
const HOLD = 6.4;

// the kit's ease, cubic-bezier(.32, .72, 0, 1)
function bezier(x1, y1, x2, y2) {
  const at = (a, b, t) => 3 * a * t * (1 - t) * (1 - t) + 3 * b * t * t * (1 - t) + t * t * t;
  const slope = (a, b, t) => 3 * a * (1 - t) * (1 - t) + 6 * (b - a) * t * (1 - t) + 3 * (1 - b) * t * t;
  return (x) => {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    let t = x;
    for (let i = 0; i < 6; i++) {
      const err = at(x1, x2, t) - x;
      const d = slope(x1, x2, t);
      if (Math.abs(err) < 1e-5 || !d) break;
      t -= err / d;
    }
    return at(y1, y2, Math.min(1, Math.max(0, t)));
  };
}
const ease = bezier(0.32, 0.72, 0, 1);

const REST = { x: G.MAG, y: 0, plate: 0, car1: 0, car2: 0, tip1: 0, tip2: 0, n1: G.NEEDLE_REST, n2: G.NEEDLE_REST, drop: 0 };

// the journey of token `index`, up to the first gauge's reading
function opening(index) {
  return [
    { d: 0.5, set: { x: G.MAG + G.FEED_STROKE, plate: G.FEED_STROKE, drop: 0 } },
    { d: 0.75, set: { x: G.S1.x, plate: 0, drop: 1 } },
    { d: 0.22, set: { tip1: G.S1.drop } },
    { d: 0.75, set: { n1: M.SMALL[index] } },
    { d: 0.4, set: {}, decide: true },
  ];
}

function settle(gate, car, needle, slot) {
  const [sx, sy] = G.slotOf(gate, slot);
  return [
    { d: 0.42, set: { x: gate } },
    { d: 0.42, set: { [car]: G.STROKE, y: G.LANE } },
    { d: 0.36, set: { [car]: 0, x: sx, [needle]: G.NEEDLE_REST } },
    { d: 0.34, set: { y: sy } },
  ];
}

function branch(index, threshold) {
  const place = M.placesAt(threshold)[index];
  if (place.stage === 0) return [{ d: 0.2, set: { tip1: 0 } }, ...settle(G.G1, "car1", "n1", place.slot)];
  return [
    { d: 0.2, set: { tip1: 0 } },
    { d: 0.95, set: { x: G.S2.x, n1: G.NEEDLE_REST } },
    { d: 0.24, set: { tip2: G.S2.drop } },
    { d: 0.75, set: { n2: M.LARGE[index] } },
    { d: 0.4, set: {} },
    { d: 0.2, set: { tip2: 0 } },
    ...settle(G.G2, "car2", "n2", place.slot),
  ];
}

export function mountCascade(stage, { onSay, onStep } = {}) {
  const svg = stage.querySelector("svg");
  const part = (name) => svg.querySelector(`[data-part="${name}"]`);
  const layerA = svg.querySelector('[data-layer="a"]');
  const layerB = svg.querySelector('[data-layer="b"]');
  const tokens = [...svg.querySelectorAll('[data-part="token"]')].sort((a, b) => Number(a.dataset.index) - Number(b.dataset.index));
  const solids = tokens.map((node) => node.querySelector(".iso-solid"));
  const nodes = {
    rod1: part("rod1"),
    rod2: part("rod2"),
    feedRod: part("feedRod"),
    car1: part("car1"),
    car2: part("car2"),
    plate: part("plate"),
    plunger1: part("plunger1"),
    plunger2: part("plunger2"),
    needle1: part("needle1"),
    needle2: part("needle2"),
    hand: part("hand"),
    handDot: part("handDot"),
    rider: part("rider"),
    count1: part("count1"),
    count2: part("count2"),
  };
  const readout = stage.closest(".iso-plate")?.querySelector("[data-readout]");
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // the threshold: the target is the model's, the rider and the set hand follow it
  let threshold = M.THRESHOLD;
  const shown = { at: threshold };
  // the run
  let current = 0;
  let plan = opening(0);
  let step = 0;
  let clock = 0;
  let from = { ...REST };
  const values = { ...REST };
  let phase = "run"; // run, hold, clear
  let phaseClock = 0;
  // where each token is drawn, and its fade when the tray it belongs to changes
  const looks = tokens.map(() => ({ x: G.MAG, y: 0, z: 0, alpha: 1, layer: "a", lit: false, key: "" }));
  let idleFor = 1e9;
  let visible = false;
  let frame = 0;
  let last = 0;
  let dragging = null;

  const writeSolid = (group, paths) => {
    if (!group) return;
    group.querySelector(".iso-fill").setAttribute("d", paths.fill);
    group.querySelectorAll(".iso-shade").forEach((node, index) => node.setAttribute("d", paths.shades[index] || ""));
    group.querySelector(".iso-top").setAttribute("d", paths.top);
    group.querySelector(".iso-crease").setAttribute("d", paths.crease || "");
    group.querySelector(".iso-edge").setAttribute("d", paths.outline);
  };

  const say = () => {
    const text = M.readoutAt(threshold);
    if (readout && readout.textContent !== text) readout.textContent = text;
    onSay?.(text);
  };

  const describe = () => {
    stage.setAttribute("aria-valuenow", threshold.toFixed(2));
    stage.setAttribute("aria-valuetext", M.spokenAt(threshold));
  };

  const setThreshold = (value) => {
    const next = M.clampThreshold(value);
    if (next === threshold) return;
    threshold = next;
    say();
  };
  // a reader's own move, told as notches passed; every 0.05 is a marked one
  const steer = (value) => {
    const was = Math.round(threshold * 100);
    setThreshold(value);
    const now = Math.round(threshold * 100);
    if (now === was) return;
    const lo = now > was ? was + 1 : now;
    const hi = now > was ? now : was - 1;
    onStep?.((threshold - M.LOWEST) / (M.HIGHEST - M.LOWEST), Math.floor(hi / 5) * 5 >= lo);
  };

  // where a token belongs right now
  function targetOf(index) {
    const calm = motion.matches;
    if (calm || index < current || phase !== "run") {
      if (phase === "clear" && !calm) return { ...settledLook(index), alpha: 0 };
      return settledLook(index);
    }
    if (index > current) return { x: G.MAG, y: 0, z: (index - current - values.drop) * G.TOKEN_H, alpha: 1, lit: false };
    return { x: values.x, y: values.y, z: 0, alpha: 1, lit: true };
  }

  function settledLook(index) {
    const place = M.placesAt(threshold)[index];
    const [x, y] = G.slotOf(place.stage === 0 ? G.G1 : G.G2, place.slot);
    return { x, y, z: 0, alpha: 1, lit: false };
  }

  function placeTokens(dt, calm) {
    let moving = false;
    const order = [];
    tokens.forEach((node, index) => {
      const want = targetOf(index);
      const look = looks[index];
      const atRest = index < current || calm || phase !== "run";
      if (atRest && (Math.abs(look.x - want.x) > 0.01 || Math.abs(look.y - want.y) > 0.01) && !calm) {
        // a sorted token whose tray changed fades out, then in at its new seat
        look.alpha = Math.max(0, look.alpha - dt / FADE_OUT);
        if (look.alpha === 0) Object.assign(look, { x: want.x, y: want.y, z: want.z });
        moving = true;
      } else {
        Object.assign(look, { x: want.x, y: want.y, z: want.z });
        const goal = want.alpha;
        if (calm) look.alpha = goal;
        else if (look.alpha !== goal) {
          look.alpha = goal > look.alpha ? Math.min(goal, look.alpha + dt / FADE_IN) : Math.max(goal, look.alpha - dt / FADE_OUT);
          moving = true;
        }
      }
      look.lit = want.lit;
      const state = want.lit ? "" : index > current && phase === "run" && !calm ? "queued" : "sorted";
      if ((node.dataset.state || "") !== state) {
        if (state) node.dataset.state = state;
        else delete node.dataset.state;
      }
      const layer = look.y > 9.2 ? "b" : "a";
      const key = `${look.x.toFixed(2)},${look.y.toFixed(2)},${look.z.toFixed(2)}`;
      if (key !== look.key) {
        node.setAttribute("transform", G.move(look.x, look.y, look.z));
        look.key = key;
      }
      const opacity = look.alpha >= 0.999 ? "" : look.alpha.toFixed(3);
      if (node.style.opacity !== opacity) node.style.opacity = opacity;
      const solid = solids[index];
      if (look.lit) {
        if (!solid.hasAttribute("data-lit")) solid.setAttribute("data-lit", "");
      } else if (solid.hasAttribute("data-lit")) solid.removeAttribute("data-lit");
      order.push({ node, layer, depth: G.depthAt(look.x, look.y, look.z) });
    });
    // paint each layer back to front, and only touch the DOM when the order changes
    for (const [name, group] of [
      ["a", layerA],
      ["b", layerB],
    ]) {
      const wanted = order.filter((item) => item.layer === name).sort((a, b) => a.depth - b.depth).map((item) => item.node);
      const now = [...group.children];
      if (wanted.length !== now.length || wanted.some((node, index) => node !== now[index])) {
        const fragment = document.createDocumentFragment();
        wanted.forEach((node) => fragment.appendChild(node));
        group.appendChild(fragment);
      }
    }
    return moving;
  }

  function drawMachine() {
    writeSolid(nodes.rod1, G.rodOf(G.G1, values.car1));
    writeSolid(nodes.rod2, G.rodOf(G.G2, values.car2));
    writeSolid(nodes.feedRod, G.feedRodOf(values.plate));
    nodes.car1?.setAttribute("transform", G.move(0, values.car1, 0));
    nodes.car2?.setAttribute("transform", G.move(0, values.car2, 0));
    nodes.plate?.setAttribute("transform", G.move(values.plate, 0, 0));
    nodes.plunger1?.setAttribute("transform", G.move(0, 0, -values.tip1));
    nodes.plunger2?.setAttribute("transform", G.move(0, 0, -values.tip2));
    nodes.needle1?.setAttribute("d", G.needleOf(G.S1, values.n1));
    nodes.needle2?.setAttribute("d", G.needleOf(G.S2, values.n2));
    nodes.hand?.setAttribute("d", G.setHandOf(shown.at));
    const [hx, hy] = G.setHandDot(shown.at);
    nodes.handDot?.setAttribute("cx", hx.toFixed(1));
    nodes.handDot?.setAttribute("cy", hy.toFixed(1));
    nodes.rider?.setAttribute("transform", G.move(G.riderX(shown.at), 0, 0));
  }

  // each counter shows how many tokens sit in its tray now
  function drawCounts() {
    const sorted = motion.matches || phase === "hold" ? M.COUNT : phase === "clear" ? 0 : current;
    const places = M.placesAt(threshold);
    const tally = [0, 0];
    for (let index = 0; index < sorted; index++) if (looks[index].alpha > 0.5) tally[places[index].stage]++;
    tally.forEach((count, stage) => {
      const node = stage ? nodes.count2 : nodes.count1;
      const text = String(count).padStart(2, "0");
      if (node && node.textContent !== text) node.textContent = text;
    });
  }

  function startToken(index) {
    current = index;
    plan = opening(index);
    step = 0;
    clock = 0;
    from = { ...values, x: G.MAG, y: 0, drop: 0 };
    Object.assign(values, from);
  }

  function advance(dt) {
    if (phase === "hold") {
      phaseClock += dt;
      if (idleFor > TOUR_BACK) {
        let value = SWEEP[0][1];
        for (const [time, level] of SWEEP) if (phaseClock >= time) value = level;
        setThreshold(value);
      }
      if (phaseClock >= HOLD) {
        phase = "clear";
        phaseClock = 0;
      }
      return;
    }
    if (phase === "clear") {
      phaseClock += dt;
      if (phaseClock >= FADE_OUT + 0.25) {
        phase = "run";
        looks.forEach((look) => (look.alpha = 0));
        startToken(0);
      }
      return;
    }
    clock += dt;
    let segment = plan[step];
    while (segment && clock >= segment.d) {
      Object.assign(values, from, segment.set);
      clock -= segment.d;
      if (segment.decide) plan.push(...branch(current, threshold));
      step++;
      from = { ...values };
      segment = plan[step];
    }
    if (!segment) {
      if (current + 1 < M.COUNT) startToken(current + 1);
      else {
        current = M.COUNT;
        phase = "hold";
        phaseClock = 0;
      }
      return;
    }
    const u = ease(clock / segment.d);
    for (const [name, to] of Object.entries(segment.set)) values[name] = from[name] + (to - from[name]) * u;
  }

  function tick(now) {
    const dt = last ? Math.min((now - last) / 1000, LONGEST) : 1 / 60;
    last = now;
    const calm = motion.matches;
    idleFor += dt;
    if (calm) {
      current = M.COUNT;
      phase = "run";
      Object.assign(values, { ...REST });
      shown.at = threshold;
    } else {
      advance(dt);
      shown.at += (threshold - shown.at) * (1 - Math.exp(-dt / 0.16));
      if (Math.abs(threshold - shown.at) < 1e-4) shown.at = threshold;
    }
    drawMachine();
    const fading = placeTokens(dt, calm);
    drawCounts();
    const busy = !calm || fading || shown.at !== threshold;
    frame = visible && busy ? requestAnimationFrame(tick) : 0;
  }

  const run = () => {
    if (!frame && visible) {
      last = 0;
      frame = requestAnimationFrame(tick);
    }
  };

  const touch = () => {
    idleFor = 0;
    run();
  };

  const observer = new IntersectionObserver(
    (entries) => {
      visible = Boolean(entries[entries.length - 1]?.isIntersecting);
      if (visible) run();
      else if (frame) {
        cancelAnimationFrame(frame);
        frame = 0;
      }
    },
    { rootMargin: "120px 0px" },
  );
  observer.observe(stage);

  const width = () => svg.getBoundingClientRect().width || 1;
  const onDown = (event) => {
    if (event.button !== undefined && event.button !== 0) return;
    dragging = { x: event.clientX, from: threshold, id: event.pointerId, moved: false };
    stage.setPointerCapture?.(event.pointerId);
    touch();
  };
  const onMove = (event) => {
    if (!dragging || event.pointerId !== dragging.id) return;
    const dx = event.clientX - dragging.x;
    if (Math.abs(dx) > 2) dragging.moved = true;
    // the whole width of the drawing is the whole range of the slide
    steer(dragging.from + (dx / width()) * 0.8);
    describe();
    touch();
  };
  const onUp = (event) => {
    if (!dragging || event.pointerId !== dragging.id) return;
    if (stage.hasPointerCapture?.(event.pointerId)) stage.releasePointerCapture(event.pointerId);
    dragging = null;
    touch();
  };
  const onKey = (event) => {
    const by = event.shiftKey ? 0.05 : 0.01;
    let next = null;
    if (event.key === "ArrowRight" || event.key === "ArrowUp") next = threshold + by;
    else if (event.key === "ArrowLeft" || event.key === "ArrowDown") next = threshold - by;
    else if (event.key === "PageUp") next = threshold + 0.05;
    else if (event.key === "PageDown") next = threshold - 0.05;
    else if (event.key === "Home") next = M.LOWEST;
    else if (event.key === "End") next = M.HIGHEST;
    if (next === null) return;
    event.preventDefault();
    steer(next);
    describe();
    touch();
  };
  stage.addEventListener("pointerdown", onDown);
  stage.addEventListener("pointermove", onMove);
  stage.addEventListener("pointerup", onUp);
  stage.addEventListener("pointercancel", onUp);
  stage.addEventListener("keydown", onKey);
  const onMotion = () => run();
  motion.addEventListener("change", onMotion);

  startToken(0);
  say();
  describe();
  drawMachine();
  placeTokens(0, motion.matches);
  drawCounts();

  return () => {
    observer.disconnect();
    cancelAnimationFrame(frame);
    frame = 0;
    stage.removeEventListener("pointerdown", onDown);
    stage.removeEventListener("pointermove", onMove);
    stage.removeEventListener("pointerup", onUp);
    stage.removeEventListener("pointercancel", onUp);
    stage.removeEventListener("keydown", onKey);
    motion.removeEventListener("change", onMotion);
  };
}
