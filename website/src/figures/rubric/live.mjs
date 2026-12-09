// The live part of Fig 1, framework-free, so the standalone page and the React figure share it.
import { HOME, PIN_REST, PIN_STOP, PIN_THROUGH, CARD_TOP, ROW_X, HOLE_Y, at, carriageAt, coilAt, needleAt, pinAt } from "./view.mjs";
import { PASSES, PASS_TIME, T, WEIGHTS, dialOf, rowWord, scoreOf, summaryOf, tourAt, two } from "./model.mjs";

const N = WEIGHTS.length;
const FIRST = 1.4; // seconds before the tour starts
const BACK = 3600; // ms after the last touch before the tour resumes
const START = T.home + N * (T.travel + T.drop + T.hold + T.lift); // the tour's first moment: card one read
const STILL = "(prefers-reduced-motion: reduce)";

// a critically damped spring on { x, v }, no overshoot; true while moving
function settle(s, target, dt, seconds, calm) {
  if (calm) {
    s.x = target;
    s.v = 0;
    return false;
  }
  const w = 1 / seconds;
  const steps = 4;
  const h = dt / steps;
  for (let i = 0; i < steps; i++) {
    s.v += (w * w * (target - s.x) - 2 * w * s.v) * h;
    s.x += s.v * h;
  }
  if (Math.abs(target - s.x) < 1e-3 && Math.abs(s.v) < 1e-3) {
    s.x = target;
    s.v = 0;
    return false;
  }
  return true;
}

// the resting state: the first card read through, carriage on its last row
export function restState() {
  const verdicts = PASSES[0];
  const latched = verdicts.map((v) => !!v);
  const raw = WEIGHTS.reduce((a, w, i) => a + (latched[i] ? w : 0), 0);
  return { x: ROW_X[N - 1], tip: PIN_REST, latched, dial: dialOf(raw), readout: summaryOf(verdicts) };
}

export function rowFromScreen(sx) {
  let best = 0;
  ROW_X.forEach((x, i) => {
    if (Math.abs(at([x, HOLE_Y, CARD_TOP])[0] - sx) < Math.abs(at([ROW_X[best], HOLE_Y, CARD_TOP])[0] - sx)) best = i;
  });
  return best;
}

// n: { root, svg, carriage: [g], coilBack: path, coilFront: path, pin: g, holes: [g], needle: path, readout: el, live: el }
export function createReader(n) {
  const still = window.matchMedia(STILL);
  const rest = restState();
  const s = {
    x: { x: rest.x, v: 0 },
    tip: { x: rest.tip, v: 0 },
    dial: { x: rest.dial, v: 0 },
    alpha: rest.latched.map((on) => (on ? 1 : 0)),
    latched: [...rest.latched],
    verdicts: [...PASSES[0]],
    touring: false,
    user: false,
    clock: START,
    row: N - 1,
    punchUntil: 0,
    punchRow: -1,
    time: 0,
  };
  let frame = 0;
  let last = 0;
  let visible = false;
  let idle = 0;
  let firstTimer = 0;

  const say = (text) => {
    if (n.readout && n.readout.textContent !== text) n.readout.textContent = text;
  };
  const describe = () => {
    const v = s.verdicts[s.row];
    const text = `Row ${s.row + 1} of ${N}, weight ${WEIGHTS[s.row]}, ${rowWord(s.row, v).split(" ")[1]}. Score ${two(scoreOf(s.verdicts).score)}.`;
    n.root.setAttribute("aria-valuenow", String(s.row + 1));
    n.root.setAttribute("aria-valuetext", text);
  };

  function draw() {
    const t = carriageAt(s.x.x);
    for (const g of n.carriage) g.setAttribute("transform", t);
    const spring = coilAt(s.x.x);
    n.coilBack.setAttribute("d", spring.back);
    n.coilFront.setAttribute("d", spring.front);
    n.pin.setAttribute("transform", pinAt(s.tip.x));
    n.holes.forEach((g, i) => {
      const o = s.alpha[i] > 0.995 ? "1" : s.alpha[i] < 0.005 ? "0" : s.alpha[i].toFixed(3);
      if (g.style.opacity !== o) g.style.opacity = o;
    });
    n.needle.setAttribute("d", needleAt(s.dial.x));
  }

  function readoutNow(tour) {
    if (!tour && !s.user) return summaryOf(s.verdicts);
    if (!tour) return `row ${s.row + 1} · ${rowWord(s.row, s.verdicts[s.row])} · score ${two(scoreOf(s.verdicts).score)}`;
    if (tour.phase === "home") return `new card · ${N} criteria`;
    if (tour.phase === "done" || tour.phase === "back") return summaryOf(tour.verdicts);
    const i = tour.stop;
    // the verdict shows once the pin has landed, from where the pin really is
    const landed = Math.abs(s.x.x - ROW_X[i]) < 0.3 && (s.tip.x <= PIN_STOP + 0.05);
    return landed ? `row ${i + 1} of ${N} · ${rowWord(i, tour.verdicts[i])}` : `row ${i + 1} of ${N}`;
  }

  function tick(dt, calm) {
    let moving = false;
    let tour = null;
    s.time += dt;
    if (s.touring) {
      s.clock += dt;
      tour = tourAt(s.clock);
      s.verdicts = [...tour.verdicts];
      if (tour.phase === "home" || tour.phase === "back") s.latched.fill(false);
      const xT = tour.stop < 0 ? HOME : ROW_X[tour.stop];
      const tipT = tour.down ? (tour.verdicts[tour.stop] ? PIN_THROUGH : PIN_STOP) : PIN_REST;
      settle(s.x, xT, dt, 0.13, calm);
      settle(s.tip, tipT, dt, 0.045, calm);
      moving = true;
    } else {
      const xT = ROW_X[s.row];
      const down = s.time < s.punchUntil && Math.abs(s.x.x - xT) < 0.4;
      const tipT = down ? (s.verdicts[s.punchRow] ? PIN_THROUGH : PIN_STOP) : PIN_REST;
      moving = settle(s.x, xT, dt, 0.12, calm) || moving;
      moving = settle(s.tip, tipT, dt, 0.045, calm) || moving;
      if (s.time < s.punchUntil) moving = true;
    }
    // a hole is punched where the pin goes through the card
    ROW_X.forEach((x, i) => {
      if (Math.abs(s.x.x - x) < 0.6 && s.tip.x < CARD_TOP - 0.4 && s.verdicts[i]) s.latched[i] = true;
    });
    if (calm) s.verdicts.forEach((v, i) => (s.latched[i] = s.touring ? s.latched[i] : !!v));
    let raw = 0;
    s.latched.forEach((on, i) => {
      if (on) raw += WEIGHTS[i];
      const target = on ? 1 : 0;
      const tau = on ? 0.05 : 0.22;
      const next = calm ? target : s.alpha[i] + (target - s.alpha[i]) * (1 - Math.exp(-dt / tau));
      s.alpha[i] = Math.abs(next - target) < 0.002 ? target : next;
      if (s.alpha[i] !== target) moving = true;
    });
    moving = settle(s.dial, dialOf(raw), dt, 0.16, calm) || moving;
    draw();
    say(readoutNow(tour));
    return moving;
  }

  function loop(now) {
    const dt = last ? Math.min((now - last) / 1000, 1 / 30) : 1 / 60;
    last = now;
    const more = tick(dt, still.matches);
    frame = visible && more ? requestAnimationFrame(loop) : 0;
  }
  const run = () => {
    if (!frame && visible) {
      last = 0;
      frame = requestAnimationFrame(loop);
    }
  };
  const stop = () => {
    cancelAnimationFrame(frame);
    frame = 0;
  };

  const startTour = () => {
    if (still.matches) return;
    s.touring = true;
    s.user = false;
    run();
  };

  // the reader takes over: the card on show stays, every row of it counted
  function takeOver() {
    window.clearTimeout(firstTimer);
    window.clearTimeout(idle);
    s.user = true;
    if (s.touring) {
      s.touring = false;
      const tour = tourAt(s.clock);
      s.verdicts = [...tour.verdicts];
      s.latched = s.verdicts.map((v) => !!v);
      s.row = tour.stop < 0 ? 0 : tour.stop;
      s.tip.v = 0;
      s.x.v = 0;
      s.clock = 0;
    }
    idle = window.setTimeout(() => {
      s.clock = 0;
      startTour();
    }, BACK);
    run();
  }

  const select = (row) => {
    takeOver();
    const next = Math.max(0, Math.min(N - 1, row));
    if (next !== s.row) {
      s.row = next;
      describe();
    }
    run();
  };

  const flip = () => {
    takeOver();
    const i = s.row;
    s.verdicts[i] = s.verdicts[i] ? 0 : 1;
    if (!s.verdicts[i]) s.latched[i] = false;
    s.punchRow = i;
    s.punchUntil = s.time + 0.42;
    n.onFlip?.(s.verdicts[i] === 1);
    describe();
    if (n.live) n.live.textContent = `Row ${i + 1} ${rowWord(i, s.verdicts[i]).split(" ")[1]}, score ${two(scoreOf(s.verdicts).score)}`;
    run();
  };

  const rowAt = (clientX) => {
    const box = n.svg.getBoundingClientRect();
    if (!box.width) return s.row;
    const vb = n.svg.viewBox.baseVal;
    return rowFromScreen(((clientX - box.left) / box.width) * vb.width);
  };

  const onMove = (e) => {
    if (e.pointerType !== "mouse") return;
    select(rowAt(e.clientX));
  };
  const onDown = (e) => {
    if (e.button !== 0) return;
    select(rowAt(e.clientX));
    flip();
  };
  const onKey = (e) => {
    let row = null;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") row = s.row - 1;
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") row = s.row + 1;
    else if (e.key === "Home") row = 0;
    else if (e.key === "End") row = N - 1;
    else if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      if (!e.repeat) flip();
      return;
    } else if (e.key === "Escape") {
      window.clearTimeout(idle);
      s.clock = 0;
      startTour();
      return;
    }
    if (row === null) return;
    e.preventDefault();
    const was = s.row;
    select(row);
    if (s.row !== was) n.onStep?.(s.row / (N - 1), s.row === 0 || s.row === N - 1);
  };
  const onFocus = () => {
    if (n.live && !n.live.textContent) n.live.textContent = `Score ${two(scoreOf(s.verdicts).score)}`;
  };

  n.root.addEventListener("pointermove", onMove);
  n.root.addEventListener("pointerdown", onDown);
  n.root.addEventListener("keydown", onKey);
  n.root.addEventListener("focus", onFocus);

  const observer = new IntersectionObserver(
    (entries) => {
      visible = !!entries[entries.length - 1]?.isIntersecting;
      if (visible) run();
      else stop();
    },
    { rootMargin: "120px 0px" },
  );
  observer.observe(n.root);

  draw();
  say(rest.readout);
  describe();
  firstTimer = window.setTimeout(startTour, FIRST * 1000);
  const onStill = () => {
    if (still.matches) {
      s.touring = false;
      run();
    } else if (!s.touring) startTour();
  };
  still.addEventListener("change", onStill);

  return {
    dispose() {
      stop();
      observer.disconnect();
      window.clearTimeout(idle);
      window.clearTimeout(firstTimer);
      still.removeEventListener("change", onStill);
      n.root.removeEventListener("pointermove", onMove);
      n.root.removeEventListener("pointerdown", onDown);
      n.root.removeEventListener("keydown", onKey);
      n.root.removeEventListener("focus", onFocus);
    },
  };
}
