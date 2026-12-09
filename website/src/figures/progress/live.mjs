// The live stage: one loop writes attributes on the nodes the static markup already holds.
import * as M from "./model.mjs";
import * as G from "./geometry.mjs";

const LONGEST = 1 / 30;
const TOUR_FIRST = 1.2;
const TOUR_STEP = 1.25;
const TOUR_HOLD = 2.8;
const TOUR_BACK = 3.6;
const FOLLOW = 0.22;

export function mountProgress(stage, { onStep } = {}) {
  const svg = stage.querySelector("svg");
  const part = (name) => svg.querySelector(`[data-part="${name}"]`);
  const carriage = part("carriage");
  const rider = part("rider");
  const peg = part("peg");
  const count = part("count");
  const lamps = Array.from({ length: M.K }, (_, index) => part(`lamp${index + 1}`));
  const readout = stage.closest(".iso-plate")?.querySelector("[data-readout]");
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");

  let step = 0;
  const shown = { now: 0, most: 0, peg: 0 };
  let touring = !motion.matches;
  let tourClock = 0;
  let idleFor = 0;
  let visible = false;
  let frame = 0;
  let last = 0;
  let dragging = null;
  let held = false;

  const say = () => {
    const text = M.readoutAt(step);
    if (readout && readout.textContent !== text) readout.textContent = text;
  };
  const describe = () => {
    stage.setAttribute("aria-valuenow", String(step));
    stage.setAttribute("aria-valuetext", M.spokenAt(step));
  };
  const goTo = (next) => {
    const value = Math.max(0, Math.min(M.STEPS, Math.round(next)));
    if (value === step) return;
    step = value;
    say();
  };
  // a reader's own move, told to whoever listens; the tour moves by goTo alone
  const steer = (next) => {
    const was = step;
    goTo(next);
    if (step !== was) onStep?.(step / M.STEPS, step === 0 || step === M.STEPS);
  };

  // the tour: step through the run, hold at the end, then start a new run
  function tourAt(t) {
    if (t < TOUR_FIRST) return 0;
    const into = t - TOUR_FIRST;
    const cycle = M.STEPS * TOUR_STEP + TOUR_HOLD;
    const at = into % cycle;
    return at >= M.STEPS * TOUR_STEP ? M.STEPS : Math.min(M.STEPS, Math.floor(at / TOUR_STEP) + 1);
  }

  const ease = (value, target, dt, calm) => {
    if (calm) return target;
    const next = value + (target - value) * (1 - Math.exp(-dt / FOLLOW));
    return Math.abs(target - next) < 1e-4 ? target : next;
  };

  function draw() {
    carriage?.setAttribute("transform", G.move(G.xOf(shown.now), 0, 0));
    rider?.setAttribute("transform", G.move(G.xOf(shown.most), 0, 0));
    peg?.setAttribute("transform", G.move(G.holeX(shown.peg) - G.holeX(0), 0, 0));
    lamps.forEach((lamp, index) => {
      const on = shown.most >= (index + 1) / M.K - 0.004;
      if (!lamp) return;
      if (on && !lamp.hasAttribute("data-on")) lamp.setAttribute("data-on", "");
      else if (!on && lamp.hasAttribute("data-on")) lamp.removeAttribute("data-on");
    });
    const text = String(step).padStart(2, "0");
    if (count && count.textContent !== text) count.textContent = text;
  }

  function tick(now) {
    const dt = last ? Math.min((now - last) / 1000, LONGEST) : 1 / 60;
    last = now;
    const calm = motion.matches;
    idleFor += dt;
    if (!held && !calm && idleFor > TOUR_BACK && !touring) {
      touring = true;
      tourClock = TOUR_FIRST + M.STEPS * TOUR_STEP + TOUR_HOLD - 0.01;
    }
    if (touring && !calm) {
      tourClock += dt;
      goTo(tourAt(tourClock));
    }
    const wantNow = M.nowAt(step);
    const wantMost = M.progressAt(step);
    shown.now = ease(shown.now, wantNow, dt, calm);
    // the rider only moves forward when the carriage pushes it, and goes back only to a
    // new run or an earlier step of this one
    if (wantMost >= shown.most) shown.most = calm ? wantMost : Math.min(wantMost, Math.max(shown.most, shown.now));
    else shown.most = ease(shown.most, wantMost, dt, calm);
    if (Math.abs(shown.most - wantMost) < 1e-4) shown.most = wantMost;
    shown.peg = ease(shown.peg, step, dt, calm);
    draw();
    const settled = shown.now === wantNow && shown.most === wantMost && shown.peg === step;
    frame = visible && (!settled || (touring && !calm)) ? requestAnimationFrame(tick) : 0;
  }

  const run = () => {
    if (!frame && visible) {
      last = 0;
      frame = requestAnimationFrame(tick);
    }
  };
  const take = () => {
    touring = false;
    idleFor = 0;
    run();
    window.setTimeout(run, TOUR_BACK * 1000 + 50);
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
    dragging = { x: event.clientX, from: step, id: event.pointerId };
    held = true;
    stage.setPointerCapture?.(event.pointerId);
    take();
  };
  const onMove = (event) => {
    if (!dragging || event.pointerId !== dragging.id) return;
    // the width of the drawing is the whole run
    steer(dragging.from + ((event.clientX - dragging.x) / width()) * (M.STEPS + 1));
    describe();
    take();
  };
  const onUp = (event) => {
    if (!dragging || event.pointerId !== dragging.id) return;
    if (stage.hasPointerCapture?.(event.pointerId)) stage.releasePointerCapture(event.pointerId);
    dragging = null;
    held = false;
    take();
  };
  const onKey = (event) => {
    let next = null;
    if (event.key === "ArrowRight" || event.key === "ArrowUp") next = step + 1;
    else if (event.key === "ArrowLeft" || event.key === "ArrowDown") next = step - 1;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = M.STEPS;
    if (next === null) return;
    event.preventDefault();
    steer(next);
    describe();
    take();
  };
  const onFocus = () => {
    held = true;
    take();
  };
  const onBlur = () => {
    held = false;
    take();
  };
  stage.addEventListener("pointerdown", onDown);
  stage.addEventListener("pointermove", onMove);
  stage.addEventListener("pointerup", onUp);
  stage.addEventListener("pointercancel", onUp);
  stage.addEventListener("keydown", onKey);
  stage.addEventListener("focus", onFocus);
  stage.addEventListener("blur", onBlur);
  const onMotion = () => {
    if (motion.matches) touring = false;
    run();
  };
  motion.addEventListener("change", onMotion);

  // under reduced motion the stage rests at the end of the run, and still takes input
  if (motion.matches) {
    step = M.STEPS;
    Object.assign(shown, { now: M.nowAt(step), most: M.progressAt(step), peg: step });
  }
  say();
  describe();
  draw();

  return () => {
    observer.disconnect();
    cancelAnimationFrame(frame);
    frame = 0;
    stage.removeEventListener("pointerdown", onDown);
    stage.removeEventListener("pointermove", onMove);
    stage.removeEventListener("pointerup", onUp);
    stage.removeEventListener("pointercancel", onUp);
    stage.removeEventListener("keydown", onKey);
    stage.removeEventListener("focus", onFocus);
    stage.removeEventListener("blur", onBlur);
    motion.removeEventListener("change", onMotion);
  };
}
