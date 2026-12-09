import { useCallback, useEffect, useSyncExternalStore } from "react";

// Small sounds for what a reader does, made on the spot with Web Audio rather than shipped as files,
// except the sound switch itself, a recorded click of 1.5 kB.
// They only answer a press, never play by themselves, stay well under music, and the header turns them off.
// The pitched ones share one key, D major pentatonic, so any two of them sit together.

export type Sound = "press" | "card" | "tab" | "detent" | "open" | "close" | "copy" | "yes" | "no" | "na" | "light" | "dark" | "on" | "off";

/** Where a detent sits on its travel, 0 to 1, and whether it is one of the marked ones. */
export type Shade = { x?: number; accent?: boolean };

type Kit = { ctx: BaseAudioContext; out: AudioNode; noise: AudioBuffer };

const KEY = "tessera-sound";
const LEVEL = 0.7;
const TAIL = 0.001; // a decay ends 60 dB under its peak, then fades to nothing
const AHEAD = 0.005; // so an attack is never scheduled in the past
const IDLE = 15000; // after this long without a sound the audio device is let go
const RING = 400; // switched off, the last sound gets this long to finish before the device goes
const CLICK = `${import.meta.env.BASE_URL}sounds/switch.mp3`;
const CLICK_LEVEL = 0.3; // the recording peaks near -6 dB, this sets it beside the made sounds

const A4 = 440;
const B4 = 493.88;
const D5 = 587.33;
const E5 = 659.25;
const Fs5 = 739.99;
const A5 = 880;
const B5 = 987.77;
const E6 = 1318.51;

/* building blocks */

function envelope(ctx: BaseAudioContext, at: number, peak: number, attack: number, length: number) {
  const g = ctx.createGain();
  g.gain.setValueAtTime(0, at);
  g.gain.linearRampToValueAtTime(peak, at + attack);
  g.gain.exponentialRampToValueAtTime(peak * TAIL, at + length);
  g.gain.linearRampToValueAtTime(0, at + length + 0.015);
  return g;
}

type Tone = {
  f: number;
  to?: number;
  glide?: number;
  peak: number;
  attack?: number;
  length: number;
  wave?: OscillatorType;
  lowpass?: number;
  /** Moves the lowpass to this frequency over `time`, so the note opens up or closes down. */
  sweep?: { to: number; time: number };
  /** The lowpass resonance in dB; a little gives a sweep its voice. */
  q?: number;
};

function tone(k: Kit, at: number, t: Tone) {
  const { ctx } = k;
  const osc = ctx.createOscillator();
  osc.type = t.wave ?? "sine";
  osc.frequency.setValueAtTime(t.f, at);
  if (t.to) osc.frequency.exponentialRampToValueAtTime(t.to, at + (t.glide ?? t.length));
  const amp = envelope(ctx, at, t.peak, t.attack ?? 0.002, t.length);
  let head: AudioNode = osc;
  if (t.lowpass) {
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = t.lowpass;
    lp.Q.value = t.q ?? 0.5;
    if (t.sweep) {
      lp.frequency.setValueAtTime(t.lowpass, at);
      lp.frequency.exponentialRampToValueAtTime(t.sweep.to, at + t.sweep.time);
    }
    head = osc.connect(lp);
  }
  head.connect(amp).connect(k.out);
  osc.start(at);
  osc.stop(at + t.length + 0.03);
  osc.onended = () => amp.disconnect();
}

type Hiss = { band: number; q?: number; filter?: BiquadFilterType; peak: number; length: number };

function hiss(k: Kit, at: number, h: Hiss) {
  const { ctx } = k;
  const src = ctx.createBufferSource();
  src.buffer = k.noise;
  const f = ctx.createBiquadFilter();
  f.type = h.filter ?? "bandpass";
  f.frequency.value = h.band;
  f.Q.value = h.q ?? 0.9;
  const amp = envelope(ctx, at, h.peak, 0.0005, h.length);
  src.connect(f).connect(amp).connect(k.out);
  // a fresh stretch of the noise each time, so no two clicks are the same grain
  src.start(at, Math.random() * (k.noise.duration - 0.1));
  src.stop(at + h.length + 0.03);
  src.onended = () => amp.disconnect();
}

/** A soft mallet: the note, an octave that fades sooner, and a brief knock two octaves up. */
function note(k: Kit, at: number, f: number, peak: number, length: number) {
  tone(k, at, { f, peak, attack: 0.003, length });
  tone(k, at, { f: f * 2, peak: peak * 0.14, attack: 0.002, length: length * 0.5 });
  tone(k, at, { f: f * 4, peak: peak * 0.03, attack: 0.001, length: length * 0.2 });
}

/* the sounds */

type Voice = (k: Kit, at: number, p: number, s: Shade) => void;

const snap = (k: Kit, at: number) => {
  hiss(k, at, { band: 3200, q: 1.2, peak: 0.05, length: 0.007 });
  hiss(k, at + 0.018, { band: 2600, q: 1.2, peak: 0.07, length: 0.01 });
};

/** The switch on a piece of audio gear: the finger meets the cap, then the latch catches and the
 *  housing answers. Thrown up it catches brighter, thrown down a little lower and duller. */
const rocker = (k: Kit, at: number, p: number, up: boolean) => {
  const latch = at + 0.014;
  hiss(k, at, { band: 1700 * p, q: 0.8, peak: 0.028, length: 0.005 });
  hiss(k, latch, { band: (up ? 3800 : 2700) * p, q: 1.6, peak: up ? 0.06 : 0.05, length: 0.006 });
  // the contact, a ring too short to hear as a note
  tone(k, latch, { f: (up ? 2350 : 1900) * p, to: (up ? 1850 : 1500) * p, glide: 0.01, peak: 0.02, attack: 0.0006, length: 0.014 });
  // the housing, felt more than heard, which is what a plain click lacks
  tone(k, latch, { f: (up ? 330 : 290) * p, to: (up ? 210 : 180) * p, glide: 0.03, peak: 0.1, attack: 0.0015, length: 0.055 });
};

export const VOICES: Record<Sound, Voice> = {
  // a felt key: a knock that drops in pitch, under a breath of noise
  press: (k, at, p) => {
    hiss(k, at, { band: 2600 * p, peak: 0.05, length: 0.012 });
    tone(k, at, { f: 620 * p, to: 380 * p, glide: 0.03, peak: 0.16, attack: 0.0015, length: 0.065 });
  },
  // a card set down: lower and rounder than a key, with a faint edge on top
  card: (k, at, p) => {
    hiss(k, at, { band: 1900 * p, q: 0.7, peak: 0.04, length: 0.016 });
    tone(k, at, { f: 520 * p, to: 320 * p, glide: 0.04, peak: 0.17, attack: 0.002, length: 0.085 });
    tone(k, at, { f: 1380 * p, to: 1100 * p, glide: 0.02, peak: 0.025, attack: 0.001, length: 0.03 });
  },
  // a selection tick, small and high
  tab: (k, at, p) => {
    hiss(k, at, { band: 4200, filter: "highpass", peak: 0.02, length: 0.008 });
    tone(k, at, { f: 1480 * p, to: 1180 * p, glide: 0.018, peak: 0.1, attack: 0.001, length: 0.035 });
  },
  // one notch of a dial, rising with its travel; the marked notches land a little firmer
  detent: (k, at, p, { x = 0.5, accent = false }) => {
    const f = (1150 + 700 * Math.min(1, Math.max(0, x))) * p;
    hiss(k, at, { band: 3600, peak: accent ? 0.024 : 0.016, length: 0.006 });
    tone(k, at, { f, to: f * 0.8, glide: 0.012, peak: accent ? 0.07 : 0.055, attack: 0.0008, length: accent ? 0.03 : 0.02 });
  },
  open: (k, at, p) => {
    tone(k, at, { f: B4 * p, to: Fs5 * p, glide: 0.07, peak: 0.12, attack: 0.004, length: 0.16 });
    tone(k, at, { f: 2 * B4 * p, to: 2 * Fs5 * p, glide: 0.07, peak: 0.018, attack: 0.004, length: 0.09 });
  },
  close: (k, at, p) => {
    tone(k, at, { f: Fs5 * p, to: B4 * p, glide: 0.06, peak: 0.105, attack: 0.004, length: 0.13 });
    tone(k, at, { f: 2 * Fs5 * p, to: 2 * B4 * p, glide: 0.06, peak: 0.014, attack: 0.004, length: 0.07 });
  },
  // two mallet notes a fifth apart, done
  copy: (k, at, p) => {
    note(k, at, A5 * p, 0.075, 0.16);
    note(k, at + 0.07, E6 * p, 0.07, 0.28);
  },
  // the judge's answer: met lifts, unmet settles, and not applicable stays level
  yes: (k, at, p) => {
    tone(k, at, { f: E5 * p, to: B5 * p, glide: 0.05, peak: 0.11, attack: 0.003, length: 0.13 });
    tone(k, at, { f: 2 * E5 * p, to: 2 * B5 * p, glide: 0.05, peak: 0.015, attack: 0.003, length: 0.07 });
  },
  no: (k, at, p) => {
    tone(k, at, { f: E5 * p, to: A4 * p, glide: 0.05, peak: 0.12, attack: 0.003, length: 0.12, wave: "triangle", lowpass: 1800 });
  },
  na: (k, at, p) => {
    hiss(k, at, { band: 2200, peak: 0.035, length: 0.01 });
    tone(k, at, { f: D5 * p, peak: 0.11, attack: 0.002, length: 0.07 });
  },
  // a wall switch, then the room: light rises a fifth, dark falls the same fifth back
  light: (k, at, p) => {
    snap(k, at);
    tone(k, at + 0.018, { f: D5 * p, to: A5 * p, glide: 0.09, peak: 0.08, attack: 0.004, length: 0.2 });
  },
  dark: (k, at, p) => {
    snap(k, at);
    tone(k, at + 0.018, { f: A5 * p, to: D5 * p, glide: 0.09, peak: 0.08, attack: 0.004, length: 0.2 });
  },
  // the sound switch: it throws, then an open fifth swells as if an amp were warming up,
  // and switching off throws the other way and lets one lower note close down, quieter
  on: (k, at, p) => {
    rocker(k, at, p, true);
    const swell = at + 0.03;
    // a round body, and over it a reedier layer whose filter opens as the note arrives
    tone(k, swell, { f: D5 * p, peak: 0.034, attack: 0.018, length: 0.26, wave: "triangle" });
    tone(k, swell, { f: D5 * p, peak: 0.028, attack: 0.018, length: 0.22, wave: "sawtooth", lowpass: 650, sweep: { to: 2800, time: 0.06 }, q: 4 });
    tone(k, swell + 0.008, { f: A5 * p, peak: 0.02, attack: 0.02, length: 0.22, wave: "triangle" });
  },
  off: (k, at, p) => {
    rocker(k, at, p, false);
    tone(k, at + 0.026, { f: A4 * p, peak: 0.024, attack: 0.006, length: 0.15, wave: "triangle" });
    tone(k, at + 0.026, { f: A4 * p, peak: 0.026, attack: 0.006, length: 0.13, wave: "sawtooth", lowpass: 2400, sweep: { to: 420, time: 0.08 }, q: 4 });
  },
};

/** The shared end of every sound: one level, the top rounded off, and the noise the clicks are cut from. */
export function build(ctx: BaseAudioContext): Kit {
  const out = ctx.createGain();
  out.gain.value = LEVEL;
  const soft = ctx.createBiquadFilter();
  soft.type = "lowpass";
  soft.frequency.value = 9000;
  soft.Q.value = 0.5;
  out.connect(soft).connect(ctx.destination);
  const noise = ctx.createBuffer(1, Math.round(ctx.sampleRate * 0.5), ctx.sampleRate);
  const data = noise.getChannelData(0);
  for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
  return { ctx, out, noise };
}

/* the engine */

const read = () => {
  try {
    return localStorage.getItem(KEY) !== "off";
  } catch {
    return true;
  }
};

let enabled = typeof window !== "undefined" && read();
let kit: (Kit & { ctx: AudioContext }) | null = null;
let missing = false;
let idle = 0;

// the switch's click: fetched early while sounds are on, decoded once the engine exists
let clickBytes: Promise<ArrayBuffer> | null = null;
let click: Promise<AudioBuffer | null> | null = null;
const fetchClick = () =>
  (clickBytes ??= fetch(CLICK).then((r) => {
    if (!r.ok) throw new Error(String(r.status));
    return r.arrayBuffer();
  }));
if (enabled) fetchClick().catch(() => {});

function loadClick(ctx: AudioContext) {
  return (click ??= fetchClick()
    // decoding takes the buffer over, so it is given a copy and the fetched bytes stay usable
    .then((bytes) => ctx.decodeAudioData(bytes.slice(0)))
    .catch(() => null));
}

const listeners = new Set<() => void>();
function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function set(value: boolean) {
  if (value === enabled) return;
  enabled = value;
  if (!value) {
    // not at once, or the switch's own sound would be cut off; turning back on clears this in wake()
    window.clearTimeout(idle);
    idle = window.setTimeout(() => kit?.ctx.suspend().catch(() => {}), RING);
  }
  listeners.forEach((fn) => fn());
}

/** Starts or resumes the engine. Called inside the press, which is when browsers allow it. */
export function wake() {
  if (!enabled || missing) return null;
  if (!kit) {
    const Ctor = window.AudioContext ?? (window as Window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    try {
      // on iOS this mixes with whatever is already playing and follows the silent switch
      const session = (navigator as Navigator & { audioSession?: { type: string } }).audioSession;
      if (session) session.type = "ambient";
      kit = build(new Ctor({ latencyHint: "interactive" })) as Kit & { ctx: AudioContext };
      loadClick(kit.ctx);
    } catch {
      missing = true;
      return null;
    }
  }
  if (kit.ctx.state !== "running") kit.ctx.resume().catch(() => {});
  window.clearTimeout(idle);
  idle = window.setTimeout(() => kit?.ctx.suspend().catch(() => {}), IDLE);
  return kit;
}

const GAP: Partial<Record<Sound, number>> = { detent: 35, tab: 40, copy: 250 };
const LOOSE = new Set<Sound>(["press", "card", "tab", "detent"]);
const last = new Map<Sound, number>();

export function play(name: Sound, shade: Shade = {}) {
  if (!enabled || document.hidden) return;
  const now = performance.now();
  if (now - (last.get(name) ?? -Infinity) < (GAP[name] ?? 50)) return;
  const k = wake();
  if (!k) return;
  last.set(name, now);
  // a touch of difference each time, as a hand never presses the same way twice
  const loose = LOOSE.has(name);
  const swing = (by: number) => 1 + (Math.random() * 2 - 1) * by;
  const bus = k.ctx.createGain();
  bus.gain.value = loose ? swing(0.08) : 1;
  bus.connect(k.out);
  const voice = () => VOICES[name]({ ...k, out: bus }, k.ctx.currentTime + AHEAD, swing(loose ? 0.03 : 0.008), shade);
  window.setTimeout(() => bus.disconnect(), 1000);
  if (name === "on" || name === "off") flip(k, bus, name === "on", voice);
  else voice();
}

/** The sound switch plays the recorded click, a little lower and softer going off. Until the
 *  recording is ready it waits for it, and if it never loads the made switch plays instead. */
function flip(k: Kit & { ctx: AudioContext }, bus: GainNode, up: boolean, fallback: () => void) {
  const start = (buffer: AudioBuffer | null) => {
    if (!buffer) return fallback();
    const src = k.ctx.createBufferSource();
    src.buffer = buffer;
    src.playbackRate.value = up ? 1 : 0.85;
    const g = k.ctx.createGain();
    g.gain.value = up ? CLICK_LEVEL : CLICK_LEVEL * 0.8;
    src.connect(g).connect(bus);
    src.start(k.ctx.currentTime + AHEAD);
    src.onended = () => g.disconnect();
  };
  loadClick(k.ctx).then(start);
}

/** One notch of a figure the reader is turning, `x` along its travel. */
export const detent = (x: number, accent: boolean) => play("detent", { x, accent });

/** Plays the sound a control names in data-sound, for presses that need nothing more. */
export function useSounds() {
  useEffect(() => {
    const press = (e: MouseEvent) => {
      const el = (e.target as Element | null)?.closest?.<HTMLElement>("[data-sound]");
      const name = el?.dataset.sound;
      if (name === "press" || name === "card") play(name);
    };
    // a resting engine is woken by the gesture itself, the only time some browsers allow it
    const nudge = () => {
      if (kit && kit.ctx.state !== "running") wake();
    };
    const hide = () => {
      if (document.hidden) kit?.ctx.suspend().catch(() => {});
    };
    const sync = (e: StorageEvent) => {
      if (e.key === KEY) set(e.newValue !== "off");
    };
    document.addEventListener("click", press, true);
    window.addEventListener("pointerdown", nudge, true);
    window.addEventListener("keydown", nudge, true);
    document.addEventListener("visibilitychange", hide);
    window.addEventListener("storage", sync);
    return () => {
      document.removeEventListener("click", press, true);
      window.removeEventListener("pointerdown", nudge, true);
      window.removeEventListener("keydown", nudge, true);
      document.removeEventListener("visibilitychange", hide);
      window.removeEventListener("storage", sync);
    };
  }, []);
}

export function useSoundSetting() {
  const on = useSyncExternalStore(subscribe, () => enabled, () => false);
  const toggle = useCallback(() => {
    const next = !enabled;
    try {
      localStorage.setItem(KEY, next ? "on" : "off");
    } catch {
      // storage can be blocked, the choice then lasts for this page only
    }
    // off is played while sounds are still on, so it is the last one heard
    if (!next) play("off");
    set(next);
    if (next) play("on");
  }, []);
  return { on, toggle };
}
