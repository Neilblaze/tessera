// The hero's floor, the mark tiled into tumbling blocks; only cubes that carry energy are redrawn each frame.
// The pointer's wake is an idea from ascii-sharks (github.com/stackedlol/ascii-sharks).

type RGB = [number, number, number];

type Cube = { x: number; y: number; row: number; seed: number };

type Theme = { ink: RGB; accent: RGB; page: RGB; top: number; left: number; right: number };

const SQRT3 = Math.sqrt(3);
const LIFT = 7;
const SWEEP_EVERY = 11000;
const SWEEP_FOR = 3400;
const INTRO_FOR = 2200;

function readRGB(value: string, fallback: RGB): RGB {
  const v = value.trim();
  const hex = /^#([0-9a-f]{6})/i.exec(v);
  if (hex) {
    const n = parseInt(hex[1], 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const rgb = /rgba?\(([^)]+)\)/.exec(v);
  if (rgb) {
    const [r, g, b] = rgb[1].split(/[ ,]+/).map(Number);
    return [r, g, b];
  }
  return fallback;
}

const hash = (n: number) => {
  const s = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return s - Math.floor(s);
};

const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export function mountField(canvas: HTMLCanvasElement, { still }: { still: boolean }) {
  const ctx = canvas.getContext("2d", { alpha: true })!;
  const base = document.createElement("canvas");
  const bctx = base.getContext("2d")!;

  let W = 0;
  let H = 0;
  let dpr = 1;
  let R = 18;
  let cubes: Cube[] = [];
  let energy = new Float32Array(0);
  let wake = new Float32Array(0);
  let latch = new Float32Array(0);
  let theme: Theme;
  let frame = 0;
  let last = 0;
  let visible = true;
  let disposed = false;
  const born = performance.now();
  let sweepAt = born + INTRO_FOR + 2600;
  let sweepTimer = 0;

  const readTheme = (): Theme => {
    const css = getComputedStyle(document.documentElement);
    const dark = document.documentElement.dataset.theme === "dark";
    return {
      ink: readRGB(css.getPropertyValue("--ink"), dark ? [237, 237, 234] : [25, 25, 25]),
      accent: readRGB(css.getPropertyValue("--accent"), [194, 65, 12]),
      page: readRGB(css.getPropertyValue("--page"), dark ? [25, 25, 24] : [250, 250, 249]),
      top: dark ? 0.05 : 0.026,
      left: dark ? 0.062 : 0.068,
      right: dark ? 0.026 : 0.04,
    };
  };

  const layout = () => {
    const box = canvas.getBoundingClientRect();
    W = Math.max(1, Math.round(box.width));
    H = Math.max(1, Math.round(box.height));
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    R = W < 640 ? 13 : W < 1100 ? 16 : 19;
    for (const c of [canvas, base]) {
      c.width = Math.round(W * dpr);
      c.height = Math.round(H * dpr);
    }
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    const w = R * SQRT3;
    const rowH = R * 1.5;
    cubes = [];
    for (let row = -1, y = 0; y < H + 2 * R; row++, y = row * rowH) {
      const shift = row % 2 ? w / 2 : 0;
      for (let x = -w + shift; x < W + w; x += w) cubes.push({ x, y, row, seed: hash(cubes.length + 1) });
    }
    energy = new Float32Array(cubes.length);
    wake = new Float32Array(cubes.length);
    latch = new Float32Array(cubes.length);
    paintBase();
  };

  const rgba = ([r, g, b]: RGB, a: number) => `rgba(${r},${g},${b},${a.toFixed(3)})`;

  const faces = (x: number, y: number, lift: number) => {
    const c = R * (SQRT3 / 2);
    const g = 0.9;
    const T: [number, number] = [x, y - R - lift];
    const UR: [number, number] = [x + c, y - R / 2 - lift];
    const LR: [number, number] = [x + c, y + R / 2];
    const B: [number, number] = [x, y + R];
    const LL: [number, number] = [x - c, y + R / 2];
    const UL: [number, number] = [x - c, y - R / 2 - lift];
    const O: [number, number] = [x, y - lift];
    const shrink = (pts: [number, number][]) => {
      const cx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
      const cy = pts.reduce((s, p) => s + p[1], 0) / pts.length;
      return pts.map(([px, py]) => {
        const dx = px - cx;
        const dy = py - cy;
        const d = Math.hypot(dx, dy) || 1;
        return [px - (dx / d) * g, py - (dy / d) * g] as [number, number];
      });
    };
    return {
      hull: [T, UR, LR, B, LL, UL],
      top: shrink([T, UR, O, UL]),
      left: shrink([UL, O, B, LL]),
      right: shrink([O, UR, LR, B]),
    };
  };

  const poly = (g: CanvasRenderingContext2D, pts: [number, number][]) => {
    g.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) g.lineTo(pts[i][0], pts[i][1]);
    g.closePath();
  };

  const paintBase = () => {
    bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    bctx.clearRect(0, 0, W, H);
    // one path per face direction, so the whole floor is three fills
    for (const face of ["top", "left", "right"] as const) {
      bctx.beginPath();
      for (const c of cubes) poly(bctx, faces(c.x, c.y, 0)[face]);
      bctx.fillStyle = rgba(theme.ink, theme[face]);
      bctx.fill();
    }
  };

  const draw = () => {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(base, 0, 0);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // raised cubes in painter's order, back rows first; cubes is already row ordered
    for (let i = 0; i < cubes.length; i++) {
      const e = energy[i];
      if (e < 0.015) continue;
      const c = cubes[i];
      const lift = Math.min(1.2, e) * LIFT;
      const f = faces(c.x, c.y, lift);
      ctx.beginPath();
      poly(ctx, f.hull);
      ctx.fillStyle = rgba(theme.page, 1);
      ctx.fill();
      const boost = 1 + Math.min(1, e) * 1.6;
      ctx.beginPath();
      poly(ctx, f.left);
      ctx.fillStyle = rgba(theme.ink, theme.left * boost);
      ctx.fill();
      ctx.beginPath();
      poly(ctx, f.right);
      ctx.fillStyle = rgba(theme.ink, theme.right * boost);
      ctx.fill();
      ctx.beginPath();
      poly(ctx, f.top);
      const lit = smooth(0.4, 1, e);
      ctx.fillStyle = lit > 0.01 ? rgba(theme.accent, 0.12 + lit * 0.5) : rgba(theme.ink, theme.top * boost);
      ctx.fill();
    }
  };

  const step = (now: number, dt: number) => {
    const t = now - born;
    const introOn = t < INTRO_FOR;
    const sweepOn = now >= sweepAt && now < sweepAt + SWEEP_FOR;
    const cx = W / 2;
    const cy = Math.min(H * 0.28, 260);
    const front = (t / INTRO_FOR) * Math.hypot(W / 2, H) * 1.05;
    const sweepX = ((now - sweepAt) / SWEEP_FOR) * (W + 400) - 200;
    const keep = Math.exp(-dt / 0.55);
    const fade = Math.exp(-dt / 2.4);
    let busy = introOn || sweepOn;
    for (let i = 0; i < cubes.length; i++) {
      const c = cubes[i];
      let e = 0;
      if (introOn) {
        const d = Math.hypot(c.x - cx, (c.y - cy) * 1.25);
        const k = (d - front) / 70;
        e = Math.max(e, 0.85 * Math.exp(-k * k) * (1 - t / INTRO_FOR));
      }
      if (sweepOn) {
        const k = (c.x - sweepX + (c.y - H / 2) * 0.35) / 80;
        const band = Math.exp(-k * k);
        e = Math.max(e, 0.32 * band);
        if (band > 0.9 && c.seed < 0.022 && latch[i] < 0.2) latch[i] = 1;
      }
      wake[i] *= keep;
      latch[i] *= fade;
      e = Math.max(e, wake[i], latch[i]);
      energy[i] = e;
      if (wake[i] > 0.01 || latch[i] > 0.01) busy = true;
    }
    return busy;
  };

  const loop = (now: number) => {
    frame = 0;
    if (disposed || !visible) return;
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60;
    last = now;
    const busy = step(now, dt);
    draw();
    if (busy) frame = requestAnimationFrame(loop);
    else last = 0;
  };

  const run = () => {
    if (still || disposed || frame || !visible || document.hidden) return;
    frame = requestAnimationFrame(loop);
  };

  const deposit = (x: number, y: number) => {
    const reach = R * 3.4;
    for (let i = 0; i < cubes.length; i++) {
      const c = cubes[i];
      const dx = c.x - x;
      const dy = c.y - y;
      if (Math.abs(dx) > reach || Math.abs(dy) > reach) continue;
      const d = Math.hypot(dx, dy) / reach;
      if (d >= 1) continue;
      const k = Math.cos((d * Math.PI) / 2);
      wake[i] = Math.min(1.05, Math.max(wake[i], k * k * 0.95));
    }
  };

  const onMove = (e: PointerEvent) => {
    if (e.pointerType === "touch") return;
    const box = canvas.getBoundingClientRect();
    const x = e.clientX - box.left;
    const y = e.clientY - box.top;
    if (x < 0 || y < 0 || x > box.width || y > box.height) return;
    deposit(x, y);
    run();
  };

  const scheduleSweep = () => {
    window.clearTimeout(sweepTimer);
    const wait = Math.max(0, sweepAt - performance.now());
    sweepTimer = window.setTimeout(() => {
      run();
      sweepAt += SWEEP_EVERY;
      scheduleSweep();
    }, wait);
  };

  theme = readTheme();
  layout();
  if (still) draw();
  else {
    run();
    scheduleSweep();
  }

  const resize = new ResizeObserver(() => {
    layout();
    if (still || !frame) draw();
  });
  resize.observe(canvas);

  const io = new IntersectionObserver((entries) => {
    visible = entries[entries.length - 1]?.isIntersecting ?? true;
    if (visible) run();
  });
  io.observe(canvas);

  const themeWatch = new MutationObserver(() => {
    theme = readTheme();
    paintBase();
    draw();
  });
  themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  const onVisibility = () => {
    if (!document.hidden) {
      last = 0;
      run();
    }
  };

  if (!still) {
    window.addEventListener("pointermove", onMove, { passive: true });
    document.addEventListener("visibilitychange", onVisibility);
  }

  return () => {
    disposed = true;
    cancelAnimationFrame(frame);
    window.clearTimeout(sweepTimer);
    resize.disconnect();
    io.disconnect();
    themeWatch.disconnect();
    window.removeEventListener("pointermove", onMove);
    document.removeEventListener("visibilitychange", onVisibility);
  };
}

