// The footer's signature, the word tessera laid as a mosaic of tiles, its side set in type.
// The type and the pointer's wake come from ascii-sharks (github.com/stackedlol/ascii-sharks, MIT).

type RGB = [number, number, number];

const HATCH = ":;+=~-";
const WAKE = "%#&8@$";
const SUB = [
  [0.25, 0.25],
  [0.75, 0.25],
  [0.25, 0.75],
  [0.75, 0.75],
  [0.5, 0.5],
];
const LEVELS = 7;

const hash = (a: number, b = 0) => {
  const s = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453;
  return s - Math.floor(s);
};

function readRGB(value: string, fallback: RGB): RGB {
  const hex = /#([0-9a-f]{6})/i.exec(value.trim());
  if (!hex) return fallback;
  const n = parseInt(hex[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function mountGlyphs(canvas: HTMLCanvasElement, { still, word = "tessera" }: { still: boolean; word?: string }) {
  const ctx = canvas.getContext("2d")!;
  let W = 0;
  let H = 0;
  let dpr = 1;
  let cw = 7;
  let ch = 13;
  let cols = 0;
  let rows = 0;
  let face = new Float32Array(0);
  let side = new Float32Array(0);
  let roll = new Float32Array(0);
  let wake = new Float32Array(0);
  let trows = 0;
  let tile = new Float32Array(0);
  let base = new Float32Array(0);
  let tone = new Float32Array(0);
  let fleck = new Uint8Array(0);
  let cellOf = new Int32Array(0);
  let ox = 0;
  let oy = 0;
  let ink: RGB = [25, 25, 25];
  let accent: RGB = [194, 65, 12];
  let dark = false;
  let frame = 0;
  let timer = 0;
  let last = 0;
  let visible = false;
  let disposed = false;
  let mono = "ui-monospace, Menlo, monospace";
  let display = "system-ui, sans-serif";
  let stretch = "";

  const readTheme = () => {
    const css = getComputedStyle(document.documentElement);
    dark = document.documentElement.dataset.theme === "dark";
    ink = readRGB(css.getPropertyValue("--ink"), dark ? [237, 237, 234] : [25, 25, 25]);
    accent = readRGB(css.getPropertyValue("--accent"), [194, 65, 12]);
    mono = css.getPropertyValue("--mono").trim() || mono;
    // the canvas font string takes the width as a keyword, before the size
    const width = css.getPropertyValue("--display-width").trim();
    display = css.getPropertyValue("--display").trim() || display;
    stretch = width ? `${width} ` : "";
  };

  const layout = () => {
    const box = canvas.getBoundingClientRect();
    W = Math.max(1, Math.round(box.width));
    H = Math.max(1, Math.round(box.height));
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    const size = W < 640 ? 8 : 10;
    ctx.font = `400 ${size}px ${mono}`;
    cw = Math.max(5, ctx.measureText("M").width);
    ch = Math.round(size * 1.3);
    cols = Math.floor(W / cw);
    rows = Math.floor(H / ch);
    trows = Math.floor((rows * ch) / cw);
    ox = (W - cols * cw) / 2;
    oy = (H - rows * ch) / 2;
    const n = cols * rows;
    const m = cols * trows;
    face = new Float32Array(n);
    side = new Float32Array(n);
    roll = new Float32Array(n);
    wake = new Float32Array(n);
    tile = new Float32Array(m);
    base = new Float32Array(m);
    tone = new Float32Array(m);
    fleck = new Uint8Array(m);
    cellOf = new Int32Array(m);
    for (let i = 0; i < n; i++) roll[i] = hash(i, 3);

    const scratch = document.createElement("canvas");
    scratch.width = W;
    scratch.height = H;
    const s = scratch.getContext("2d", { willReadFrequently: true })!;
    let px = H * 0.92;
    s.font = `600 ${stretch}${px}px ${display}`;
    const fit = (W * 0.92) / s.measureText(word).width;
    px = Math.min(px, px * fit);
    s.font = `600 ${stretch}${px}px ${display}`;
    const wordW = s.measureText(word).width;
    const depth = Math.max(6, px * 0.06);
    const x0 = (W - wordW) / 2 - depth * 0.45;
    const y0 = H * 0.5 + px * 0.3 - depth * 0.3;
    s.textBaseline = "alphabetic";
    s.fillStyle = "#000";
    for (let k = depth; k > 0; k -= 1) s.fillText(word, x0 + k * 0.866, y0 + k * 0.5);
    const sideData = s.getImageData(0, 0, W, H).data;
    s.clearRect(0, 0, W, H);
    s.fillText(word, x0, y0);
    const faceData = s.getImageData(0, 0, W, H).data;

    const at = (data: Uint8ClampedArray, x: number, y: number) => {
      const xi = Math.min(W - 1, Math.max(0, Math.round(x)));
      const yi = Math.min(H - 1, Math.max(0, Math.round(y)));
      return data[(yi * W + xi) * 4 + 3] / 255;
    };

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        let f = 0;
        let sd = 0;
        for (const [u, v] of SUB) {
          const x = ox + (c + u) * cw;
          const y = oy + (r + v) * ch;
          const a = at(faceData, x, y);
          f += a;
          sd += Math.max(0, at(sideData, x, y) - a);
        }
        const i = r * cols + c;
        face[i] = f / SUB.length;
        side[i] = sd / SUB.length;
      }
    }

    const top = y0 - px * 0.72;
    for (let r = 0; r < trows; r++) {
      for (let c = 0; c < cols; c++) {
        let f = 0;
        for (const [u, v] of SUB) f += at(faceData, ox + (c + u) * cw, oy + (r + v) * cw);
        const j = r * cols + c;
        tile[j] = f / SUB.length;
        const ny = ((r + 0.5) * cw + oy - top) / (px * 0.78);
        const nx = ((c + 0.5) * cw + ox - x0) / wordW;
        const light = Math.min(1, Math.max(0, 1 - ny * 0.8 - nx * 0.15));
        base[j] = light + (hash(j, 7) - 0.5) * 0.22;
        tone[j] = base[j];
        fleck[j] = hash(j, 21) < 0.035 ? 1 : 0;
        cellOf[j] = Math.min(rows - 1, Math.floor(((r + 0.5) * cw) / ch)) * cols + c;
      }
    }
  };

  const rgba = ([r, g, b]: RGB, a: number) => `rgba(${r},${g},${b},${a.toFixed(3)})`;

  // tiles grouped by tone, so the fill style changes once a group rather than once a tile
  const groups: number[][] = Array.from({ length: LEVELS + 2 }, () => []);

  const draw = () => {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    ctx.font = `400 ${ch / 1.3}px ${mono}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    ctx.fillStyle = rgba(ink, dark ? 0.08 : 0.1);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        if (face[i] > 0.05 || side[i] > 0.05) continue;
        ctx.fillRect(ox + c * cw + cw / 2 - 0.5, oy + r * ch + ch / 2 - 0.5, 1, 1);
      }
    }

    const glyph = (i: number, set: string) => set[Math.floor(roll[i] * set.length) % set.length];
    ctx.fillStyle = rgba(ink, dark ? 0.3 : 0.32);
    for (let i = 0; i < face.length; i++) {
      if (side[i] <= 0.3 || face[i] >= 0.5 || wake[i] >= 0.2) continue;
      ctx.fillText(glyph(i, HATCH), ox + (i % cols) * cw + cw / 2, oy + Math.floor(i / cols) * ch + ch / 2 + 0.5);
    }
    ctx.fillStyle = rgba(accent, 0.95);
    for (let i = 0; i < face.length; i++) {
      if (side[i] <= 0.3 || face[i] >= 0.5 || wake[i] < 0.2) continue;
      ctx.fillText(glyph(i, WAKE), ox + (i % cols) * cw + cw / 2, oy + Math.floor(i / cols) * ch + ch / 2 + 0.5);
    }

    for (const g of groups) g.length = 0;
    for (let j = 0; j < tile.length; j++) {
      if (tile[j] < 0.45) continue;
      const w = wake[cellOf[j]];
      if (w >= 0.2 || fleck[j]) groups[LEVELS + (w >= 0.2 ? 1 : 0)].push(j);
      else groups[Math.min(LEVELS - 1, Math.max(0, Math.floor((1 - tone[j]) * LEVELS)))].push(j);
    }
    const gap = cw > 6 ? 1.2 : 1;
    const size = cw - gap;
    groups.forEach((list, k) => {
      if (!list.length) return;
      // shade is more ink on paper, and less light on graphite
      const shade = k / (LEVELS - 1);
      if (k < LEVELS) ctx.fillStyle = rgba(ink, dark ? 0.88 - shade * 0.42 : 0.56 + shade * 0.38);
      else ctx.fillStyle = rgba(accent, k === LEVELS ? 0.9 : 1);
      for (const j of list) {
        const c = j % cols;
        const r = Math.floor(j / cols);
        ctx.fillRect(ox + c * cw + gap / 2, oy + r * cw + gap / 2, size, size);
      }
    });
  };

  const loop = (now: number) => {
    frame = 0;
    timer = 0;
    if (disposed || !visible || document.hidden) return;
    const dt = last ? Math.min(0.15, (now - last) / 1000) : 1 / 60;
    last = now;
    let wakeOn = false;
    const keep = Math.exp(-dt / 0.7);
    for (let i = 0; i < wake.length; i++) {
      if (wake[i] > 0.01) {
        wake[i] *= keep;
        wakeOn = true;
      } else wake[i] = 0;
    }
    const n = Math.max(1, Math.round(roll.length * (wakeOn ? 0.004 : 0.01)));
    for (let k = 0; k < n; k++) roll[Math.floor(Math.random() * roll.length)] = Math.random();
    const t = Math.max(1, Math.round(tone.length * 0.002));
    for (let k = 0; k < t; k++) {
      const j = Math.floor(Math.random() * tone.length);
      tone[j] = base[j] + (Math.random() - 0.5) * 0.16;
    }
    draw();
    // a wake runs at the display's rate, the slow shimmer only needs eight frames a second
    if (wakeOn) frame = requestAnimationFrame(loop);
    else timer = window.setTimeout(() => (frame = requestAnimationFrame(loop)), 120);
  };

  const run = (urgent = false) => {
    if (still || disposed || !visible || document.hidden) return;
    if (frame) return;
    if (timer && !urgent) return;
    window.clearTimeout(timer);
    timer = 0;
    frame = requestAnimationFrame(loop);
  };

  const onMove = (e: PointerEvent) => {
    if (e.pointerType === "touch" || !visible) return;
    const box = canvas.getBoundingClientRect();
    const x = e.clientX - box.left - ox;
    const y = e.clientY - box.top - oy;
    if (x < -40 || y < -40 || x > W + 40 || y > H + 40) return;
    const c0 = Math.floor(x / cw);
    const r0 = Math.floor(y / ch);
    const reach = 6;
    for (let r = r0 - reach; r <= r0 + reach; r++) {
      if (r < 0 || r >= rows) continue;
      for (let c = c0 - reach * 2; c <= c0 + reach * 2; c++) {
        if (c < 0 || c >= cols) continue;
        const d = Math.hypot((c - c0) / 2, r - r0) / reach;
        if (d >= 1) continue;
        const i = r * cols + c;
        wake[i] = Math.max(wake[i], (1 - d) * (1 - d));
        if (Math.random() < 0.3) roll[i] = Math.random();
      }
    }
    run(true);
  };

  readTheme();
  layout();
  draw();

  // canvas text can't wait on a webfont, so draw again once both faces are in
  const fontsReady = Promise.all([
    document.fonts?.load(`600 64px ${display}`),
    document.fonts?.load(`400 11px ${mono}`),
  ]).then(() => {
    if (disposed) return;
    layout();
    draw();
  });
  void fontsReady;

  const resize = new ResizeObserver(() => {
    layout();
    draw();
  });
  resize.observe(canvas);

  const io = new IntersectionObserver((entries) => {
    visible = entries[entries.length - 1]?.isIntersecting ?? false;
    if (visible) run();
  });
  io.observe(canvas);

  const themeWatch = new MutationObserver(() => {
    readTheme();
    draw();
  });
  themeWatch.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  const onVisibility = () => run();
  if (!still) {
    window.addEventListener("pointermove", onMove, { passive: true });
    document.addEventListener("visibilitychange", onVisibility);
  }

  return () => {
    disposed = true;
    cancelAnimationFrame(frame);
    window.clearTimeout(timer);
    resize.disconnect();
    io.disconnect();
    themeWatch.disconnect();
    window.removeEventListener("pointermove", onMove);
    document.removeEventListener("visibilitychange", onVisibility);
  };
}
