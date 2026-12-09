import { useEffect, useRef, useState, useSyncExternalStore } from "react";

const STILL = "(prefers-reduced-motion: reduce)";

export function useStill(): boolean {
  return useSyncExternalStore(
    (changed) => {
      const q = window.matchMedia(STILL);
      q.addEventListener("change", changed);
      return () => q.removeEventListener("change", changed);
    },
    () => window.matchMedia(STILL).matches,
    () => false,
  );
}

export const isStill = () => window.matchMedia(STILL).matches;

export function useSeen<T extends Element>(margin = "0px 0px -12% 0px") {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const node = ref.current;
    if (!node || seen) return;
    if (!("IntersectionObserver" in window)) {
      setSeen(true);
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setSeen(true);
          io.disconnect();
        }
      },
      { rootMargin: margin, threshold: 0.15 },
    );
    io.observe(node);
    return () => io.disconnect();
  }, [margin, seen]);
  return { ref, seen };
}

export const easeInOut = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

export function useCount(to: number, go: boolean, ms = 1400, delay = 0): number {
  const still = useStill();
  const [value, setValue] = useState(0);
  useEffect(() => {
    if (!go) return;
    if (still) {
      setValue(to);
      return;
    }
    let frame = 0;
    let start = 0;
    const tick = (now: number) => {
      if (!start) start = now;
      const t = Math.min(1, Math.max(0, (now - start - delay) / ms));
      setValue(Math.round(easeInOut(t) * to));
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [go, to, ms, delay, still]);
  return value;
}

export function useSpotlight() {
  useEffect(() => {
    if (!window.matchMedia("(hover: hover) and (pointer: fine)").matches) return;
    let frame = 0;
    let last: PointerEvent | null = null;
    const paint = () => {
      frame = 0;
      const e = last;
      if (!e) return;
      const el = (e.target as Element | null)?.closest?.<HTMLElement>("[data-spot]");
      if (!el) return;
      const box = el.getBoundingClientRect();
      el.style.setProperty("--spot-x", `${e.clientX - box.left}px`);
      el.style.setProperty("--spot-y", `${e.clientY - box.top}px`);
    };
    const on = (e: PointerEvent) => {
      last = e;
      if (!frame) frame = requestAnimationFrame(paint);
    };
    document.addEventListener("pointermove", on, { passive: true });
    return () => {
      document.removeEventListener("pointermove", on);
      cancelAnimationFrame(frame);
    };
  }, []);
}
