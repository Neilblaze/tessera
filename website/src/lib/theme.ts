import { useCallback, useSyncExternalStore } from "react";

export type Theme = "light" | "dark";

const KEY = "tessera-theme";
const COLORS: Record<Theme, string> = { light: "#faf9f7", dark: "#181817" };

const root = () => document.documentElement;
const read = (): Theme => (root().dataset.theme === "dark" ? "dark" : "light");

const listeners = new Set<() => void>();
function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function apply(theme: Theme) {
  root().dataset.theme = theme;
  root().style.colorScheme = theme;
  // both scheme metas follow an explicit choice, so the browser chrome matches the page
  document
    .querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]')
    .forEach((m) => (m.content = COLORS[theme]));
  listeners.forEach((fn) => fn());
}

export function useTheme() {
  const theme = useSyncExternalStore(subscribe, read, () => "light" as Theme);

  const toggle = useCallback((origin?: HTMLElement | null) => {
    const next: Theme = read() === "dark" ? "light" : "dark";
    try {
      localStorage.setItem(KEY, next);
    } catch {
      // storage can be blocked, the choice then lasts for this page only
    }
    const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!document.startViewTransition || reduced || !origin) {
      apply(next);
      return;
    }
    const box = origin.getBoundingClientRect();
    const x = box.left + box.width / 2;
    const y = box.top + box.height / 2;
    const r = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    root().classList.add("is-theming");
    const t = document.startViewTransition(() => apply(next));
    t.ready
      .then(() => {
        root().animate(
          { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${r}px at ${x}px ${y}px)`] },
          { duration: 420, easing: "cubic-bezier(.23, 1, .32, 1)", pseudoElement: "::view-transition-new(root)" },
        );
      })
      .catch(() => {});
    t.finished.finally(() => root().classList.remove("is-theming"));
  }, []);

  return { theme, toggle };
}
