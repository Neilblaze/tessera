import { useEffect, useRef } from "react";

export function ReadProgress() {
    const bar = useRef<HTMLDivElement>(null);

    useEffect(() => {
        const el = bar.current;
        if (!el || CSS.supports("animation-timeline: scroll()")) return;
        let frame = 0;
        const set = () => {
            frame = 0;
            const root = document.scrollingElement ?? document.documentElement;
            const room = root.scrollHeight - root.clientHeight;
            el.style.setProperty("--read", room > 0 ? String(Math.min(1, Math.max(0, root.scrollTop / room))) : "0");
        };
        const ask = () => {
            if (!frame) frame = requestAnimationFrame(set);
        };
        set();
        addEventListener("scroll", ask, { passive: true });
        addEventListener("resize", ask);
        return () => {
            removeEventListener("scroll", ask);
            removeEventListener("resize", ask);
            cancelAnimationFrame(frame);
        };
    }, []);

    return <div className="read-progress" ref={bar} aria-hidden="true" />;
}
