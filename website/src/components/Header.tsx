import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { REPO, links } from "../content";
import { formatStars, useStars } from "../lib/stars";
import { play, useSoundSetting } from "../lib/sound";
import { useTheme } from "../lib/theme";
import { Lockup } from "./brand";
import { Icon } from "./ui";

const SECTIONS = [
    { id: "how", label: "How it works" },
    { id: "graders", label: "Graders" },
    { id: "math", label: "The math" },
    { id: "integrations", label: "Integrations" },
    { id: "faq", label: "FAQ" },
];

function useActiveSection() {
    const [active, setActive] = useState<string | null>(null);
    useEffect(() => {
        const els = SECTIONS.map((s) => document.getElementById(s.id)).filter((el): el is HTMLElement => el !== null);
        const seen = new Map<string, boolean>();
        // a section counts while it crosses the band just under the middle of the window
        const io = new IntersectionObserver(
            (entries) => {
                entries.forEach((e) => seen.set(e.target.id, e.isIntersecting));
                setActive(SECTIONS.find((s) => seen.get(s.id))?.id ?? null);
            },
            { rootMargin: "-45% 0px -50% 0px" },
        );
        els.forEach((el) => io.observe(el));
        return () => io.disconnect();
    }, []);
    return active;
}

export function Header() {
    const [scrolled, setScrolled] = useState(false);
    const { theme, toggle } = useTheme();
    const sound = useSoundSetting();
    const stars = useStars();
    const github = stars === null ? "GitHub" : `GitHub, ${stars.toLocaleString("en-US")} ${stars === 1 ? "star" : "stars"}`;
    const button = useRef<HTMLButtonElement>(null);
    const nav = useRef<HTMLElement>(null);
    const active = useActiveSection();

    useEffect(() => {
        const on = () => setScrolled(window.scrollY > 8);
        on();
        window.addEventListener("scroll", on, { passive: true });
        return () => window.removeEventListener("scroll", on);
    }, []);

    useLayoutEffect(() => {
        const el = nav.current;
        if (!el) return;
        const place = () => {
            const link = active ? el.querySelector<HTMLElement>(`[data-section="${active}"]`) : null;
            el.style.setProperty("--pill-on", link ? "1" : "0");
            if (!link) return;
            el.style.setProperty("--pill-x", `${link.offsetLeft}px`);
            el.style.setProperty("--pill-w", `${link.offsetWidth}px`);
        };
        place();
        const ro = new ResizeObserver(place);
        ro.observe(el);
        return () => ro.disconnect();
    }, [active]);

    return (
        <header className="site-header" data-scrolled={scrolled || undefined}>
            <div className="wrap header-wrap">
                <div className="header-bar">
                    <a className="brand" href={import.meta.env.BASE_URL} aria-label="tessera, home">
                        <Lockup size={26} intro />
                    </a>

                    <nav className="header-sections" aria-label="Sections" ref={nav}>
                        {SECTIONS.map((s) => (
                            <a
                                key={s.id}
                                href={`#${s.id}`}
                                className="section-link"
                                data-section={s.id}
                                aria-current={active === s.id ? "location" : undefined}
                            >
                                {s.label}
                            </a>
                        ))}
                        <a href={links.docs} className="section-link">
                            Docs
                        </a>
                    </nav>

                    <div className="header-nav">
                        <a href={REPO} className="nav-link nav-github" aria-label={github} title={github}>
                            <Icon name="github" size={16} />
                            {stars === null ? null : (
                                <span className="nav-stars" aria-hidden="true">
                                    {formatStars(stars)}
                                </span>
                            )}
                        </a>
                        <button
                            type="button"
                            className="sound-toggle"
                            aria-label="Sounds"
                            aria-pressed={sound.on}
                            title={sound.on ? "Turn sounds off" : "Turn sounds on"}
                            onClick={sound.toggle}
                        >
                            <Icon name="sound" size={16} />
                        </button>
                        <button
                            ref={button}
                            type="button"
                            className="theme-toggle"
                            aria-label="Dark theme"
                            aria-pressed={theme === "dark"}
                            title={theme === "dark" ? "Switch to light" : "Switch to dark"}
                            onClick={() => {
                                play(theme === "dark" ? "light" : "dark");
                                toggle(button.current);
                            }}
                        >
                            <span className="theme-icons">
                                <Icon name="sun" size={16} />
                                <Icon name="moon" size={16} />
                            </span>
                        </button>
                        <a className="btn btn-ink btn-sm header-cta" href="#start" data-sound="press">
                            Get started
                        </a>
                    </div>
                </div>
            </div>
        </header>
    );
}
