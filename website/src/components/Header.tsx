import { useEffect, useRef, useState } from "react";
import { REPO } from "../content";
import { formatStars, useStars } from "../lib/stars";
import { play, useSoundSetting } from "../lib/sound";
import { useTheme } from "../lib/theme";
import { Lockup } from "./brand";
import { Icon } from "./ui";

export function Header() {
    const [scrolled, setScrolled] = useState(false);
    const { theme, toggle } = useTheme();
    const sound = useSoundSetting();
    const stars = useStars();
    const github = stars === null ? "GitHub" : `GitHub, ${stars.toLocaleString("en-US")} ${stars === 1 ? "star" : "stars"}`;
    const button = useRef<HTMLButtonElement>(null);

    useEffect(() => {
        const on = () => setScrolled(window.scrollY > 8);
        on();
        window.addEventListener("scroll", on, { passive: true });
        return () => window.removeEventListener("scroll", on);
    }, []);

    return (
        <header className="site-header" data-scrolled={scrolled || undefined}>
            <div className="wrap header-row">
                <a className="brand" href={import.meta.env.BASE_URL} aria-label="tessera, home">
                    <Lockup size={26} intro />
                </a>

                <nav className="header-nav" aria-label="Main">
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
                    <a className="btn btn-ink btn-sm" href="#start" data-sound="press">
                        Get started
                    </a>
                </nav>
            </div>
        </header>
    );
}
