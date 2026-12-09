import { Fragment, lazy, Suspense, useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react";
import { codeTabs, pipeline } from "../content";
import { highlight } from "../lib/highlight";
import { isStill } from "../lib/motion";
import { play } from "../lib/sound";
import { ArrowLink, FileIcon, Hint, Icon, SectionHead, Tex, useCopy } from "./ui";

const CascadeFigure = lazy(() => import("../figures/cascade"));
const ProgressFigure = lazy(() => import("../figures/progress"));

const STICKY = "(min-width: 1024px) and (min-height: 680px)";

function CodeCard() {
    const [active, setActive] = useState(0);
    const tabs = useRef<(HTMLButtonElement | null)[]>([]);
    const { copied, copy } = useCopy(codeTabs[active].code);

    const pick = (i: number) => {
        if (i === active) return;
        setActive(i);
        play("tab");
    };

    const onKey = (e: KeyboardEvent) => {
        const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (!step) return;
        e.preventDefault();
        const next = (active + step + codeTabs.length) % codeTabs.length;
        pick(next);
        tabs.current[next]?.focus();
    };

    return (
        <div className="code-card">
            <div className="code-bar">
                <div className="code-tabs" role="tablist" aria-label="Example" onKeyDown={onKey}>
                    {codeTabs.map((t, i) => (
                        <button
                            key={t.id}
                            ref={(el) => {
                                tabs.current[i] = el;
                            }}
                            type="button"
                            role="tab"
                            id={`tab-${t.id}`}
                            aria-selected={i === active}
                            aria-controls={`panel-${t.id}`}
                            tabIndex={i === active ? 0 : -1}
                            className="code-tab"
                            onClick={() => pick(i)}
                        >
                            <FileIcon kind={t.lang} size={14} />
                            {t.label}
                        </button>
                    ))}
                </div>
                <button type="button" className="code-copy" onClick={copy} data-copied={copied || undefined}>
                    <Icon name={copied ? "check" : "copy"} size={14} />
                    <span>{copied ? "Copied" : "Copy"}</span>
                    <span className="sr-only" aria-live="polite">
                        {copied ? "Copied to the clipboard" : ""}
                    </span>
                </button>
            </div>
            <div className="code-stack">
                {codeTabs.map((t, i) => (
                    <div
                        key={t.id}
                        role="tabpanel"
                        id={`panel-${t.id}`}
                        aria-labelledby={`tab-${t.id}`}
                        className="code-panel"
                        data-active={i === active || undefined}
                        tabIndex={i === active ? 0 : -1}
                    >
                        <pre>
                            <code>{highlight(t.code, t.lang)}</code>
                        </pre>
                    </div>
                ))}
            </div>
        </div>
    );
}

function ScoreStrip() {
    return (
        <figure className="strip" aria-label="The score: the weighted verdicts over the positive points, clipped to 0 to 1, times each critical criterion.">
            <div className="strip-math">
                <Tex id="strip" />
            </div>
            <figcaption>
                <span>{pipeline.strip}</span>
                <a href="#math" className="strip-link">
                    The math
                    <Icon name="down" size={13} />
                </a>
            </figcaption>
        </figure>
    );
}

function Terminal() {
    return (
        <div className="terminal" role="group" aria-label="Commands for measuring a judge">
            <div className="terminal-bar">
                <Icon name="terminal" size={14} />
                <span>calibrate a judge</span>
                <span className="terminal-path" aria-hidden="true">
                    ~/evals
                </span>
            </div>
            <div className="terminal-body" tabIndex={0}>
                {pipeline.commands.map((c, i) => (
                    <div key={c.cmd} className="terminal-block" style={{ "--i": i } as CSSProperties}>
                        <code className="terminal-note t-com"># {c.note}</code>
                        <code className="terminal-cmd">
                            <span className="terminal-prompt" aria-hidden="true">
                                ${" "}
                            </span>
                            {highlight(c.cmd, "bash")}
                        </code>
                    </div>
                ))}
            </div>
        </div>
    );
}

function FigureSlot({ children, hint, icon }: { children: ReactNode; hint?: string; icon: "drag" | "pointer" }) {
    return (
        <figure className="scene-figure">
            <Suspense fallback={<div className="figure-wait" />}>{children}</Suspense>
            {hint ? (
                <figcaption className="stage-foot">
                    <Hint icon={icon}>{hint}</Hint>
                </figcaption>
            ) : null}
        </figure>
    );
}

const SCENES: (() => ReactNode)[] = [
    () => (
        <div className="scene-code">
            <CodeCard />
            <ScoreStrip />
        </div>
    ),
    () => (
        <FigureSlot hint={pipeline.chapters[1].hint} icon="drag">
            <CascadeFigure />
        </FigureSlot>
    ),
    () => (
        <FigureSlot hint={pipeline.chapters[2].hint} icon="drag">
            <ProgressFigure />
        </FigureSlot>
    ),
    () => <Terminal />,
];

export function Pipeline() {
    const { chapters } = pipeline;
    const root = useRef<HTMLDivElement>(null);
    const texts = useRef<(HTMLElement | null)[]>([]);
    const steps = useRef<(HTMLElement | null)[]>([]);
    const [active, setActive] = useState(0);
    const [dir, setDir] = useState<"down" | "up">("down");
    const [sticky, setSticky] = useState(() => window.matchMedia(STICKY).matches);
    const activeRef = useRef(0);
    const pinned = useRef<number | null>(null);

    const activate = (i: number) => {
        if (i === activeRef.current) return;
        setDir(i > activeRef.current ? "down" : "up");
        activeRef.current = i;
        setActive(i);
    };

    useEffect(() => {
        const q = window.matchMedia(STICKY);
        const on = () => setSticky(q.matches);
        on();
        q.addEventListener("change", on);
        return () => q.removeEventListener("change", on);
    }, []);

    // in the sticky layout the chapter across the stage's middle leads, and its rail tile fills as it is read
    useEffect(() => {
        const node = root.current;
        if (!node || !sticky) return;
        const stage = node.querySelector<HTMLElement>(".pipe-backdrop");
        let frame = 0;
        const measure = () => {
            frame = 0;
            const held = stage?.getBoundingClientRect();
            const mid = held ? held.top + held.height / 2 : window.innerHeight * 0.5;
            const last = texts.current.length - 1;
            let lead = 0;
            texts.current.forEach((el, i) => {
                if (!el) return;
                const box = el.getBoundingClientRect();
                if (box.top <= mid) lead = i;
                // the last chapter is read once it sits in the middle, where the stage lets go
                const span = i === last ? box.height / 2 : box.height;
                const fill = Math.min(1, Math.max(0, (mid - box.top) / span));
                steps.current[i]?.style.setProperty("--fill", fill.toFixed(3));
            });
            const pin = pinned.current;
            if (pin !== null) {
                const box = texts.current[pin]?.getBoundingClientRect();
                // a pin holds while its chapter is on screen, scrolling it away lets go
                if (box && box.bottom > window.innerHeight * 0.15 && box.top < window.innerHeight * 0.85) lead = pin;
                else pinned.current = null;
            }
            activate(lead);
        };
        const onScroll = () => {
            if (!frame) frame = requestAnimationFrame(measure);
        };
        let listening = false;
        const io = new IntersectionObserver(
            ([e]) => {
                if (e.isIntersecting && !listening) {
                    window.addEventListener("scroll", onScroll, { passive: true });
                    window.addEventListener("resize", onScroll, { passive: true });
                    listening = true;
                    measure();
                } else if (!e.isIntersecting && listening) {
                    window.removeEventListener("scroll", onScroll);
                    window.removeEventListener("resize", onScroll);
                    listening = false;
                }
            },
            { rootMargin: "50% 0px" },
        );
        io.observe(node);
        return () => {
            io.disconnect();
            cancelAnimationFrame(frame);
            window.removeEventListener("scroll", onScroll);
            window.removeEventListener("resize", onScroll);
        };
    }, [sticky]);

    const jump = (i: number) => {
        const el = texts.current[i];
        if (!el) return;
        const box = el.getBoundingClientRect();
        // centred on the stage, which sits below the header rather than mid window
        const held = root.current?.querySelector(".pipe-backdrop")?.getBoundingClientRect();
        const mid = held ? held.top + held.height / 2 : window.innerHeight / 2;
        const target = window.scrollY + box.top + box.height / 2 - mid;
        window.scrollTo({ top: target, behavior: isStill() ? "auto" : "smooth" });
    };

    const holdFocus = (i: number) => {
        pinned.current = i;
        activate(i);
    };

    return (
        <section className="section pipeline" id="how" aria-labelledby="pipeline-title">
            <div className="wrap">
                <SectionHead id="pipeline-title" index="01" kicker={pipeline.kicker} title={pipeline.title} lead={pipeline.lead} />
                <div ref={root} className="pipe" data-mode={sticky ? "sticky" : "stack"} data-dir={dir} style={{ "--active": active } as CSSProperties}>
                    <div className="pipe-backdrop" aria-hidden="true" />
                    <nav className="pipe-steps" aria-label="Steps">
                        {chapters.map((c, i) => (
                            <button
                                key={c.id}
                                type="button"
                                className="pipe-step"
                                data-sound="press"
                                data-on={active === i || undefined}
                                data-done={active > i || undefined}
                                aria-current={active === i ? "step" : undefined}
                                ref={(el) => {
                                    steps.current[i] = el;
                                }}
                                onClick={() => jump(i)}
                            >
                                <span className="pipe-step-bar" aria-hidden="true">
                                    <span />
                                </span>
                                <span className="pipe-step-label">
                                    <span className="pipe-step-n">{c.index}</span>
                                    {c.label}
                                </span>
                            </button>
                        ))}
                    </nav>
                    {chapters.map((c, i) => (
                        <Fragment key={c.id}>
                            <article
                                className="pipe-text"
                                data-i={i}
                                data-on={active === i || undefined}
                                aria-labelledby={`chapter-${c.id}`}
                                ref={(el) => {
                                    texts.current[i] = el;
                                }}
                                onFocusCapture={() => holdFocus(i)}
                            >
                                <p className="pipe-index">
                                    <span>{c.index}</span>
                                    {c.label}
                                </p>
                                <h3 id={`chapter-${c.id}`}>{c.title}</h3>
                                {c.body.map((p) => (
                                    <p key={p.slice(0, 24)} className="pipe-body">
                                        {p}
                                    </p>
                                ))}
                                <div className="row-links">
                                    {c.more.map((m) => (
                                        <ArrowLink key={m.href} href={m.href} icon={m.href.startsWith("#") ? "down" : "arrow"}>
                                            {m.label}
                                        </ArrowLink>
                                    ))}
                                </div>
                            </article>
                            <div className="pipe-scene" data-i={i} data-on={!sticky || active === i || undefined} onFocusCapture={() => holdFocus(i)}>
                                {SCENES[i]()}
                            </div>
                        </Fragment>
                    ))}
                </div>
            </div>
        </section>
    );
}
