import { useEffect, useRef, useState, type CSSProperties } from "react";
import { REPO, start, type StartLine, type StartTool } from "../content";
import { useStill } from "../lib/motion";
import { BAR, makeSession, pullLine, spinner, type StepFrame } from "../lib/session";
import { Mark } from "./brand";
import { Brand, Caret, Command, FileIcon, Icon, SectionHead } from "./ui";

const SESSION = makeSession(start.steps);

/** Plays while the terminal is in view and holds when it isn't; reduced motion starts it finished. */
function usePlayback(total: number) {
    const still = useStill();
    const box = useRef<HTMLDivElement>(null);
    const [t, setT] = useState(0);
    const clock = useRef({ t: 0, visible: false, frame: 0, last: 0 });

    const loop = (now: number) => {
        const c = clock.current;
        c.frame = 0;
        // capped, so a hidden tab or a slow frame resumes rather than jumps
        const dt = c.last ? Math.min(64, now - c.last) : 0;
        c.last = now;
        c.t = Math.min(total, c.t + dt);
        setT(c.t);
        if (c.visible && c.t < total) c.frame = requestAnimationFrame(loop);
        else c.last = 0;
    };
    const kick = () => {
        const c = clock.current;
        if (!c.frame && c.visible && c.t < total) c.frame = requestAnimationFrame(loop);
    };
    const halt = () => {
        const c = clock.current;
        cancelAnimationFrame(c.frame);
        c.frame = 0;
        c.last = 0;
    };

    useEffect(() => {
        const c = clock.current;
        const node = box.current;
        if (still || !node || !("IntersectionObserver" in window)) {
            c.t = total;
            setT(total);
            return;
        }
        const io = new IntersectionObserver(
            ([e]) => {
                const enough = e.intersectionRatio >= 0.35 || e.intersectionRect.height >= window.innerHeight * 0.5;
                c.visible = e.isIntersecting && enough;
                if (c.visible) kick();
                else halt();
            },
            { threshold: [0, 0.2, 0.35, 0.5] },
        );
        io.observe(node);
        return () => {
            io.disconnect();
            halt();
        };
    }, [still, total]);

    const skip = () => {
        halt();
        clock.current.t = total;
        setT(total);
    };
    const replay = () => {
        halt();
        clock.current.t = 0;
        setT(0);
        kick();
    };
    return { box, t: still ? total : t, still, done: still || t >= total, skip, replay };
}

function ToolMark({ tool }: { tool: StartTool }) {
    if (tool === "python") return <FileIcon kind="python" size={14} />;
    if (tool === "ollama") return <Brand name="ollama" size={14} />;
    return <Mark size={14} />;
}

function Line({ line, i, f }: { line: StartLine; i: number; f: StepFrame }) {
    if ("pull" in line) {
        const { head, cells, tail } = pullLine(line, f.fill(i));
        return (
            <>
                {head}{" "}
                <span className="term-bar" style={{ "--cells": BAR, "--fill": cells } as CSSProperties} aria-hidden="true" />{" "}
                {tail}
            </>
        );
    }
    const k = f.spin(i);
    return (
        <>
            {line.text}
            {k !== null ? <span className="term-spin" aria-hidden="true">{` ${spinner(k)}`}</span> : null}
        </>
    );
}

function Output({ lines, f }: { lines: StartLine[]; f: StepFrame }) {
    return (
        <div className="term-out">
            {lines.map((line, i) => (
                <div key={i} className="term-line" data-tone={"tone" in line ? line.tone : undefined}>
                    {f.caret && f.caret.at === i ? <Caret blink={f.caret.blink} /> : null}
                    <span data-hidden={i >= f.shown || undefined}>
                        <Line line={line} i={i} f={f} />
                    </span>
                </div>
            ))}
        </div>
    );
}

export function Start() {
    const { box, t, still, done, skip, replay } = usePlayback(SESSION.total);
    const frames = SESSION.frame(t);
    return (
        <section className="section start" id="start" aria-labelledby="start-title">
            <div className="wrap">
                <div className="start-mark" aria-hidden="true">
                    <Mark size={44} />
                </div>
                <SectionHead id="start-title" kicker={start.kicker} title={start.title} lead={start.lead} />
                <div className="start-term" data-reveal ref={box}>
                    <div className="terminal-bar">
                        <Icon name="terminal" size={14} />
                        <span>three commands</span>
                        {still ? null : (
                            <button
                                type="button"
                                className="term-control"
                                data-sound="press"
                                onClick={done ? replay : skip}
                                aria-label={done ? "Play the session again" : "Show the finished session"}
                            >
                                <Icon name={done ? "replay" : "skip"} size={13} />
                                <span>{done ? "Replay" : "Skip"}</span>
                            </button>
                        )}
                    </div>
                    <ol className="start-steps">
                        {start.steps.map((s, i) => {
                            const f = frames[i];
                            return (
                                <li key={s.cmd} className="start-step" style={{ "--i": i } as CSSProperties}>
                                    <p className="start-title">
                                        <span className="start-n" aria-hidden="true">
                                            {i + 1}
                                        </span>
                                        <span className="start-tool" aria-hidden="true">
                                            <ToolMark tool={s.tool} />
                                        </span>
                                        {s.title}
                                    </p>
                                    <Command
                                        cmd={s.cmd}
                                        label={s.title}
                                        typed={f.typed}
                                        caret={f.caret?.at === "cmd" ? { blink: f.caret.blink } : null}
                                    />
                                    <Output lines={s.out} f={f} />
                                </li>
                            );
                        })}
                    </ol>
                </div>
                <div className="actions start-actions">
                    <a className="btn btn-ink" href={start.docs.href} data-sound="press">
                        {start.docs.label}
                    </a>
                    <a className="btn btn-surface" href={REPO} data-sound="press">
                        <Icon name="github" size={16} />
                        View the code
                    </a>
                </div>
                <p className="start-note">{start.note}</p>
            </div>
        </section>
    );
}
