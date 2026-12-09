import type { CSSProperties } from "react";
import { REPO, start } from "../content";
import { Mark } from "./brand";
import { Command, Icon, SectionHead } from "./ui";

export function Start() {
    return (
        <section className="section start" id="start" aria-labelledby="start-title">
            <div className="wrap">
                <div className="start-mark" aria-hidden="true">
                    <Mark size={44} />
                </div>
                <SectionHead id="start-title" kicker={start.kicker} title={start.title} lead={start.lead} />
                <div className="start-term" data-reveal>
                    <div className="terminal-bar">
                        <Icon name="terminal" size={14} />
                        <span>three commands</span>
                        <span className="terminal-path" aria-hidden="true">
                            ~
                        </span>
                    </div>
                    <ol className="start-steps">
                        {start.steps.map((s, i) => (
                            <li key={s.cmd} className="start-step" style={{ "--i": i } as CSSProperties}>
                                <p className="start-title">
                                    <span className="start-n" aria-hidden="true">
                                        {i + 1}
                                    </span>
                                    {s.title}
                                </p>
                                <Command cmd={s.cmd} label={s.title} />
                            </li>
                        ))}
                    </ol>
                </div>
                <div className="actions start-actions">
                    <a className="btn btn-ink" href={start.docs.href}>
                        {start.docs.label}
                    </a>
                    <a className="btn btn-surface" href={REPO}>
                        <Icon name="github" size={16} />
                        View the code
                    </a>
                </div>
                <p className="start-note">{start.note}</p>
            </div>
        </section>
    );
}
