import type { CSSProperties } from "react";
import { graders } from "../content";
import { GraderGlyph } from "./glyphs";
import { ArrowLink, SectionHead, Tex } from "./ui";

export function Graders() {
    let n = 0;
    return (
        <section className="section graders-section" id="graders" aria-labelledby="graders-title">
            <div className="wrap">
                <SectionHead id="graders-title" index="02" kicker={graders.kicker} title={graders.title} lead={graders.lead} />
                <p className="grammar" aria-hidden="true">
                    <span>
                        <span className="grammar-key grammar-crit" />
                        criterion
                    </span>
                    <span>
                        <span className="grammar-key grammar-judge" />
                        judge
                    </span>
                    <span>
                        <span className="grammar-key grammar-call" />
                        one call
                    </span>
                </p>
                <div className="grader-groups">
                    {graders.groups.map((g) => (
                        <div key={g.label} className="grader-group" data-reveal>
                            <h3 className="grader-group-label">
                                {g.label}
                                <span>{g.items.length}</span>
                            </h3>
                            <ul className="grader-grid" role="list" data-count={g.items.length}>
                                {g.items.map((it) => (
                                    <li key={it.name} className="grader-card" data-spot style={{ "--i": n++ } as CSSProperties}>
                                        <div className="grader-top">
                                            <GraderGlyph glyph={it.glyph} size={44} />
                                            {it.tex ? <Tex id={it.tex} className="grader-tex" /> : null}
                                        </div>
                                        <h4 className="grader-name">{it.name}</h4>
                                        <p className="grader-calls">{it.calls}</p>
                                        <p className="grader-when">{it.when}</p>
                                    </li>
                                ))}
                            </ul>
                        </div>
                    ))}
                </div>
                <blockquote className="principle" data-reveal>
                    <p>{graders.quote}</p>
                </blockquote>
                <p className="below">
                    <ArrowLink href={graders.more.href}>{graders.more.label}</ArrowLink>
                </p>
            </div>
        </section>
    );
}
