import { useEffect, useRef } from "react";
import { VERSION, hero, links } from "../content";
import RubricFigure from "../figures/rubric";
import { mountField } from "../lib/field";
import { isStill } from "../lib/motion";
import { WorksWith } from "./Agents";
import { Hint, Icon } from "./ui";

function Field() {
    const canvas = useRef<HTMLCanvasElement>(null);
    useEffect(() => {
        const node = canvas.current;
        if (!node) return;
        return mountField(node, { still: isStill() });
    }, []);
    return <canvas ref={canvas} className="hero-field" aria-hidden="true" />;
}

export function Hero() {
    return (
        <section className="hero" aria-labelledby="hero-title">
            <Field />
            <div className="wrap">
                <div className="hero-copy">
                    <a className="release enter" style={{ "--enter": 1 } as React.CSSProperties} href={links.changelog}>
                        <span className="release-tag">New</span>
                        <span>
                            v{VERSION}: <span className="release-long">{hero.release.long}</span>
                            <span className="release-short">{hero.release.short}</span>
                        </span>
                        <Icon name="arrow" size={13} />
                    </a>
                    <h1 id="hero-title" className="display">
                        <span className="line">
                            <span className="enter-line" style={{ "--enter": 2 } as React.CSSProperties}>
                                {hero.title[0]}
                            </span>
                        </span>
                        <span className="line">
                            <em className="enter-line" style={{ "--enter": 3 } as React.CSSProperties}>
                                {hero.title[1]}
                            </em>
                        </span>
                    </h1>
                    <p className="hero-lead enter" style={{ "--enter": 4 } as React.CSSProperties}>
                        {hero.lead}
                    </p>
                    <div className="actions enter" style={{ "--enter": 5 } as React.CSSProperties}>
                        <a className="btn btn-ink" href={hero.primary.href} data-sound="press">
                            {hero.primary.label}
                        </a>
                        <a className="btn btn-surface" href={hero.secondary.href} data-sound="press">
                            <Icon name="github" size={16} />
                            {hero.secondary.label}
                        </a>
                    </div>
                    <WorksWith style={{ "--enter": 6 } as React.CSSProperties} />
                </div>
                <figure className="hero-stage enter-stage">
                    <RubricFigure />
                    <figcaption className="stage-foot">
                        <Hint icon="pointer">{hero.hint}</Hint>
                    </figcaption>
                </figure>
            </div>
        </section>
    );
}
