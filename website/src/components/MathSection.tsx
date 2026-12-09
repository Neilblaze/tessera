import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type PointerEvent } from "react";
import { math, type Equation } from "../content";
import { easeInOut, isStill } from "../lib/motion";
import { play } from "../lib/sound";
import { ArrowLink, SectionHead, Tex } from "./ui";

const keyOf = (el: Element | null): string | null => {
    const hit = el?.closest?.(".x");
    if (!hit) return null;
    for (const c of hit.classList) if (c.startsWith("x-")) return c.slice(2);
    return null;
};

function EquationRow({ eq }: { eq: Equation }) {
    const row = useRef<HTMLElement>(null);
    const [lit, setLit] = useState<string | null>(null);

    useEffect(() => {
        const node = row.current;
        if (!node) return;
        node.querySelectorAll(".x.is-lit").forEach((el) => el.classList.remove("is-lit"));
        if (lit) node.querySelectorAll(`.x-${CSS.escape(lit)}`).forEach((el) => el.classList.add("is-lit"));
    }, [lit]);

    const over = (e: PointerEvent) => setLit(keyOf(e.target as Element) ?? (e.target as Element).closest<HTMLElement>("[data-gloss]")?.dataset.gloss ?? null);

    return (
        <article className="eq" id={`eq-${eq.id}`} ref={row} aria-labelledby={`eq-title-${eq.id}`} onPointerOver={over} onPointerLeave={() => setLit(null)} data-lit={lit ?? undefined}>
            <div className="eq-meta">
                <p className="eq-label">
                    <span>{eq.index.padStart(2, "0")}</span>
                    {eq.label}
                </p>
                <h3 id={`eq-title-${eq.id}`}>{eq.title}</h3>
                <p className="eq-body">{eq.body}</p>
            </div>
            <div className="eq-math">
                <div className="eq-scroll" tabIndex={0} role="group" aria-label={`Equation ${eq.index}`}>
                    <Tex id={eq.tex} />
                </div>
                <dl className="gloss">
                    {eq.gloss.map((g) => (
                        <div key={g.sym + g.cls} className="gloss-item" data-gloss={g.cls} data-on={lit === g.cls || undefined}>
                            <dt>
                                <Tex id={g.sym} />
                            </dt>
                            <dd>{g.text}</dd>
                        </div>
                    ))}
                </dl>
            </div>
            <p className="eq-number" aria-hidden="true">
                ({eq.index})
            </p>
        </article>
    );
}

type Verdict = 1 | 0 | "na";

function Worked() {
    const { worked } = math;
    const [v, setV] = useState<Verdict[]>([1, 1, 0, 0]);
    const host = useRef<HTMLDivElement>(null);
    const shown = useRef(0.83);
    const [score, setScore] = useState(0.83);

    const na = v[2] === "na";
    const num = worked.criteria.reduce((s, c, i) => s + (v[i] === "na" ? 0 : c.weight * (v[i] as number)), 0);
    const den = worked.criteria.reduce((s, c, i) => s + (v[i] === "na" || c.weight <= 0 ? 0 : c.weight), 0);
    const gate = worked.criteria.reduce((g, c, i) => (c.critical ? g * (v[i] === 1 ? 1 : 0) : g), 1);
    const target = Math.round(Math.min(1, Math.max(0, num / den)) * gate * 100) / 100;

    useEffect(() => {
        const from = shown.current;
        if (from === target) return;
        if (isStill()) {
            shown.current = target;
            setScore(target);
            return;
        }
        let frame = 0;
        let start = 0;
        const tick = (now: number) => {
            if (!start) start = now;
            const t = Math.min(1, (now - start) / 520);
            const value = from + (target - from) * easeInOut(t);
            shown.current = value;
            setScore(value);
            if (t < 1) frame = requestAnimationFrame(tick);
            else shown.current = target;
        };
        frame = requestAnimationFrame(tick);
        return () => cancelAnimationFrame(frame);
    }, [target]);

    useLayoutEffect(() => {
        const node = host.current;
        if (!node) return;
        const put = (key: string, text: string, flash = true) =>
            node.querySelectorAll<HTMLElement>(`.slot-${key}`).forEach((el) => {
                if (el.textContent === text) return;
                el.textContent = text;
                if (!flash) return;
                el.classList.remove("is-new");
                void el.offsetWidth;
                el.classList.add("is-new");
            });
        v.forEach((x, i) => put(String(i + 1), x === "na" ? "0" : String(x)));
        put("g", String(gate));
        put("s", score.toFixed(2), false);
    });

    const flip = (i: number) => {
        const now = v[i];
        const to: Verdict = worked.criteria[i].na ? (now === 1 ? 0 : now === 0 ? "na" : 1) : now === 1 ? 0 : 1;
        setV((old) => old.map((x, j) => (j === i ? to : x)));
        play(to === 1 ? "yes" : to === 0 ? "no" : "na");
    };

    const tiles = 20;
    const filled = Math.round(score * tiles);

    return (
        <section className="worked" aria-labelledby="worked-title" data-reveal>
            <div className="worked-head">
                <p className="eq-label">
                    <span>2+3</span>
                    {worked.label}
                </p>
                <h3 id="worked-title">{worked.title}</h3>
                <p className="eq-body">{worked.body}</p>
            </div>
            <ul className="worked-list" role="list">
                {worked.criteria.map((c, i) => {
                    const state = v[i] === "na" ? "N/A" : v[i] === 1 ? "Yes" : "No";
                    return (
                        <li key={c.requirement}>
                            <button
                                type="button"
                                className="verdict"
                                data-state={v[i] === "na" ? "na" : v[i] === 1 ? "yes" : "no"}
                                onClick={() => flip(i)}
                                aria-label={`${c.requirement}, weight ${c.weight}${c.critical ? ", critical" : ""}. The judge says ${state}. Press to change it.`}
                            >
                                <span className="verdict-pill" aria-hidden="true">
                                    {state}
                                </span>
                                <span className="verdict-text">{c.requirement}</span>
                                <span className="verdict-tags" aria-hidden="true">
                                    {c.critical ? <span className="tag tag-critical">critical</span> : null}
                                    {c.na ? <span className="tag">allows N/A</span> : null}
                                    <span className="tag tag-weight" data-neg={c.weight < 0 || undefined}>
                                        {c.weight > 0 ? `+${c.weight}` : `−${-c.weight}`}
                                    </span>
                                </span>
                            </button>
                        </li>
                    );
                })}
            </ul>
            <div className="worked-out">
                <div className="worked-math" ref={host}>
                    <Tex id={na ? "workedNa" : "worked"} />
                </div>
                <div className="meter" aria-hidden="true" style={{ "--filled": filled } as CSSProperties}>
                    {Array.from({ length: tiles }, (_, i) => (
                        <span key={i} data-on={i < filled || undefined} />
                    ))}
                </div>
                <p className="worked-score">
                    <span aria-hidden="true">
                        Score <strong>{score.toFixed(2)}</strong>
                    </span>
                    {gate === 0 ? <span className="worked-note">The critical criterion was missed, so the score is 0.</span> : null}
                    {/* the visible number runs, the reader hears where it lands */}
                    <span className="sr-only" aria-live="polite">
                        Score {target.toFixed(2)}
                    </span>
                </p>
            </div>
        </section>
    );
}

export function MathSection() {
    const [first, ...rest] = math.equations;
    const [second, third, ...later] = rest;
    return (
        <section className="section math" id="math" aria-labelledby="math-title">
            <div className="wrap">
                <SectionHead id="math-title" index="03" kicker={math.kicker} title={math.title} lead={math.lead} />
                <div className="paper">
                    <EquationRow eq={first} />
                    <EquationRow eq={second} />
                    <EquationRow eq={third} />
                    <Worked />
                    {later.map((eq) => (
                        <EquationRow key={eq.id} eq={eq} />
                    ))}
                </div>
                <p className="below">
                    <ArrowLink href={math.more.href} icon="out">
                        {math.more.label}
                    </ArrowLink>
                </p>
            </div>
        </section>
    );
}
