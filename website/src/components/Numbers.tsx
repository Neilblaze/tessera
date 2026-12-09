import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react";
import { graders, numbers } from "../content";
import { backendKinds, backends, models, releases, sizeBins, type Model } from "../data/metrics";
import { easeInOut, useSeen, useStill } from "../lib/motion";
import { Mark } from "./brand";
import { GraderGlyph } from "./glyphs";
import { ArrowLink, SectionHead } from "./ui";

const fmt = new Intl.NumberFormat("en-US");

/* tooltip */

type Tip = { x: number; y: number; w: number; lines: [string, ...string[]] } | null;

function useTip() {
    const card = useRef<HTMLDivElement>(null);
    const [tip, setTip] = useState<Tip>(null);
    const show = (target: Element, lines: [string, ...string[]], at?: [number, number]) => {
        const host = card.current;
        if (!host) return;
        const a = host.getBoundingClientRect();
        const b = target.getBoundingClientRect();
        const x = at ? b.left - a.left + at[0] : b.left - a.left + b.width / 2;
        const y = at ? b.top - a.top + at[1] : b.top - a.top;
        setTip({ x, y, w: host.clientWidth, lines });
    };
    return { card, tip, show, hide: () => setTip(null) };
}

function TipBox({ tip }: { tip: Tip }) {
    if (!tip) return null;
    const x = Math.min(Math.max(tip.x, 100), Math.max(100, tip.w - 100));
    return (
        <div className="tip" style={{ left: x, top: tip.y } as CSSProperties} aria-hidden="true">
            <strong>{tip.lines[0]}</strong>
            {tip.lines.slice(1).map((l) => (
                <span key={l}>{l}</span>
            ))}
        </div>
    );
}

function useRoving(count: number) {
    const items = useRef<(HTMLElement | null)[]>([]);
    const [at, setAt] = useState(0);
    const onKeyDown = (e: KeyboardEvent) => {
        const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowUp" ? -1 : 0;
        const jump = e.key === "Home" ? 0 : e.key === "End" ? count - 1 : null;
        if (!step && jump === null) return;
        e.preventDefault();
        const next = jump ?? Math.min(count - 1, Math.max(0, at + step));
        setAt(next);
        items.current[next]?.focus();
    };
    const bind = (i: number) => ({
        ref: (el: HTMLElement | null) => {
            items.current[i] = el;
        },
        tabIndex: i === at ? 0 : -1,
        onFocus: () => setAt(i),
    });
    return { onKeyDown, bind };
}

function useWidth<T extends HTMLElement>() {
    const ref = useRef<T>(null);
    const [width, setWidth] = useState(0);
    useEffect(() => {
        const node = ref.current;
        if (!node) return;
        const ro = new ResizeObserver(([e]) => setWidth(Math.round(e.contentRect.width)));
        ro.observe(node);
        return () => ro.disconnect();
    }, []);
    return { ref, width };
}

/** Monotone cubic interpolation (Fritsch and Carlson), so the line never overshoots a point. */
function monotone(pts: [number, number][]): string {
    const n = pts.length;
    if (n < 2) return "";
    const dx: number[] = [];
    const m: number[] = [];
    for (let i = 0; i < n - 1; i++) {
        dx.push(pts[i + 1][0] - pts[i][0]);
        m.push((pts[i + 1][1] - pts[i][1]) / dx[i]);
    }
    const t: number[] = [m[0]];
    for (let i = 1; i < n - 1; i++) t.push(m[i - 1] * m[i] <= 0 ? 0 : (3 * (dx[i - 1] + dx[i])) / ((2 * dx[i] + dx[i - 1]) / m[i - 1] + (dx[i] + 2 * dx[i - 1]) / m[i]));
    t.push(m[n - 2]);
    let d = `M${pts[0][0].toFixed(2)},${pts[0][1].toFixed(2)}`;
    for (let i = 0; i < n - 1; i++) {
        const h = dx[i] / 3;
        d += `C${(pts[i][0] + h).toFixed(2)},${(pts[i][1] + h * t[i]).toFixed(2)} ${(pts[i + 1][0] - h).toFixed(2)},${(pts[i + 1][1] - h * t[i + 1]).toFixed(2)} ${pts[i + 1][0].toFixed(2)},${pts[i + 1][1].toFixed(2)}`;
    }
    return d;
}

function Card({
    className,
    kicker,
    value,
    label,
    delta,
    caption,
    children,
    table,
    cardRef,
}: {
    className: string;
    kicker: string;
    value: ReactNode;
    label: string;
    delta?: ReactNode;
    caption: string;
    children: ReactNode;
    table: ReactNode;
    cardRef?: React.Ref<HTMLDivElement>;
}) {
    return (
        <li className={`metric ${className}`} data-spot>
            <div className="metric-inner" ref={cardRef}>
                <p className="metric-kicker">{kicker}</p>
                <p className="metric-value">
                    <span className="metric-number">{value}</span>
                    <span className="metric-label">{label}</span>
                </p>
                {delta ? <p className="metric-delta">{delta}</p> : null}
                <p className="metric-caption">{caption}</p>
                <div className="metric-plot">{children}</div>
                <div className="sr-only">
                    <table>{table}</table>
                </div>
            </div>
        </li>
    );
}

/* tests per release */

const PLOT_H = 190;
const PAD = { l: 8, r: 18, t: 22, b: 30 };
const Y_MAX = 1600;
const Y_TICKS = [0, 500, 1000, 1500];

function TestsCard() {
    const still = useStill();
    const { ref: seenRef, seen } = useSeen<HTMLDivElement>();
    const { ref: plotRef, width } = useWidth<HTMLDivElement>();
    const { card, tip, show, hide } = useTip();
    const svg = useRef<SVGSVGElement>(null);
    const [p, setP] = useState(0);
    const [focus, setFocus] = useState<number | null>(null);

    useEffect(() => {
        if (!seen) return;
        if (still) {
            setP(1);
            return;
        }
        let frame = 0;
        let start = 0;
        const tick = (now: number) => {
            if (!start) start = now;
            const t = Math.min(1, (now - start - 200) / 1700);
            setP(easeInOut(Math.max(0, t)));
            if (t < 1) frame = requestAnimationFrame(tick);
        };
        frame = requestAnimationFrame(tick);
        return () => cancelAnimationFrame(frame);
    }, [seen, still]);

    const W = Math.max(width, 240);
    const x = (i: number) => PAD.l + (i / (releases.length - 1)) * (W - PAD.l - PAD.r);
    const y = (v: number) => PAD.t + (1 - v / Y_MAX) * (PLOT_H - PAD.t - PAD.b);
    const pts = releases.map((r, i) => [x(i), y(r.tests)] as [number, number]);
    const line = monotone(pts);
    const base = y(0);
    const area = `${line}L${pts[pts.length - 1][0].toFixed(2)},${base}L${pts[0][0].toFixed(2)},${base}Z`;
    const head = PAD.l + p * (W - PAD.l - PAD.r);
    const seg = Math.min(releases.length - 2, Math.floor(p * (releases.length - 1)));
    const u = p * (releases.length - 1) - seg;
    const running = p >= 1 ? releases[releases.length - 1].tests : Math.round(releases[seg].tests + (releases[seg + 1].tests - releases[seg].tests) * u);
    const first = releases[0].tests;
    const last = releases[releases.length - 1].tests;
    const narrow = W < 460;

    const point = (i: number) => {
        const r = releases[i];
        const prev = releases[i - 1];
        setFocus(i);
        if (!svg.current) return;
        show(svg.current, [
            `${fmt.format(r.tests)} tests`,
            `${r.tag}, ${new Date(r.date + "T12:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" })}`,
            ...(prev ? [`+${fmt.format(r.tests - prev.tests)} since ${prev.tag}`] : ["the first release"]),
        ], [x(i), y(r.tests) - 8]);
    };
    const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
        const box = e.currentTarget.getBoundingClientRect();
        const px = e.clientX - box.left;
        const i = Math.round(((px - PAD.l) / (W - PAD.l - PAD.r)) * (releases.length - 1));
        point(Math.min(releases.length - 1, Math.max(0, i)));
    };
    const onKey = (e: KeyboardEvent) => {
        const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (e.key === "Home" || e.key === "End") {
            e.preventDefault();
            point(e.key === "Home" ? 0 : releases.length - 1);
            return;
        }
        if (!step) return;
        e.preventDefault();
        point(Math.min(releases.length - 1, Math.max(0, (focus ?? releases.length - 1) + step)));
    };
    const leave = () => {
        setFocus(null);
        hide();
    };

    return (
        <Card
            className="metric-tests"
            cardRef={card}
            kicker="Tests per release"
            value={fmt.format(seen ? running : first)}
            label={numbers.tests.label}
            delta={
                <>
                    <span className="delta-up" aria-hidden="true">
                        ↑
                    </span>{" "}
                    {(last / first).toFixed(1)}× since {releases[0].tag}
                </>
            }
            caption={numbers.tests.caption}
            table={
                <>
                    <caption>Tests collected at each release</caption>
                    <thead>
                        <tr>
                            <th>Release</th>
                            <th>Date</th>
                            <th>Tests</th>
                        </tr>
                    </thead>
                    <tbody>
                        {releases.map((r) => (
                            <tr key={r.tag}>
                                <td>{r.tag}</td>
                                <td>{r.date}</td>
                                <td>{r.tests}</td>
                            </tr>
                        ))}
                    </tbody>
                </>
            }
        >
            <div ref={seenRef}>
                <div ref={plotRef} className="plot" data-drawn={p >= 1 || undefined}>
                    {width > 0 ? (
                        <svg
                            ref={svg}
                            width={W}
                            height={PLOT_H}
                            viewBox={`0 0 ${W} ${PLOT_H}`}
                            className="chart"
                            tabIndex={0}
                            role="group"
                            aria-label={`Tests per release, from ${first} at ${releases[0].tag} to ${fmt.format(last)} at ${releases[releases.length - 1].tag}. Use the arrow keys to read each release.`}
                            onPointerMove={onMove}
                            onPointerLeave={leave}
                            onKeyDown={onKey}
                            onFocus={() => point(focus ?? releases.length - 1)}
                            onBlur={leave}
                        >
                            <defs>
                                <linearGradient id="tests-wash" x1="0" y1="0" x2="0" y2="1">
                                    <stop offset="0" stopColor="var(--chart-accent)" stopOpacity="0.22" />
                                    <stop offset="1" stopColor="var(--chart-accent)" stopOpacity="0" />
                                </linearGradient>
                                <clipPath id="tests-clip">
                                    <rect x="0" y="0" width={Math.max(0, head)} height={PLOT_H} />
                                </clipPath>
                            </defs>
                            {Y_TICKS.map((t) => (
                                <g key={t} className="grid">
                                    <line x1={PAD.l} x2={W - PAD.r} y1={y(t)} y2={y(t)} />
                                    {t > 0 ? (
                                        <text x={PAD.l} y={y(t) - 6}>
                                            {fmt.format(t)}
                                        </text>
                                    ) : null}
                                </g>
                            ))}
                            <g clipPath="url(#tests-clip)">
                                <path d={area} fill="url(#tests-wash)" />
                                <path d={line} className="chart-line" />
                            </g>
                            {focus !== null ? <line className="crosshair" x1={x(focus)} x2={x(focus)} y1={PAD.t - 8} y2={base} /> : null}
                            {pts.map(([px, py], i) => (
                                <circle
                                    key={releases[i].tag}
                                    cx={px}
                                    cy={py}
                                    r={focus === i || i === pts.length - 1 ? 5 : 3.5}
                                    className="chart-dot"
                                    data-on={head >= px - 1 || undefined}
                                    data-focus={focus === i || undefined}
                                />
                            ))}
                            <text className="end-label" x={pts[0][0] + 4} y={pts[0][1] - 10} data-on={p > 0.02 || undefined}>
                                {first}
                            </text>
                            <text className="end-label end-label-strong" x={pts[pts.length - 1][0] - 4} y={pts[pts.length - 1][1] - 12} textAnchor="end" data-on={p >= 1 || undefined}>
                                {fmt.format(last)}
                            </text>
                            {releases.map((r, i) =>
                                !narrow || i === 0 || i === 3 || i === releases.length - 1 ? (
                                    <text
                                        key={r.tag}
                                        className="axis-label"
                                        x={x(i)}
                                        y={PLOT_H - 8}
                                        textAnchor={i === 0 ? "start" : i === releases.length - 1 ? "end" : "middle"}
                                        data-focus={focus === i || undefined}
                                    >
                                        {narrow ? r.tag.replace(/\.0$/, "") : r.tag}
                                    </text>
                                ) : null,
                            )}
                        </svg>
                    ) : null}
                </div>
            </div>
            <TipBox tip={tip} />
        </Card>
    );
}

/* backends */

function BackendsCard() {
    const { ref, seen } = useSeen<HTMLDivElement>();
    const { card, tip, show, hide } = useTip();
    const roving = useRoving(backends.length);
    let n = 0;
    return (
        <Card
            className="metric-backends"
            cardRef={card}
            kicker="Judge backends by kind"
            value={backends.length}
            label={numbers.backends.label}
            caption={numbers.backends.caption}
            table={
                <>
                    <caption>Judge backends by kind</caption>
                    <thead>
                        <tr>
                            <th>Spec</th>
                            <th>Backend</th>
                            <th>Kind</th>
                        </tr>
                    </thead>
                    <tbody>
                        {backends.map((b) => (
                            <tr key={b.spec}>
                                <td>{b.spec}:</td>
                                <td>{b.name}</td>
                                <td>{backendKinds.find((k) => k.kind === b.kind)?.label}</td>
                            </tr>
                        ))}
                    </tbody>
                </>
            }
        >
            <div ref={ref}>
                <div className="units" data-seen={seen || undefined} onPointerLeave={hide} onKeyDown={roving.onKeyDown} role="group" aria-label="Judge backends, use the arrow keys to read each one">
                    {backendKinds.map((k) => {
                        const items = backends.filter((b) => b.kind === k.kind);
                        return (
                            <div key={k.kind} className="unit-row">
                                <span className="unit-name">{k.label}</span>
                                <span className="unit-cubes">
                                    {items.map((b) => {
                                        const i = n++;
                                        const local = b.kind === "local" || b.kind === "process";
                                        const say = (e: { currentTarget: Element }) =>
                                            show(e.currentTarget, [b.name, `${b.spec}:model`, local ? "runs on your machine" : k.label.toLowerCase()]);
                                        const { onFocus, ...rove } = roving.bind(i);
                                        return (
                                            <span
                                                key={b.spec}
                                                {...rove}
                                                className="unit-cube"
                                                data-lit={local || undefined}
                                                style={{ "--i": i } as CSSProperties}
                                                role="img"
                                                aria-label={`${b.name}, ${k.label}`}
                                                onPointerEnter={say}
                                                onFocus={(e) => {
                                                    onFocus();
                                                    say(e);
                                                }}
                                                onBlur={hide}
                                            >
                                                <Mark size={22} />
                                            </span>
                                        );
                                    })}
                                </span>
                                <span className="unit-count">{items.length}</span>
                            </div>
                        );
                    })}
                </div>
            </div>
            <p className="legend">
                <span className="legend-key legend-lit" aria-hidden="true" />
                Runs on your machine
                <span className="legend-key" aria-hidden="true" />
                Elsewhere
            </p>
            <TipBox tip={tip} />
        </Card>
    );
}

/* graders */

function GradersCard() {
    const { ref, seen } = useSeen<HTMLDivElement>();
    const { card, tip, show, hide } = useTip();
    const roving = useRoving(graders.groups.reduce((s, g) => s + g.items.length, 0));
    let n = 0;
    return (
        <Card
            className="metric-graders"
            cardRef={card}
            kicker="Graders by how they ask"
            value={graders.groups.reduce((s, g) => s + g.items.length, 0)}
            label={numbers.graders.label}
            caption={numbers.graders.caption}
            table={
                <>
                    <caption>Graders and their judge calls</caption>
                    <thead>
                        <tr>
                            <th>Grader</th>
                            <th>Group</th>
                            <th>Judge calls</th>
                        </tr>
                    </thead>
                    <tbody>
                        {graders.groups.flatMap((g) =>
                            g.items.map((it) => (
                                <tr key={it.name}>
                                    <td>{it.name}</td>
                                    <td>{g.label}</td>
                                    <td>{it.calls}</td>
                                </tr>
                            )),
                        )}
                    </tbody>
                </>
            }
        >
            <div ref={ref}>
                <div className="elements" data-seen={seen || undefined} onPointerLeave={hide} onKeyDown={roving.onKeyDown}>
                    {graders.groups.map((g) => (
                        <div key={g.label} className="element-group" data-panel={g.label === "Panels" || undefined}>
                            <span className="element-group-label">
                                {g.label}
                                <span>{g.items.length}</span>
                            </span>
                            <span className="element-row">
                                {g.items.map((it) => {
                                    const i = n++;
                                    const say = (e: { currentTarget: Element }) => show(e.currentTarget, [it.name, it.calls]);
                                    const { onFocus, ...rove } = roving.bind(i);
                                    return (
                                        <a
                                            key={it.name}
                                            {...rove}
                                            href="#graders"
                                            className="element"
                                            data-sound="card"
                                            style={{ "--i": i } as CSSProperties}
                                            aria-label={`${it.name}: ${it.calls}`}
                                            onPointerEnter={say}
                                            onFocus={(e) => {
                                                onFocus();
                                                say(e);
                                            }}
                                            onBlur={hide}
                                        >
                                            <span className="element-n">{String(i + 1).padStart(2, "0")}</span>
                                            <GraderGlyph glyph={it.glyph} size={30} />
                                            <span className="element-name">{it.name}</span>
                                        </a>
                                    );
                                })}
                            </span>
                        </div>
                    ))}
                </div>
            </div>
            <TipBox tip={tip} />
        </Card>
    );
}

/* models */

const STACK = 3;

function ModelsCard() {
    const { ref, seen } = useSeen<HTMLDivElement>();
    const { card, tip, show, hide } = useTip();
    const [focus, setFocus] = useState<number | null>(null);
    const tiles = useRef<(HTMLSpanElement | null)[]>([]);

    const bins = useMemo(
        () =>
            sizeBins.map((b) => ({
                ...b,
                items: models.filter((m) => m[1] >= b.lo && m[1] < b.hi).sort((a, b2) => a[1] - b2[1]),
            })),
        [],
    );
    const order = useMemo(() => bins.flatMap((b) => b.items), [bins]);
    const tallest = Math.max(...bins.map((b) => Math.ceil(b.items.length / STACK)));
    const judges = models.filter((m) => m[2] === "judge").length;

    const describe = (m: Model): [string, ...string[]] => [
        m[0],
        `${m[1] < 1 ? m[1].toFixed(m[1] < 0.2 ? 3 : 2) : m[1].toFixed(1)}B parameters, released ${m[3]}`,
        m[2] === "judge" ? "tuned to judge" : "chat model",
    ];
    const pick = (i: number) => {
        const el = tiles.current[i];
        if (!el) return;
        setFocus(i);
        show(el, describe(order[i]));
    };
    const onKey = (e: KeyboardEvent) => {
        const step = e.key === "ArrowRight" || e.key === "ArrowUp" ? 1 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -1 : 0;
        if (!step) return;
        e.preventDefault();
        pick(Math.min(order.length - 1, Math.max(0, (focus ?? -1) + step)));
    };

    let k = 0;
    return (
        <Card
            className="metric-models"
            cardRef={card}
            kicker="Models by size"
            value={models.length}
            label={numbers.models.label}
            caption={numbers.models.caption}
            table={
                <>
                    <caption>Small models with notes, by size</caption>
                    <thead>
                        <tr>
                            <th>Model</th>
                            <th>Billions of parameters</th>
                            <th>Kind</th>
                        </tr>
                    </thead>
                    <tbody>
                        {order.map((m) => (
                            <tr key={m[0]}>
                                <td>{m[0]}</td>
                                <td>{m[1]}</td>
                                <td>{m[2] === "judge" ? "tuned to judge" : "chat"}</td>
                            </tr>
                        ))}
                    </tbody>
                </>
            }
        >
            <div ref={ref}>
                <div
                    className="waffle"
                    data-seen={seen || undefined}
                    style={{ "--rows": tallest } as CSSProperties}
                    tabIndex={0}
                    role="group"
                    aria-label={`${models.length} models in ${sizeBins.length} size bins, ${judges} tuned to judge. Use the arrow keys to read each model.`}
                    onKeyDown={onKey}
                    onFocus={(e) => {
                        if (e.target === e.currentTarget) pick(focus ?? 0);
                    }}
                    onBlur={() => {
                        setFocus(null);
                        hide();
                    }}
                    onPointerLeave={() => {
                        setFocus(null);
                        hide();
                    }}
                >
                    {bins.map((b, col) => (
                        <div key={b.label} className="waffle-col">
                            <span className="waffle-count">{b.items.length}</span>
                            <span className="waffle-stack" style={{ "--col": col } as CSSProperties}>
                                {b.items.map((m, j) => {
                                    const i = k++;
                                    return (
                                        <span
                                            key={m[0]}
                                            ref={(el) => {
                                                tiles.current[i] = el;
                                            }}
                                            className="waffle-tile"
                                            data-judge={m[2] === "judge" || undefined}
                                            data-focus={focus === i || undefined}
                                            style={{ "--j": j, "--col": col } as CSSProperties}
                                            onPointerEnter={() => pick(i)}
                                        />
                                    );
                                })}
                            </span>
                            <span className="waffle-label">{b.label}</span>
                        </div>
                    ))}
                </div>
            </div>
            <p className="legend">
                <span className="legend-key legend-square" aria-hidden="true" />
                Chat model
                <span className="legend-key legend-square legend-lit" aria-hidden="true" />
                Tuned to judge
            </p>
            <TipBox tip={tip} />
        </Card>
    );
}

export function Numbers() {
    return (
        <section className="section numbers" aria-labelledby="numbers-title">
            <div className="wrap">
                <SectionHead id="numbers-title" kicker={numbers.kicker} title={numbers.title} lead={numbers.lead} />
                <ul className="metrics" role="list">
                    <TestsCard />
                    <BackendsCard />
                    <GradersCard />
                    <ModelsCard />
                </ul>
                <p className="below">
                    <ArrowLink href={numbers.more.href}>{numbers.more.label}</ArrowLink>
                </p>
            </div>
        </section>
    );
}
