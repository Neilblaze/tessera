import type { ReactNode } from "react";
import type { GraderGlyph as Kind } from "../content";

const C = ({ x, y, s = 6, fill }: { x: number; y: number; s?: number; fill?: number }) => (
    <>
        {fill ? <rect className="g-fill" x={x} y={y + s * (1 - fill)} width={s} height={s * fill} rx={1} /> : null}
        <rect className="g-crit" x={x} y={y} width={s} height={s} rx={1.4} />
    </>
);
const J = ({ x, y, r = 3.2 }: { x: number; y: number; r?: number }) => <circle className="g-judge" cx={x} cy={y} r={r} />;
const L = ({ d, dashed }: { d: string; dashed?: boolean }) => <path className={dashed ? "g-call g-dashed" : "g-call"} d={d} />;

const GLYPHS: Record<Kind, ReactNode> = {
    per: (
        <>
            <C x={3} y={4} />
            <C x={3} y={13} />
            <C x={3} y={22} />
            <L d="M10.5 7L22.6 15M10.5 16H22.6M10.5 25L22.6 17" />
            <J x={26} y={16} />
        </>
    ),
    batch: (
        <>
            <C x={3} y={4} />
            <C x={3} y={13} />
            <C x={3} y={22} />
            <path className="g-call" d="M11.5 4.5h1.6v23h-1.6M13.1 16h9.5" />
            <J x={26} y={16} />
        </>
    ),
    holistic: (
        <>
            <rect className="g-crit" x={3} y={5} width={13} height={22} rx={2} />
            <path className="g-tick" d="M6.5 10.5h6M6.5 16h6M6.5 21.5h6" />
            <L d="M16.5 16h6.1" />
            <J x={26} y={16} />
        </>
    ),
    logprob: (
        <>
            <C x={3} y={4} fill={0.85} />
            <C x={3} y={13} fill={0.3} />
            <C x={3} y={22} fill={0.6} />
            <L d="M10.5 7L22.6 15M10.5 16H22.6M10.5 25L22.6 17" />
            <J x={26} y={16} />
        </>
    ),
    decision: (
        <>
            {[0, 1, 2, 3].flatMap((r) =>
                [0, 1, 2, 3].map((c) => <rect key={`${r}${c}`} className="g-crit g-crit-sm" x={3 + c * 3.6} y={9 + r * 3.6} width={2.6} height={2.6} rx={0.5} />),
            )}
            <path className="g-call" d="M17.4 8v16M17.4 16h5.2" />
            <J x={26} y={16} />
        </>
    ),
    jury: (
        <>
            <C x={3} y={13} />
            <L d="M10.5 15L22.8 7M10.5 16H22.4M10.5 17L22.8 25" />
            <J x={25.5} y={6} r={2.7} />
            <J x={25.5} y={16} r={2.7} />
            <J x={25.5} y={26} r={2.7} />
        </>
    ),
    cascade: (
        <>
            <C x={2} y={13} />
            <L d="M9 16h4.2" />
            <J x={15.6} y={16} r={2.4} />
            <L d="M18.6 16h2.8" dashed />
            <J x={26} y={16} r={4.2} />
        </>
    ),
    debate: (
        <>
            <J x={6.5} y={8} r={3} />
            <J x={25.5} y={8} r={3} />
            <path className="g-call" d="M10.5 6.2Q16 2.8 21.5 6.2M21.5 9.8Q16 13.2 10.5 9.8" />
            <L d="M8 12l5.6 9.4M24 12l-5.6 9.4" />
            <C x={13} y={22} />
        </>
    ),
};

export function GraderGlyph({ glyph, size = 32 }: { glyph: Kind; size?: number }) {
    return (
        <svg className={`glyph glyph-${glyph}`} width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
            {GLYPHS[glyph]}
        </svg>
    );
}
