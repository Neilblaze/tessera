import type { StartLine, StartStep } from "../content";

// A scripted session as a pure function of elapsed time, so pausing, skipping and replaying only pick a time.

const LEAD = 450; // before the first keystroke
const ENTER = 260; // from the last keystroke to the command starting
const GAP = 420; // from one command's last line to the next command
const TYPING = 1100; // the longest a command takes to type
const FILL = 1250; // how long a large layer takes to pull
const TAIL = 200;

// smaller layers land complete, as they do in Ollama
const LARGE = 1_000_000;

type LineTime = { at: number; done: number };
type StepTime = { start: number; keys: number[]; enter: number; lines: LineTime[]; end: number };

export type StepFrame = {
    typed: number;
    shown: number;
    caret: { at: "cmd" | number; blink: boolean } | null;
    fill: (i: number) => number;
    spin: (i: number) => number | null;
};

export type Session = { total: number; frame: (t: number) => StepFrame[] };

// a small fixed hash, so the rhythm of the typing is the same on every visit
const jitter = (i: number, salt: number) => {
    let h = (i + 1) * 374761393 + salt * 668265263;
    h = (h ^ (h >>> 13)) * 1274126177;
    return ((h ^ (h >>> 16)) >>> 0) / 4294967295;
};

export function makeSession(steps: StartStep[]): Session {
    const times: StepTime[] = [];
    let clock = LEAD;
    steps.forEach((step, s) => {
        const start = clock;
        const pace = Math.min(34, TYPING / step.cmd.length);
        const keys: number[] = [];
        for (let i = 0; i < step.cmd.length; i++) {
            const ch = step.cmd[i];
            clock += pace * (0.55 + jitter(i, s) * 0.9) + (ch === " " ? pace * 0.8 : 0);
            keys.push(clock);
        }
        const enter = clock + ENTER;
        let last = enter + step.wait;
        const lines = step.out.map((line, i) => {
            const at = i === 0 ? last : last + (line.after ?? 60);
            const done = "pull" in line && line.bytes >= LARGE ? at + FILL : at;
            last = done;
            return { at, done };
        });
        times.push({ start, keys, enter, lines, end: last });
        clock = last + GAP;
    });
    const total = clock - GAP + TAIL;

    const frame = (t: number): StepFrame[] => {
        const live = times.findIndex((s) => t < s.end);
        return steps.map((step, s) => {
            const time = times[s];
            const typed = time.keys.filter((k) => k <= t).length;
            const shown = time.lines.filter((l) => l.at <= t).length;
            const fill = (i: number) => {
                const l = time.lines[i];
                if (l.done === l.at) return 1;
                const p = Math.min(1, Math.max(0, (t - l.at) / (l.done - l.at)));
                return 1 - Math.pow(1 - p, 1.35);
            };
            const spinning = (i: number) => {
                const line = step.out[i];
                if (!("text" in line) || !line.spin || t < time.lines[i].at) return false;
                const next = time.lines[i + 1];
                return next ? t < next.at : t < time.end;
            };
            const spin = (i: number) => (spinning(i) ? Math.floor((t - time.lines[i].at) / 100) % 10 : null);

            let caret: StepFrame["caret"] = null;
            if (s === live) {
                if (t < time.enter) {
                    const typing = t >= time.keys[0] - 40 && typed < time.keys.length;
                    caret = { at: "cmd", blink: !typing };
                } else if (shown < step.out.length) {
                    // only while a command works in silence; Ollama hides it while drawing
                    const busy = step.out.some((_, i) => spinning(i)) || time.lines.some((_, i) => i < shown && fill(i) < 1);
                    const silent = shown === 0 || (step.out[shown].after ?? 60) >= 250;
                    if (!busy && silent) caret = { at: shown, blink: false };
                }
            }
            return { typed, shown, caret, fill, spin };
        });
    };

    return { total, frame };
}

const SPINNER = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

export const spinner = (i: number) => SPINNER[i];

// as Ollama's format.HumanBytes, in powers of a thousand
function human(b: number): string {
    const units: [number, string][] = [
        [1e12, "TB"],
        [1e9, "GB"],
        [1e6, "MB"],
        [1e3, "KB"],
    ];
    const unit = units.find(([size]) => b >= size);
    if (!unit) return `${Math.floor(b)} B`;
    const v = b / unit[0];
    if (v >= 10) return `${Math.floor(v)} ${unit[1]}`;
    return v !== Math.trunc(v) ? `${v.toFixed(1)} ${unit[1]}` : `${v} ${unit[1]}`;
}

// as Go prints a duration rounded to the second
function duration(seconds: number): string {
    const s = Math.round(seconds);
    if (s < 60) return `${s}s`;
    return `${Math.floor(s / 60)}m${s % 60}s`;
}

export const BAR = 16; // the cells Ollama gives the bar on an 80 column terminal

/** One of Ollama's pull lines, split around the bar, which CSS draws. */
export function pullLine(line: Extract<StartLine, { pull: string }>, fill: number) {
    const pct = Math.floor(fill * 100);
    const head = `pulling ${line.pull}... ${String(pct).padStart(3)}%`;
    const cells = Math.floor((BAR * pct) / 100);
    if (fill >= 1) return { head, cells, tail: human(line.bytes).padStart(6) };
    const rate = 88e6 + Math.sin(fill * 19) * 7e6;
    const now = human(line.bytes * fill).padStart(6);
    const left = duration((line.bytes * (1 - fill)) / rate);
    return { head, cells, tail: `${now}/${human(line.bytes).padStart(6)}  ${human(rate).padStart(6)}/s  ${left.padStart(6)}` };
}
