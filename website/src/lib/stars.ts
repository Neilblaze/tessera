import { useEffect, useState } from "react";
import { REPO } from "../content";

const API = REPO.replace("https://github.com/", "https://api.github.com/repos/");
const KEY = "tessera-stars";
// one check an hour per visitor, far inside the 60 calls an hour GitHub allows without a token
const FRESH = 60 * 60 * 1000;

type Saved = { n: number | null; at: number };

const count = (v: unknown): number | null => {
    const n = typeof v === "string" && v.trim() !== "" ? Number(v) : v;
    return typeof n === "number" && Number.isSafeInteger(n) && n >= 0 ? n : null;
};

const BUILT = count(import.meta.env.VITE_STARS);

function load(): Saved | null {
    try {
        const s: unknown = JSON.parse(localStorage.getItem(KEY) ?? "null");
        if (!s || typeof s !== "object" || !("at" in s) || typeof s.at !== "number") return null;
        return { n: "n" in s ? count(s.n) : null, at: s.at };
    } catch {
        return null;
    }
}

function save(n: number | null) {
    try {
        localStorage.setItem(KEY, JSON.stringify({ n, at: Date.now() } satisfies Saved));
    } catch {
        // storage can be blocked, the page then asks again next time
    }
}

/** The last count this browser saw, else the build's, refreshed at most hourly. Null while unknown. */
export function useStars(): number | null {
    const [stars, setStars] = useState(() => load()?.n ?? BUILT);

    useEffect(() => {
        const saved = load();
        if (saved && Date.now() - saved.at < FRESH) return;
        const ask = new AbortController();
        fetch(API, { signal: ask.signal, headers: { Accept: "application/vnd.github+json" } })
            .then((r) => (r.ok ? r.json() : null))
            .then((body: unknown) => {
                const n = body && typeof body === "object" && "stargazers_count" in body ? count(body.stargazers_count) : null;
                // a miss is saved too, keeping the last good count, so a private or rate
                // limited repository isn't asked on every load
                save(n ?? saved?.n ?? null);
                if (n !== null) setStars(n);
            })
            .catch(() => {
            });
        return () => ask.abort();
    }, []);

    return stars;
}

/** 999, then 1k, 1.2k, 12.3k and 123k, rounded down so the count is never overstated. */
export function formatStars(n: number): string {
    if (n < 1000) return String(n);
    const k = n / 1000;
    return `${k < 100 ? Math.floor(k * 10) / 10 : Math.floor(k)}k`;
}
