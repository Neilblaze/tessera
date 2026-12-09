import { useEffect, useRef } from "react";
import { footer } from "../content";
import { mountGlyphs } from "../lib/glyphs";
import { isStill } from "../lib/motion";
import { Lockup } from "./brand";

function Signature() {
    const canvas = useRef<HTMLCanvasElement>(null);
    useEffect(() => {
        const node = canvas.current;
        if (!node) return;
        return mountGlyphs(node, { still: isStill() });
    }, []);
    return (
        <div className="footer-sign" aria-hidden="true">
            <canvas ref={canvas} />
        </div>
    );
}

export function Footer() {
    return (
        <footer className="site-footer">
            <div className="wrap footer-top">
                <div className="footer-brand">
                    <a className="brand" href={import.meta.env.BASE_URL} aria-label="tessera, home">
                        <Lockup size={24} />
                    </a>
                </div>
                <nav className="footer-groups" aria-label="Footer">
                    {footer.groups.map((g) => (
                        <div key={g.label} className="footer-group">
                            <p className="footer-group-label">{g.label}</p>
                            <ul role="list">
                                {g.links.map((l) => (
                                    <li key={l.label}>
                                        <a href={l.href}>{l.label}</a>
                                    </li>
                                ))}
                            </ul>
                        </div>
                    ))}
                </nav>
            </div>
            <Signature />
            <div className="wrap footer-fine">
                <p>{footer.copyright}</p>
                <p>
                    <a href={footer.license.href}>{footer.license.label}</a>
                    <span aria-hidden="true"> · </span>
                    <a href={footer.conduct.href}>{footer.conduct.label}</a>
                    <span aria-hidden="true"> · </span>
                    <a href={footer.notices.href}>{footer.notices.label}</a>
                </p>
            </div>
        </footer>
    );
}
