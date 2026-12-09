import { Fragment, useEffect } from "react";
import { faq, links } from "../content";
import { play } from "../lib/sound";
import { SectionHead } from "./ui";

const anchor = (id: string) => `faq-${id}`;

function Answer({ text }: { text: string }) {
    return (
        <>
            {text.split("`").map((part, i) => (i % 2 ? <code key={i}>{part}</code> : <Fragment key={i}>{part}</Fragment>))}
        </>
    );
}

function openFromHash() {
    const id = decodeURIComponent(location.hash.slice(1));
    if (!id.startsWith("faq-")) return;
    const el = document.getElementById(id);
    if (el instanceof HTMLDetailsElement) {
        el.open = true;
        el.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    }
}

export function Faq() {
    useEffect(() => {
        openFromHash();
        window.addEventListener("hashchange", openFromHash);
        return () => window.removeEventListener("hashchange", openFromHash);
    }, []);

    return (
        <section className="section faq-section" id="faq" aria-labelledby="faq-title">
            <div className="wrap faq-layout">
                <div className="faq-side">
                    <SectionHead id="faq-title" kicker={faq.kicker} title={faq.title} align="start" />
                    <p className="faq-more">
                        The <a href={links.docs}>docs</a> go further, and the <a href={links.issues}>issues</a> are open.
                    </p>
                </div>
                <div className="faq-list">
                    {faq.items.map((item, i) => (
                        <details key={item.id} id={anchor(item.id)} className="faq">
                            <summary onClick={(e) => play((e.currentTarget.parentElement as HTMLDetailsElement).open ? "close" : "open")}>
                                <span className="faq-num" aria-hidden="true">
                                    {String(i + 1).padStart(2, "0")}
                                </span>
                                <span className="faq-q">{item.q}</span>
                                <span className="faq-plus" aria-hidden="true" />
                            </summary>
                            <div className="faq-body">
                                <p>
                                    <Answer text={item.a} />
                                </p>
                                <div className="faq-foot">
                                    {item.more ? (
                                        <a className="faq-link" href={item.more.href}>
                                            {item.more.label}
                                            <span aria-hidden="true">→</span>
                                        </a>
                                    ) : null}
                                    <a className="faq-anchor" href={`#${anchor(item.id)}`} aria-label={`Link to “${item.q}”`}>
                                        #
                                    </a>
                                </div>
                            </div>
                        </details>
                    ))}
                </div>
            </div>
        </section>
    );
}
