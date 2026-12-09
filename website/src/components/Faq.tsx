import { faq, links } from "../content";
import { play } from "../lib/sound";
import { SectionHead } from "./ui";

export function Faq() {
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
                    {faq.items.map((item) => (
                        <details key={item.q} className="faq">
                            <summary onClick={(e) => play((e.currentTarget.parentElement as HTMLDetailsElement).open ? "close" : "open")}>
                                <span>{item.q}</span>
                                <span className="faq-plus" aria-hidden="true" />
                            </summary>
                            <div className="faq-body">
                                <p>{item.a}</p>
                            </div>
                        </details>
                    ))}
                </div>
            </div>
        </section>
    );
}
