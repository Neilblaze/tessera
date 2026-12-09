import type { CSSProperties } from "react";
import { integrations } from "../content";
import { AgentsPanel } from "./Agents";
import { Brand, Icon, SectionHead } from "./ui";

export function Integrations() {
    return (
        <section className="section integrations" id="integrations" aria-labelledby="integrations-title">
            <div className="wrap">
                <SectionHead id="integrations-title" index="04" kicker={integrations.kicker} title={integrations.title} lead={integrations.lead} />
                <ul className="fits" role="list">
                    {integrations.items.map((it, i) => (
                        <li key={it.name} style={{ "--i": i } as CSSProperties}>
                            <a className="fit" href={it.href} data-spot data-sound="card">
                                <span className="fit-mark" aria-hidden="true">
                                    <Brand name={it.icon} size={20} />
                                </span>
                                <span className="fit-name">{it.name}</span>
                                <span className="fit-body">{it.body}</span>
                                <span className="fit-go" aria-hidden="true">
                                    <Icon name="arrow" size={14} />
                                </span>
                            </a>
                        </li>
                    ))}
                </ul>
                <AgentsPanel />
            </div>
        </section>
    );
}
