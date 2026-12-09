import { useId, useSyncExternalStore, type CSSProperties, type KeyboardEvent } from "react";
import { agents, type Agent, type AgentMark } from "../content";
import { play } from "../lib/sound";
import { Brand, Command, Icon } from "./ui";

// Claude, Gemini, Copilot and Zed from Simple Icons (CC0), the OpenAI mark from Bootstrap Icons (MIT).
const PATHS: Record<Exclude<AgentMark, "mcp">, { d: string; box: number }> = {
    claude: { box: 24, d: "m4.7144 15.9555 4.7174-2.6471.079-.2307-.079-.1275h-.2307l-.7893-.0486-2.6956-.0729-2.3375-.0971-2.2646-.1214-.5707-.1215-.5343-.7042.0546-.3522.4797-.3218.686.0608 1.5179.1032 2.2767.1578 1.6514.0972 2.4468.255h.3886l.0546-.1579-.1336-.0971-.1032-.0972L6.973 9.8356l-2.55-1.6879-1.3356-.9714-.7225-.4918-.3643-.4614-.1578-1.0078.6557-.7225.8803.0607.2246.0607.8925.686 1.9064 1.4754 2.4893 1.8336.3643.3035.1457-.1032.0182-.0728-.164-.2733-1.3539-2.4467-1.445-2.4893-.6435-1.032-.17-.6194c-.0607-.255-.1032-.4674-.1032-.7285L6.287.1335 6.6997 0l.9957.1336.419.3642.6192 1.4147 1.0018 2.2282 1.5543 3.0296.4553.8985.2429.8318.091.255h.1579v-.1457l.1275-1.706.2368-2.0947.2307-2.6957.0789-.7589.3764-.9107.7468-.4918.5828.2793.4797.686-.0668.4433-.2853 1.8517-.5586 2.9021-.3643 1.9429h.2125l.2429-.2429.9835-1.3053 1.6514-2.0643.7286-.8196.85-.9046.5464-.4311h1.0321l.759 1.1293-.34 1.1657-1.0625 1.3478-.8804 1.1414-1.2628 1.7-.7893 1.36.0729.1093.1882-.0183 2.8535-.607 1.5421-.2794 1.8396-.3157.8318.3886.091.3946-.3278.8075-1.967.4857-2.3072.4614-3.4364.8136-.0425.0304.0486.0607 1.5482.1457.6618.0364h1.621l3.0175.2247.7892.522.4736.6376-.079.4857-1.2142.6193-1.6393-.3886-3.825-.9107-1.3113-.3279h-.1822v.1093l1.0929 1.0686 2.0035 1.8092 2.5075 2.3314.1275.5768-.3218.4554-.34-.0486-2.2039-1.6575-.85-.7468-1.9246-1.621h-.1275v.17l.4432.6496 2.3436 3.5214.1214 1.0807-.17.3521-.6071.2125-.6679-.1214-1.3721-1.9246L14.38 17.959l-1.1414-1.9428-.1397.079-.674 7.2552-.3156.3703-.7286.2793-.6071-.4614-.3218-.7468.3218-1.4753.3886-1.9246.3157-1.53.2853-1.9004.17-.6314-.0121-.0425-.1397.0182-1.4328 1.9672-2.1796 2.9446-1.7243 1.8456-.4128.164-.7164-.3704.0667-.6618.4008-.5889 2.386-3.0357 1.4389-1.882.929-1.0868-.0062-.1579h-.0546l-6.3385 4.1164-1.1293.1457-.4857-.4554.0608-.7467.2307-.2429 1.9064-1.3114Z" },
    openai: { box: 16, d: "M14.949 6.547a3.94 3.94 0 0 0-.348-3.273 4.11 4.11 0 0 0-4.4-1.934A4.1 4.1 0 0 0 8.423.2 4.15 4.15 0 0 0 6.305.086a4.1 4.1 0 0 0-1.891.948 4.04 4.04 0 0 0-1.158 1.753 4.1 4.1 0 0 0-1.563.679A4 4 0 0 0 .554 4.72a3.99 3.99 0 0 0 .502 4.731 3.94 3.94 0 0 0 .346 3.274 4.11 4.11 0 0 0 4.402 1.933c.382.425.852.764 1.377.995.526.231 1.095.35 1.67.346 1.78.002 3.358-1.132 3.901-2.804a4.1 4.1 0 0 0 1.563-.68 4 4 0 0 0 1.14-1.253 3.99 3.99 0 0 0-.506-4.716m-6.097 8.406a3.05 3.05 0 0 1-1.945-.694l.096-.054 3.23-1.838a.53.53 0 0 0 .265-.455v-4.49l1.366.778q.02.011.025.035v3.722c-.003 1.653-1.361 2.992-3.037 2.996m-6.53-2.75a2.95 2.95 0 0 1-.36-2.01l.095.057L5.29 12.09a.53.53 0 0 0 .527 0l3.949-2.246v1.555a.05.05 0 0 1-.022.041L6.473 13.3c-1.454.826-3.311.335-4.15-1.098m-.85-6.94A3.02 3.02 0 0 1 3.07 3.949v3.785a.51.51 0 0 0 .262.451l3.93 2.237-1.366.779a.05.05 0 0 1-.048 0L2.585 9.342a2.98 2.98 0 0 1-1.113-4.094zm11.216 2.571L8.747 5.576l1.362-.776a.05.05 0 0 1 .048 0l3.265 1.86a3 3 0 0 1 1.173 1.207 2.96 2.96 0 0 1-.27 3.2 3.05 3.05 0 0 1-1.36.997V8.279a.52.52 0 0 0-.276-.445m1.36-2.015-.097-.057-3.226-1.855a.53.53 0 0 0-.53 0L6.249 6.153V4.598a.04.04 0 0 1 .019-.04L9.533 2.7a3.07 3.07 0 0 1 3.257.139c.474.325.843.778 1.066 1.303.223.526.289 1.103.191 1.664zM5.503 8.575 4.139 7.8a.05.05 0 0 1-.026-.037V4.049c0-.57.166-1.127.476-1.607s.752-.864 1.275-1.105a3.08 3.08 0 0 1 3.234.41l-.096.054-3.23 1.838a.53.53 0 0 0-.265.455zm.742-1.577 1.758-1 1.762 1v2l-1.755 1-1.762-1z" },
    gemini: { box: 24, d: "M11.04 19.32Q12 21.51 12 24q0-2.49.93-4.68.96-2.19 2.58-3.81t3.81-2.55Q21.51 12 24 12q-2.49 0-4.68-.93a12.3 12.3 0 0 1-3.81-2.58 12.3 12.3 0 0 1-2.58-3.81Q12 2.49 12 0q0 2.49-.96 4.68-.93 2.19-2.55 3.81a12.3 12.3 0 0 1-3.81 2.58Q2.49 12 0 12q2.49 0 4.68.96 2.19.93 3.81 2.55t2.55 3.81" },
    copilot: { box: 24, d: "M23.922 16.997C23.061 18.492 18.063 22.02 12 22.02 5.937 22.02.939 18.492.078 16.997A.641.641 0 0 1 0 16.741v-2.869a.883.883 0 0 1 .053-.22c.372-.935 1.347-2.292 2.605-2.656.167-.429.414-1.055.644-1.517a10.098 10.098 0 0 1-.052-1.086c0-1.331.282-2.499 1.132-3.368.397-.406.89-.717 1.474-.952C7.255 2.937 9.248 1.98 11.978 1.98c2.731 0 4.767.957 6.166 2.093.584.235 1.077.546 1.474.952.85.869 1.132 2.037 1.132 3.368 0 .368-.014.733-.052 1.086.23.462.477 1.088.644 1.517 1.258.364 2.233 1.721 2.605 2.656a.841.841 0 0 1 .053.22v2.869a.641.641 0 0 1-.078.256Zm-11.75-5.992h-.344a4.359 4.359 0 0 1-.355.508c-.77.947-1.918 1.492-3.508 1.492-1.725 0-2.989-.359-3.782-1.259a2.137 2.137 0 0 1-.085-.104L4 11.746v6.585c1.435.779 4.514 2.179 8 2.179 3.486 0 6.565-1.4 8-2.179v-6.585l-.098-.104s-.033.045-.085.104c-.793.9-2.057 1.259-3.782 1.259-1.59 0-2.738-.545-3.508-1.492a4.359 4.359 0 0 1-.355-.508Zm2.328 3.25c.549 0 1 .451 1 1v2c0 .549-.451 1-1 1-.549 0-1-.451-1-1v-2c0-.549.451-1 1-1Zm-5 0c.549 0 1 .451 1 1v2c0 .549-.451 1-1 1-.549 0-1-.451-1-1v-2c0-.549.451-1 1-1Zm3.313-6.185c.136 1.057.403 1.913.878 2.497.442.544 1.134.938 2.344.938 1.573 0 2.292-.337 2.657-.751.384-.435.558-1.15.558-2.361 0-1.14-.243-1.847-.705-2.319-.477-.488-1.319-.862-2.824-1.025-1.487-.161-2.192.138-2.533.529-.269.307-.437.808-.438 1.578v.021c0 .265.021.562.063.893Zm-1.626 0c.042-.331.063-.628.063-.894v-.02c-.001-.77-.169-1.271-.438-1.578-.341-.391-1.046-.69-2.533-.529-1.505.163-2.347.537-2.824 1.025-.462.472-.705 1.179-.705 2.319 0 1.211.175 1.926.558 2.361.365.414 1.084.751 2.657.751 1.21 0 1.902-.394 2.344-.938.475-.584.742-1.44.878-2.497Z" },
    zed: { box: 24, d: "M2.25 1.5a.75.75 0 0 0-.75.75v16.5H0V2.25A2.25 2.25 0 0 1 2.25 0h20.095c1.002 0 1.504 1.212.795 1.92L10.764 14.298h3.486V12.75h1.5v1.922a1.125 1.125 0 0 1-1.125 1.125H9.264l-2.578 2.578h11.689V9h1.5v9.375a1.5 1.5 0 0 1-1.5 1.5H5.185L2.562 22.5H21.75a.75.75 0 0 0 .75-.75V5.25H24v16.5A2.25 2.25 0 0 1 21.75 24H1.655C.653 24 .151 22.788.86 22.08L13.19 9.75H9.75v1.5h-1.5V9.375A1.125 1.125 0 0 1 9.375 8.25h5.314l2.625-2.625H5.625V15h-1.5V5.625a1.5 1.5 0 0 1 1.5-1.5h13.19L21.438 1.5z" },
};

export function AgentLogo({ mark, size = 20 }: { mark: AgentMark; size?: number }) {
    const id = `gemini-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
    if (mark === "mcp") return <Brand name="mcp" size={size} />;
    const { d, box } = PATHS[mark];
    return (
        <svg className="agent-mark" data-mark={mark} width={size} height={size} viewBox={`0 0 ${box} ${box}`} aria-hidden="true">
            {mark === "gemini" ? (
                <defs>
                    <linearGradient id={id} x1="0" y1="1" x2="1" y2="0">
                        <stop offset="0" stopColor="#4796e3" />
                        <stop offset="0.55" stopColor="#9177c7" />
                        <stop offset="1" stopColor="#ca6673" />
                    </linearGradient>
                </defs>
            ) : null}
            <path fill={mark === "gemini" ? `url(#${id})` : "currentColor"} d={d} />
        </svg>
    );
}

let current = agents.items[0].id;
const watchers = new Set<() => void>();

function choose(id: string) {
    if (id === current) return;
    current = id;
    watchers.forEach((w) => w());
}

function useChosen(): Agent {
    const id = useSyncExternalStore(
        (w) => {
            watchers.add(w);
            return () => watchers.delete(w);
        },
        () => current,
    );
    return agents.items.find((a) => a.id === id) ?? agents.items[0];
}

export function WorksWith({ style }: { style?: CSSProperties }) {
    return (
        <div className="works enter" style={style}>
            <span className="works-label">Works with</span>
            <ul className="works-list" role="list">
                {agents.items
                    .filter((a) => a.mark !== "mcp")
                    .map((a) => (
                        <li key={a.id}>
                            <a href="#agents" onClick={() => choose(a.id)} data-sound="press">
                                <AgentLogo mark={a.mark} size={16} />
                                <span className="works-name">{a.short ?? a.name}</span>
                            </a>
                        </li>
                    ))}
            </ul>
        </div>
    );
}

// where each agent sits on the 6 by 4 grid, and the empty tiles around them
const SPOTS: Record<string, [number, number]> = {
    "claude-code": [4, 1],
    codex: [3, 2],
    "gemini-cli": [5, 2],
    "github-copilot": [4, 3],
    zed: [5, 4],
    "any-mcp-client": [2, 4],
};
const EMPTY: [number, number][] = [
    [2, 1],
    [6, 1],
    [1, 3],
    [6, 3],
    [3, 4],
];

export function AgentsPanel() {
    const agent = useChosen();
    const items = agents.items;

    const pick = (i: number, focus = false) => {
        const next = items[(i + items.length) % items.length];
        if (next.id !== agent.id) play("tab");
        choose(next.id);
        if (focus) document.getElementById(`agent-tab-${next.id}`)?.focus();
    };

    const onKey = (e: KeyboardEvent, i: number) => {
        const to = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: items.length - 1 }[e.key];
        if (to === undefined) return;
        e.preventDefault();
        pick(to, true);
    };

    return (
        <div className="agents" id="agents" data-reveal>
            <div className="agents-copy">
                <p className="kicker">{agents.kicker}</p>
                <h3 className="agents-title">{agents.title}</h3>
                <p className="agents-lead">{agents.lead}</p>
                <a className="btn btn-surface agents-guide" href={agents.guide.href} data-sound="press">
                    {agents.guide.label}
                    <Icon name="arrow" size={14} />
                </a>
            </div>
            <div className="agents-mosaic" role="tablist" aria-label="Coding agents">
                {EMPTY.map(([x, y]) => (
                    <span key={`${x}-${y}`} className="agent-empty" style={{ gridColumn: x, gridRow: y, "--i": x + y } as CSSProperties} aria-hidden="true" />
                ))}
                {items.map((a, i) => {
                    const [x, y] = SPOTS[a.id];
                    const on = a.id === agent.id;
                    return (
                        <button
                            key={a.id}
                            type="button"
                            role="tab"
                            id={`agent-tab-${a.id}`}
                            className="agent-tile"
                            aria-label={a.name}
                            aria-selected={on}
                            aria-controls="agent-steps"
                            tabIndex={on ? 0 : -1}
                            data-name={a.name}
                            style={{ gridColumn: x, gridRow: y, "--i": x + y } as CSSProperties}
                            onClick={() => pick(i)}
                            onKeyDown={(e) => onKey(e, i)}
                        >
                            <AgentLogo mark={a.mark} size={32} />
                        </button>
                    );
                })}
            </div>
            <div className="agent-steps" role="tabpanel" id="agent-steps" aria-labelledby={`agent-tab-${agent.id}`}>
                <div className="agent-step">
                    <p className="agent-step-label">
                        <span className="agent-step-n">1</span>
                        <span>
                            Install tessera
                            <span className="agent-step-where">once, with uv</span>
                        </span>
                    </p>
                    <div className="agent-code">
                        <Command cmd={agents.install} label="the install command" />
                    </div>
                </div>
                <div className="agent-step">
                    <p className="agent-step-label">
                        <span className="agent-step-n">2</span>
                        <span>
                            Add it to {agent.name}
                            <span className="agent-step-where">{agent.where}</span>
                        </span>
                    </p>
                    <div className="agent-code agent-swap" key={agent.id}>
                        <Command cmd={agent.add} label={`the line for ${agent.name}`} prompt={!agent.json} />
                    </div>
                </div>
                <p className="agent-note">
                    <span>{agents.note}</span>
                    {agent.also ? (
                        <a className="agent-also" href={agent.also.href} target="_blank" rel="noreferrer" data-sound="press">
                            {agent.also.label}
                            <Icon name="out" size={13} />
                        </a>
                    ) : null}
                </p>
            </div>
        </div>
    );
}
