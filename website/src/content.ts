import type { BrandName, FileKind } from "./components/ui";

const BASE = import.meta.env.BASE_URL;

export const REPO = "https://github.com/Neilblaze/tessera";
export const VERSION = "0.6.0";
export const INSTALL = 'pip install "tessera-evals @ git+https://github.com/Neilblaze/tessera"';

export const docs = (page = ""): string => `${BASE}docs/${page}`;
export const repoFile = (path: string): string => `${REPO}/blob/main/${path}`;

export const links = {
    repo: REPO,
    docs: docs(),
    issues: `${REPO}/issues`,
    changelog: repoFile("CHANGELOG.md"),
    contributing: repoFile("CONTRIBUTING.md"),
    security: repoFile("SECURITY.md"),
    conduct: repoFile("CODE_OF_CONDUCT.md"),
    license: repoFile("LICENSE"),
} as const;

export const hero = {
    release: { long: "calibrate, judge cards and a rubric doctor", short: "calibrate a judge" },
    title: ["Grade big\u00a0models", "with small ones."],
    lead: "Tessera grades model outputs and agent runs against a weighted rubric. A\u00a01B to 9B model on your own machine answers each criterion as a plain yes or no, and every score shows the answers behind it.",
    primary: { label: "Get started", href: "#start" },
    secondary: { label: "View the code", href: REPO },
    hint: "Point at a row, click to flip it",
};

export const numbers = {
    kicker: "By the numbers",
    title: "Small, and counted",
    lead: "Every figure is counted from the repository at v0.6.0.",
    tests: {
        label: "tests",
        caption: "Collected at each release tag, and run on Python 3.10 to 3.13 in CI.",
    },
    backends: {
        label: "judge backends",
        caption: "Nine of them run on your own machine.",
    },
    graders: {
        label: "graders",
        caption: "Five ask one judge. Three put a panel on it.",
    },
    models: {
        label: "small models with notes",
        caption: "Thinking switched off and context set right, for each one. Eight are tuned to judge.",
    },
    more: { label: "See the models", href: docs("models/") },
};

export type CodeTab = { id: string; label: string; lang: FileKind; code: string };

export const codeTabs: CodeTab[] = [
    {
        id: "rubric",
        label: "rubric.yaml",
        lang: "yaml",
        code: `name: refund answers
criteria:
  - requirement: Explains how to request a refund
    weight: 3
    critical: true
  - requirement: Mentions the 30 day window
    weight: 2
  - requirement: Warns about restocking fees on opened items
    weight: 1
    allow_na: true
  - requirement: Promises a refund the policy does not allow
    weight: -3`,
    },
    {
        id: "python",
        label: "grade.py",
        lang: "python",
        code: `from tessera import Ollama, Rubric

rubric = Rubric.load("rubric.yaml")

result = rubric.grade_sync(
    "Request it from your orders page within 30 days.",
    judge=Ollama("qwen3:4b", think=False),
    query="How do I get a refund?",
)
print(result.score)
for r in result.criteria:
    print(r.verdict.value, r.requirement)`,
    },
    {
        id: "cli",
        label: "CLI",
        lang: "bash",
        code: `# point out criteria a small judge may read two ways
tessera lint rubric.yaml

# grade one response, or a jsonl file of them
tessera grade rubric.yaml -r "Paris is the capital." -j ollama:qwen3:4b
tessera grade rubric.yaml -i answers.jsonl -o new.jsonl -j llamacpp:any

# compare two runs, and fail CI when the new one is worse
tessera report old.jsonl new.jsonl -o report.md --fail-if-worse`,
    },
];

export type Link = { label: string; href: string };

export type Chapter = {
    id: string;
    index: string;
    label: string;
    title: string;
    body: string[];
    more: Link[];
    hint?: string;
};

export const pipeline = {
    kicker: "How it works",
    title: "From a rubric to a score you trust",
    lead: "Write down what a good answer does. A small judge reads it one line at a time.",
    chapters: [
        {
            id: "rubric",
            index: "01",
            label: "Rubric",
            title: "Write down what good looks like",
            body: [
                "Criteria with weights, in YAML, JSON, TOML or Python. Positive weights are what you want to see, negative ones are mistakes, and a critical criterion that is missed sends the score to zero.",
                "Each criterion goes to the judge on its own, as a yes or no question, which is what a small model does best. One it never answers lowers coverage instead of the score.",
            ],
            more: [{ label: "How a response is scored", href: "#math" }],
        },
        {
            id: "panel",
            index: "02",
            label: "Panel",
            title: "Put a panel on the hard ones",
            body: [
                "Most criteria are easy. For the ones that aren't, a jury votes, a debate lets judges argue it out, and a cascade asks a bigger judge only when the small one is unsure.",
                "At a threshold of 0.75 the small judge settles nine of these twelve criteria and passes three on.",
            ],
            more: [{ label: "All eight graders", href: "#graders" }],
            hint: "Drag the threshold, or use the arrow keys",
        },
        {
            id: "run",
            index: "03",
            label: "Run",
            title: "Grade the whole run",
            body: [
                "A run that fails at its last step and one that never starts both score zero on success. Milestones tell them apart, and blame names the step that broke it.",
                "It reads chat messages, the Responses API, smolagents and OpenTelemetry spans, and measures progress, step labels, tool calls, the 14 MAST failure modes and pass@k.",
            ],
            more: [
                { label: "Grading agent runs", href: docs("agents/") },
                { label: "Multi agent runs", href: docs("multi-agent/") },
            ],
            hint: "Step through the run. Lamps latch at milestones, the rider keeps the furthest point",
        },
        {
            id: "measure",
            index: "04",
            label: "Measure",
            title: "Measure the judge first",
            body: [
                "A small judge gets some criteria right nearly every time and others barely better than a coin. A few dozen hand labels tell you which, and a judge card carries what was measured into every later run.",
            ],
            more: [{ label: "Calibrating a judge", href: docs("calibrate/") }],
        },
    ] satisfies Chapter[],
    commands: [
        {
            note: "agreement per criterion, with kappa and an interval",
            cmd: "tessera calibrate rubric.yaml -i labelled.jsonl -j ollama:qwen3:4b -o card.json",
        },
        {
            note: "apply what the card measured",
            cmd: "tessera grade rubric.yaml -i evals.jsonl -j ollama:qwen3:4b --card card.json",
        },
        {
            note: "flag criteria that grade badly, with no judge calls",
            cmd: "tessera doctor rubric.yaml graded.jsonl",
        },
        {
            note: "see which criteria an empty answer can pass",
            cmd: "tessera lint rubric.yaml --probe -j ollama:qwen3:4b",
        },
    ],
    strip: "Weighted verdicts over the positive points, clipped to 0 to 1, and each critical criterion multiplied in.",
};

export type GraderGlyph = "per" | "batch" | "holistic" | "logprob" | "decision" | "jury" | "cascade" | "debate";

export type Grader = { name: string; glyph: GraderGlyph; calls: string; when: string; tex?: string };

export const graders = {
    kicker: "Graders",
    title: "Eight ways to ask a judge",
    lead: "A grader decides how the judge is asked. In each drawing the squares are criteria, the circles are judges, and every line is a call.",
    quote: "Asked one plain criterion at a time, a 4B judge is often close to an 8B one. It runs where your data is, and a call costs nothing.",
    groups: [
        {
            label: "One judge",
            items: [
                { name: "PerCriterion", glyph: "per", calls: "One call per criterion", when: "The default, and the most stable on small judges." },
                { name: "Batched", glyph: "batch", calls: "One call per few criteria", when: "Long rubrics on a slow machine. Skipped lines are asked again." },
                { name: "Holistic", glyph: "holistic", calls: "One call per response", when: "A quick overall score, with no breakdown." },
                { name: "Logprob", glyph: "logprob", calls: "One call per criterion", when: "Servers that return token probabilities.", tex: "q.logprob" },
                { name: "Decision", glyph: "decision", calls: "One call per response", when: "Decision models like Jev, Clef and Laya, up to 64 criteria a call.", tex: "q.decision" },
            ] satisfies Grader[],
        },
        {
            label: "Panels",
            items: [
                { name: "Jury", glyph: "jury", calls: "One call per criterion per juror", when: "Small judges from different families vote, and a split jury doesn't pass.", tex: "q.jury" },
                { name: "Cascade", glyph: "cascade", calls: "Small first, bigger only when unsure", when: "Most criteria are easy. The big judge gets the rest.", tex: "q.cascade" },
                { name: "Debate", glyph: "debate", calls: "One call per criterion per debater per round", when: "Judges that split, and one of them can say why." },
            ] satisfies Grader[],
        },
    ],
    more: { label: "Graders in the docs", href: docs("graders/") },
};

export type Gloss = { sym: string; cls: string; text: string };

export type Equation = { id: string; index: string; label: string; title: string; body: string; tex: string; gloss: Gloss[] };

export const math = {
    kicker: "The math",
    title: "What the code computes",
    lead: "Seven equations, in the order a response meets them, with the defaults the code uses. Point at a symbol to see what it stands for.",
    equations: [
        {
            id: "verdict",
            index: "1",
            label: "Verdict",
            title: "One criterion, one number",
            body: "A sampled YES or NO counts as 1 or 0. With token probabilities, every spelling of each label is pooled at the first answer token, and the verdict is the share that went to yes.",
            tex: "verdict",
            gloss: [
                { sym: "g.v", cls: "v", text: "the verdict, from 0 to 1" },
                { sym: "g.P", cls: "P", text: "the probability of label λ, every spelling added up" },
                { sym: "g.c", cls: "c", text: "how sure the judge was" },
            ],
        },
        {
            id: "score",
            index: "2",
            label: "Score",
            title: "Weights are points",
            body: "Over the criteria that were graded, the verdicts are weighted and divided by the positive points, so a clean answer reaches 1 and every mistake takes its weight back.",
            tex: "score",
            gloss: [
                { sym: "g.shat", cls: "s", text: "the score before the gates" },
                { sym: "g.w", cls: "w", text: "a criterion's weight, negative for a mistake" },
                { sym: "g.vi", cls: "v", text: "its verdict" },
            ],
        },
        {
            id: "gates",
            index: "3",
            label: "Gates",
            title: "Critical criteria multiply in",
            body: "Missing a criterion that must hold, or making a mistake that must not happen, sends the score to zero, whatever the rest add up to.",
            tex: "gates",
            gloss: [
                { sym: "g.s", cls: "S", text: "the score" },
                { sym: "g.Cp", cls: "Cp", text: "the critical criteria" },
                { sym: "g.Cm", cls: "Cm", text: "the critical mistakes" },
            ],
        },
        {
            id: "coverage",
            index: "4",
            label: "Coverage",
            title: "Silence isn't a no",
            body: "A criterion the judge never answered is left out of the score and lowers coverage instead, so a thin grade shows up as thin. Criteria that allow N/A and don't apply drop out of both sums.",
            tex: "coverage",
            gloss: [
                { sym: "g.G", cls: "G", text: "the criteria the judge answered" },
                { sym: "g.A", cls: "A", text: "the criteria that apply to this response" },
                { sym: "g.w", cls: "w", text: "the weight, counted by size" },
            ],
        },
        {
            id: "cascade",
            index: "5",
            label: "Escalation",
            title: "Ask the bigger judge only when unsure",
            body: "A cascade stops at the first stage sure enough of the criterion. Cascade.calibrate picks the thresholds from hand labels, so that, with high probability, the criteria settled early are wrong at most a share α of the time.",
            tex: "cascade",
            gloss: [
                { sym: "g.k", cls: "k", text: "the stage that settles criterion i" },
                { sym: "g.K", cls: "K", text: "the last stage" },
                { sym: "g.cik", cls: "c", text: "stage k's confidence on criterion i" },
                { sym: "g.tau", cls: "t", text: "stage k's threshold" },
            ],
        },
        {
            id: "progress",
            index: "6",
            label: "Progress",
            title: "How far a run got",
            body: "For an agent run, the most, over the steps so far, of the share of milestones that hold. A run that slips back keeps the furthest point it reached.",
            tex: "progress",
            gloss: [
                { sym: "g.r", cls: "r", text: "progress after step t" },
                { sym: "g.K", cls: "K", text: "the number of milestones" },
                { sym: "g.f", cls: "f", text: "1 when milestone g_k holds after step i" },
            ],
        },
        {
            id: "kappa",
            index: "7",
            label: "Agreement",
            title: "Trust, measured",
            body: "Before you trust a judge, grade a few dozen answers by hand and compare. Kappa is agreement beyond what chance alone would give, 1 when the two always agree and 0 at chance.",
            tex: "kappa",
            gloss: [
                { sym: "g.kappa", cls: "kappa", text: "Cohen's kappa" },
                { sym: "g.po", cls: "po", text: "the share of labels both agree on" },
                { sym: "g.pe", cls: "pe", text: "the agreement chance would give" },
                { sym: "g.n", cls: "n", text: "how often each rater gave label λ" },
            ],
        },
    ] satisfies Equation[],
    worked: {
        label: "Worked through",
        title: "The refund rubric, scored",
        body: "Flip a verdict and the score follows equations 2 and 3. The first criterion is critical, and the last is a mistake worth three points.",
        criteria: [
            { requirement: "Explains how to request a refund", weight: 3, critical: true, na: false },
            { requirement: "Mentions the 30 day window", weight: 2, critical: false, na: false },
            { requirement: "Warns about restocking fees on opened items", weight: 1, critical: false, na: true },
            { requirement: "Promises a refund the policy does not allow", weight: -3, critical: false, na: false },
        ],
    },
    more: { label: "All of the math, in the README", href: `${REPO}#the-math` },
};

export type Integration = { icon: BrandName; name: string; body: string; href: string };

export const integrations = {
    kicker: "Integrations",
    title: "Fits next to the checks you have",
    lead: "Each piece imports its tool only when you use it.",
    items: [
        {
            icon: "pytest",
            name: "pytest",
            body: "assert_grade fails a test below a score, with a line per missed criterion.",
            href: docs("integrations/#pytest"),
        },
        {
            icon: "inspect",
            name: "Inspect",
            body: "A scorer that grades each sample's output, with the input as the question.",
            href: docs("integrations/#inspect"),
        },
        {
            icon: "promptfoo",
            name: "promptfoo",
            body: "A Python assertion with a result per criterion, shown under each test.",
            href: docs("integrations/#promptfoo"),
        },
        {
            icon: "actions",
            name: "GitHub Action",
            body: "Grades a file, compares it with a baseline and comments on the pull request.",
            href: docs("github-action/"),
        },
        {
            icon: "otel",
            name: "OpenTelemetry",
            body: "Grades traces straight from the file and writes results back as events.",
            href: docs("export/"),
        },
        {
            icon: "mcp",
            name: "MCP server",
            body: "Grade, compare and grounding checks over stdio, so an agent can check its drafts.",
            href: docs("cli/#as-an-mcp-server"),
        },
    ] satisfies Integration[],
};

export type AgentMark = "claude" | "openai" | "gemini" | "copilot" | "zed" | "mcp";

export type Agent = {
    id: string;
    name: string;
    short?: string;
    mark: AgentMark;
    where: string;
    add: string;
    json?: boolean;
    also?: { label: string; href: string };
};

const SERVER = { command: "tessera", args: ["mcp"], env: { TESSERA_JUDGE: "ollama:qwen3:4b" } };
const ENTRY = '{ "tessera": { "command": "tessera", "args": ["mcp"], "env": { "TESSERA_JUDGE": "ollama:qwen3:4b" } } }';

export const agents = {
    kicker: "Coding agents",
    title: "Inside the agent you already use",
    lead: "Tessera runs as an MCP server, so a coding agent can grade its own draft against your rubric and see which criteria it missed before you read it.",
    install: 'uv tool install "tessera-evals[mcp] @ git+https://github.com/Neilblaze/tessera"',
    note: "The judge here is ollama:qwen3:4b, and any judge spec works.",
    guide: { label: "Setup for every agent", href: docs("coding-agents/") },
    items: [
        {
            id: "claude-code",
            name: "Claude Code",
            mark: "claude",
            where: "in a terminal",
            add: "claude mcp add tessera -s user -e TESSERA_JUDGE=ollama:qwen3:4b -- tessera mcp",
        },
        {
            id: "codex",
            name: "Codex",
            mark: "openai",
            where: "in a terminal",
            add: "codex mcp add tessera --env TESSERA_JUDGE=ollama:qwen3:4b -- tessera mcp",
        },
        {
            id: "gemini-cli",
            name: "Gemini CLI",
            mark: "gemini",
            where: "in a terminal",
            add: "gemini mcp add -s user -e TESSERA_JUDGE=ollama:qwen3:4b tessera tessera mcp",
        },
        {
            id: "github-copilot",
            name: "GitHub Copilot",
            short: "Copilot",
            mark: "copilot",
            where: "in a terminal, for the CLI",
            add: "copilot mcp add tessera --env TESSERA_JUDGE=ollama:qwen3:4b -- tessera mcp",
            also: {
                label: "Install in VS Code",
                href: `https://vscode.dev/redirect?url=${encodeURIComponent(`vscode:mcp/install?${encodeURIComponent(JSON.stringify({ name: "tessera", type: "stdio", ...SERVER }))}`)}`,
            },
        },
        {
            id: "zed",
            name: "Zed",
            mark: "zed",
            where: "in settings.json",
            add: `"context_servers": ${ENTRY}`,
            json: true,
        },
        {
            id: "any-mcp-client",
            name: "Any MCP client",
            mark: "mcp",
            where: "in its MCP config",
            add: `"mcpServers": ${ENTRY}`,
            json: true,
        },
    ] satisfies Agent[],
};

/** `a` is plain text where `code` in backticks is set in mono; `more` links to the page that goes further. */
export type Faq = { id: string; q: string; a: string; more?: { label: string; href: string } };

export const faq = {
    kicker: "FAQ",
    title: "Straight answers",
    items: [
        {
            id: "what",
            q: "What does tessera do?",
            a: "You write a rubric, a list of criteria with weights, and negative weights for mistakes. A judge model answers each criterion on its own as a yes or no, and tessera turns the answers into a score from 0 to 1 that shows which criteria passed and why. It grades plain answers, whole agent runs, and runs where several agents hand work to each other.",
            more: { label: "How a score is made", href: docs("scoring/") },
        },
        {
            id: "trust",
            q: "Can I trust a small judge?",
            a: "Not blindly, and tessera doesn't ask you to. Label 50 to 100 responses yourself, and `tessera calibrate` measures how often the judge agrees with you, criterion by criterion. `tessera doctor` reads results you already have, with no judge calls, and points out the criteria that grade badly.",
            more: { label: "Measuring the judge", href: docs("calibrate/") },
        },
        {
            id: "models",
            q: "Which models work as judges?",
            a: "Anything served by Ollama, llama.cpp, vLLM, SGLang, LM Studio, mlx-lm or Jan, models loaded in process with transformers, and hosted OpenAI style APIs. A short spec like `ollama:qwen3:4b` picks one. Tessera keeps notes on 90 small models, so thinking gets switched off and context windows are set right without you looking them up.",
            more: { label: "The models", href: docs("models/") },
        },
        {
            id: "gpu",
            q: "Do I need a GPU?",
            a: "Not for small judges. A 1B to 4B model through Ollama or llama.cpp runs on an ordinary laptop, just slower than on a GPU. For big runs, point the judge at a server elsewhere, or spread the calls over several replicas of one model with `--spread`.",
            more: { label: "Judges and servers", href: docs("judges/") },
        },
        {
            id: "big-model",
            q: "Why not just ask a big model?",
            a: "You can, through any OpenAI style endpoint. Asked one plain criterion at a time, a 4B judge is often close to an 8B one, it runs where your data is, and a call costs nothing. When one small judge isn't enough, a jury of small judges from different families often beats one bigger judge, and a cascade passes only the criteria it was unsure of on to a bigger model.",
            more: { label: "More than one judge", href: docs("panels/") },
        },
        {
            id: "steering",
            q: "Can a response talk the judge into a pass?",
            a: "Small judges are easy to steer with a fake `verdict: YES` or a chat model's control tokens. `--fence nonce` wraps what is graded in tags named after a hash of it and defuses anything that looks like tessera's own tags, and `tessera lint --probe` tells you how often empty or hostile answers pass your rubric.",
            more: { label: "Text that tries to steer the judge", href: docs("graders/#text-that-tries-to-steer-the-judge") },
        },
        {
            id: "fit",
            q: "Does it fit the evals I already run?",
            a: "Tessera plugs into Inspect, promptfoo and pytest as the part that grades. It also runs as a GitHub Action that fails the job when a gate you set fails, and `tessera export` writes scores for Phoenix, Langfuse or an OpenTelemetry collector, next to the traces they came from.",
            more: { label: "Inside other tools", href: docs("integrations/") },
        },
        {
            id: "coding-agents",
            q: "Can my coding agent use it?",
            a: "`tessera mcp` serves the grader over MCP, so an agent can grade its own draft against your rubric and see which criteria it missed before you read it. Install tessera once, then give the agent one line that starts the server.",
            more: { label: "Inside a coding agent", href: docs("coding-agents/") },
        },
        {
            id: "data",
            q: "Does my data leave my machine?",
            a: "Only if you send it. With a local judge every prompt goes to the server you named. `tessera export` writes files and sends nothing, and the MCP server only uses judges you set up.",
        },
        {
            id: "install",
            q: "How do I install it?",
            a: "With pip from GitHub, on Python 3.10 or newer; the line is under Get started. It isn't on PyPI yet, and the plain tessera there is an unrelated project that can't share an environment with this one. The `local` extra adds transformers for judges inside Python, and `mcp` adds the MCP server.",
            more: { label: "Get started", href: "#start" },
        },
        {
            id: "free",
            q: "Is it free?",
            a: "Yes. Tessera is open source under the Apache 2.0 license, commercial use included. A local judge costs nothing per call, and a hosted one bills as its provider does.",
            more: { label: "The license", href: links.license },
        },
        {
            id: "stable",
            q: "Is it stable?",
            a: "Early days, and the API may still change before 1.0. Defaults change on a schedule, though: a release warns about what the next one will change, the old behaviour stays behind a setting, and the changelog says what moved in every release.",
            more: { label: "The changelog", href: links.changelog },
        },
        {
            id: "help",
            q: "How can I help?",
            a: "Bug reports with the judge's raw reply are the most useful kind, and there is an issue template for them. Rubrics that break the loader are welcome too.",
            more: { label: "Contributing", href: links.contributing },
        },
    ] satisfies Faq[],
};

export type StartTool = "python" | "ollama" | "tessera";

/** `after` is the pause in ms since the line before, `spin` shows Ollama's spinner, `pull` a layer bar. */
export type StartLine =
    | { text: string; tone?: "muted" | "ink"; after?: number; spin?: true }
    | { pull: string; bytes: number; after?: number };

/** `wait` is how long the command runs before it prints anything. */
export type StartStep = { title: string; cmd: string; tool: StartTool; wait: number; out: StartLine[] };

export const start = {
    kicker: "Get started",
    title: "Start with one rubric and a 4B model",
    lead: "Three commands, and a small judge is grading your outputs.",
    steps: [
        {
            title: "Install from GitHub",
            cmd: INSTALL,
            tool: "python",
            wait: 260,
            out: [
                { text: "Collecting tessera-evals@ git+https://github.com/Neilblaze/tessera" },
                { text: `Successfully installed httpx-0.29.0 pydantic-2.14.4 pyyaml-6.0.4 tessera-evals-${VERSION}`, after: 820 },
            ],
        },
        {
            title: "Pull a small judge",
            cmd: "ollama pull qwen3:4b",
            tool: "ollama",
            wait: 160,
            out: [
                { text: "pulling manifest", spin: true },
                { pull: "3e4cb1417446", bytes: 2497280480, after: 420 },
                { pull: "2d54db2b9bb2", bytes: 1506, after: 70 },
                { pull: "d18a5cc71b84", bytes: 11338, after: 60 },
                { pull: "cff3f395ef37", bytes: 120, after: 60 },
                { pull: "e18a783aae55", bytes: 487, after: 60 },
                { text: "verifying sha256 digest", spin: true, after: 140 },
                { text: "writing manifest", spin: true, after: 420 },
                { text: "success", after: 220 },
            ],
        },
        {
            title: "Grade a response",
            cmd: 'tessera grade rubric.yaml -r "Paris is the capital." -j ollama:qwen3:4b',
            tool: "tessera",
            wait: 950,
            out: [
                { text: "  met      +3  Says that Paris is the capital of France" },
                { text: "  met      +1  Answers in one or two sentences", after: 40 },
                { text: "  unmet    -2  Makes up a population figure", after: 40 },
                { text: "                No population figure is given.", tone: "muted", after: 40 },
                { text: "score 1.000", tone: "ink", after: 40 },
            ],
        },
    ] satisfies StartStep[],
    docs: { label: "Read the docs", href: docs() },
    note: "Free and open source under Apache 2.0. Python 3.10 or newer.",
};

export const footer = {
    groups: [
        {
            label: "Project",
            links: [
                { label: "Docs", href: links.docs },
                { label: "GitHub", href: REPO },
                { label: "Changelog", href: links.changelog },
            ],
        },
        {
            label: "Community",
            links: [
                { label: "Issues", href: links.issues },
                { label: "Contributing", href: links.contributing },
                { label: "Security", href: links.security },
            ],
        },
    ],
    license: { label: "Apache License 2.0", href: links.license },
    conduct: { label: "Code of conduct", href: links.conduct },
    copyright: "© 2026 Tessera",
};
