import type { ReactNode } from "react";

type Rule = [RegExp, string | (string | null)[]];
export type Lang = "yaml" | "python" | "bash";

const RULES: Record<Lang, Rule[]> = {
  yaml: [
    [/^#.*/, "t-com"],
    [/^[A-Za-z_][\w-]*(?=:)/, "t-key"],
    [/^-?\d+(?:\.\d+)?\b/, "t-num"],
    [/^(?:true|false|null)\b/, "t-num"],
    [/^[-:]/, "t-pun"],
  ],
  python: [
    [/^#.*/, "t-com"],
    [/^"(?:[^"\\]|\\.)*"/, "t-str"],
    [/^(?:from|import|for|in|def|return|async|await|with|as|if|else|None|True|False)\b/, "t-kw"],
    [/^[A-Za-z_]\w*(?=\()/, "t-fn"],
    [/^[A-Za-z_]\w*(?==)/, "t-arg"],
    [/^\d+(?:\.\d+)?\b/, "t-num"],
    [/^[()[\]{},.=:]/, "t-pun"],
  ],
  bash: [
    [/^#.*/, "t-com"],
    [/^"(?:[^"\\]|\\.)*"/, "t-str"],
    [/^(tessera)(\s+)([a-z]+)/, ["t-kw", null, "t-fn"]],
    [/^(uses)(:)/, ["t-key", "t-pun"]],
    [/^--?[a-z][\w-]*/, "t-arg"],
  ],
};

function tokens(text: string, rules: Rule[], key: string): ReactNode[] {
  const out: ReactNode[] = [];
  let plain = "";
  let i = 0;
  const flush = () => {
    if (plain) out.push(plain);
    plain = "";
  };
  while (i < text.length) {
    const rest = text.slice(i);
    let matched = false;
    for (const [re, cls] of rules) {
      const m = re.exec(rest);
      if (!m || !m[0]) continue;
      flush();
      if (typeof cls === "string") {
        out.push(<span key={`${key}.${i}`} className={cls}>{m[0]}</span>);
      } else {
        cls.forEach((c, g) => {
          const part = m[g + 1] ?? "";
          if (!part) return;
          out.push(c ? <span key={`${key}.${i}.${g}`} className={c}>{part}</span> : part);
        });
      }
      i += m[0].length;
      matched = true;
      break;
    }
    if (!matched) {
      // whole words go through as plain text, so no rule starts inside one
      const word = /^\w+|^\s+|^./.exec(rest)![0];
      plain += word;
      i += word.length;
    }
  }
  flush();
  return out;
}

export function highlight(code: string, lang: Lang): ReactNode[] {
  return code.split("\n").map((text, n) => (
    <span className="code-line" key={n}>
      {tokens(text, RULES[lang], String(n))}
      {"\n"}
    </span>
  ));
}

export function inline(code: string, lang: Lang): ReactNode[] {
  return tokens(code, RULES[lang], "i");
}
