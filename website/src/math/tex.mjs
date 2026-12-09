// TeX for every formula, typeset at build time by the plugin in vite.config.ts.
// \htmlClass{x x-key} marks a symbol for the glossary hover, \htmlClass{slot slot-key} a value the page fills in.

const x = (key, body) => String.raw`\htmlClass{x x-${key}}{${body}}`;
const slot = (key, value) => String.raw`\htmlClass{slot slot-${key}}{${value}}`;

const w = x("w", "w_i");
const v = x("v", "v_i");
const absw = x("w", String.raw`\lvert w_i \rvert`);

function worked(na) {
  const third = String.raw`+ 1\cdot${slot("3", "0")}`;
  const top = String.raw`3\cdot${slot("1", "1")} + 2\cdot${slot("2", "1")} ${na ? String.raw`\cancel{${third}}` : third} - 3\cdot${slot("4", "0")}`;
  const bottom = na ? String.raw`3 + 2 \cancel{+ 1}` : "3 + 2 + 1";
  return String.raw`s = \frac{${top}}{${bottom}} \times ${slot("g", "1")} = ${slot("s", "0.83")}`;
}

export const FORMULAS = {
  verdict: {
    display: true,
    tex: String.raw`${x("v", "v")} = \frac{${x("P", String.raw`P(\text{yes})`)}}{${x("P", String.raw`P(\text{yes})`)} + ${x("P", String.raw`P(\text{no})`)}} \qquad ${x("c", "c")} = \max\big(${x("v", "v")},\ 1 - ${x("v", "v")}\big)`,
  },
  score: {
    display: true,
    tex: String.raw`${x("s", String.raw`\hat{s}`)} =
\begin{cases}
\dfrac{\sum_i ${w} ${v}}{\sum_{${w} > 0} ${w}} & \text{if any weight is positive} \\[2.6ex]
1 + \dfrac{\sum_i ${w} ${v}}{\sum_{${w} < 0} ${absw}} & \text{if there are only penalties}
\end{cases}`,
  },
  gates: {
    display: true,
    tex: String.raw`${x("S", "s")} = \mathrm{clip}_{[0,\,1]}\big(${x("s", String.raw`\hat{s}`)}\big) \prod_{i \in ${x("Cp", String.raw`\mathcal{C}^{+}`)}} ${v} \prod_{i \in ${x("Cm", String.raw`\mathcal{C}^{-}`)}} \big(1 - ${v}\big)`,
  },
  coverage: {
    display: true,
    tex: String.raw`\text{coverage} = \frac{\sum_{i \in ${x("G", String.raw`\text{graded}`)}} ${absw}}{\sum_{i \in ${x("A", String.raw`\text{applicable}`)}} ${absw}}`,
  },
  cascade: {
    display: true,
    tex: String.raw`${x("k", "k^{*}(i)")} = \min\Big(\big\{\, k < ${x("K", "K")} \;:\; ${x("c", "c_{ik}")} \ge ${x("t", String.raw`\tau_k`)} \,\big\} \cup \{${x("K", "K")}\}\Big)`,
  },
  progress: {
    display: true,
    tex: String.raw`${x("r", "r_t")} = \max_{i \le t} \frac{1}{${x("K", "K")}} \sum_{k=1}^{${x("K", "K")}} ${x("f", "f(s_i, g_k)")}`,
  },
  kappa: {
    display: true,
    tex: String.raw`${x("kappa", String.raw`\kappa`)} = \frac{${x("po", "p_o")} - ${x("pe", "p_e")}}{1 - ${x("pe", "p_e")}} \qquad ${x("pe", "p_e")} = \frac{1}{n^2} \sum_{\lambda} ${x("n", String.raw`n_{\lambda}^{A} \, n_{\lambda}^{B}`)}`,
  },

  worked: { display: true, tex: worked(false) },
  workedNa: { display: true, tex: worked(true) },

  strip: {
    display: true,
    tex: String.raw`s = \mathrm{clip}_{[0,\,1]}\!\left(\frac{\sum_i w_i v_i}{\sum_{w_i > 0} w_i}\right) \prod_{i \in \mathcal{C}^{+}} v_i \prod_{i \in \mathcal{C}^{-}} \big(1 - v_i\big)`,
  },

  "g.v": { tex: "v" },
  "g.vi": { tex: "v_i" },
  "g.P": { tex: String.raw`P(\lambda)` },
  "g.c": { tex: "c" },
  "g.shat": { tex: String.raw`\hat{s}` },
  "g.w": { tex: "w_i" },
  "g.s": { tex: "s" },
  "g.Cp": { tex: String.raw`\mathcal{C}^{+}` },
  "g.Cm": { tex: String.raw`\mathcal{C}^{-}` },
  "g.G": { tex: String.raw`\text{graded}` },
  "g.A": { tex: String.raw`\text{applicable}` },
  "g.k": { tex: "k^{*}(i)" },
  "g.K": { tex: "K" },
  "g.cik": { tex: "c_{ik}" },
  "g.tau": { tex: String.raw`\tau_k` },
  "g.r": { tex: "r_t" },
  "g.f": { tex: "f(s_i, g_k)" },
  "g.kappa": { tex: String.raw`\kappa` },
  "g.po": { tex: "p_o" },
  "g.pe": { tex: "p_e" },
  "g.n": { tex: String.raw`n_{\lambda}^{A},\, n_{\lambda}^{B}` },

  "q.logprob": { tex: String.raw`p(\text{yes})` },
  "q.jury": { tex: String.raw`v > \tfrac{1}{2}` },
  "q.cascade": { tex: String.raw`c_{ik} \ge \tau_k` },
  "q.decision": { tex: String.raw`\le 64` },
};
