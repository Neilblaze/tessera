# Scoring

Every criterion has a weight. Positive weights are things you want to see, negative weights are mistakes. The judge answers YES or NO for each criterion on its own, and the score is

$$
s = \mathrm{clip}\left(\frac{\sum_i w_i v_i}{\sum_{i \mid w_i > 0} w_i},\ 0,\ 1\right)
$$

where $v_i$ is 1 when the judge said YES and 0 otherwise. A rubric that only lists mistakes starts at 1 and loses points for each one it finds.

$$
s_{\text{penalties only}} = 1 + \frac{\sum_i w_i v_i}{\sum_i \lvert w_i \rvert}
$$

A few things change the picture.

- **Scales.** A criterion with a `scale` is rated instead of checked, and the level is
  mapped onto $[0, 1]$ before it goes into the sum.
- **Critical criteria** multiply the final score by $v_i$, or by $1 - v_i$ for a
  critical mistake, so missing one sends the score to zero.
- **N/A.** Criteria with `allow_na` that don't apply to the question drop out of both
  sums.
- **Errors.** A criterion the judge never answered is left out by default and lowers
  `coverage` instead of the score. Set `on_error="fail"` to count it as missed, or
  `"raise"` to stop.

With sections, each section $k$ gets a score $s_k$ as above, a critical criterion gates only its own section, and

$$
s = \frac{\sum_k W_k s_k}{\sum_k W_k}
$$

over the sections that had anything to grade.
