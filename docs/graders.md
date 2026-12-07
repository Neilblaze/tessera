# Graders

A grader decides how the judge is asked. All of them take a judge object or a spec string like `ollama:qwen3:4b`.

| Grader | Judge calls | When to use it |
| --- | --- | --- |
| `PerCriterion` | one per criterion | the default, most stable on small judges |
| `Batched` | one per few criteria | long rubrics on a slow machine, skipped lines are re asked |
| `Holistic` | one per response | a quick overall score, no breakdown |
| `Logprob` | one per criterion | servers that return token probabilities, gives $p(\text{yes})$ |
| `Jury` | one per criterion per juror | a few small judges from different families that vote |
| `Cascade` | small first, bigger only when unsure | most criteria are easy, save the big judge for the rest |
| `Debate` | one per criterion per debater per round | judges that split, and one of them can say why |
| `Decision` | one per response, up to 64 criteria each | [decision models](decision-models.md) like Jev, Clef and Laya |

All of the chat graders retry replies they can't read with a short repair prompt, give thinking models more room when they run out mid thought, and cut long responses down the middle so the prompt fits the judge's context window.

Pick one with `grader=`.

`Holistic` hands the judge every criterion, checks included, so a check is only as good as the judge's reading of it and a critical one can't gate the score. `Holistic(judge, run_checks=True)` runs the checks in Python like the other graders, sends the judge only the rest, and scores the weighted mean of the two, where the judge's score carries the weight of the criteria it read. A failed critical check then gates the score.

When a `Batched` call fails outright, each of its criteria is asked again on its own, which during an outage means several more calls that fail the same way. `Batched(..., fallback="unreadable")` leaves those criteria ungraded at once, and only asks again one at a time when the reply couldn't be read or the prompt was too long for the server.

```python
from tessera import Batched

result = await rubric.grade(answer, grader=Batched("ollama:qwen3:4b", max_criteria=4))
```

## Comparing two responses

```python
from tessera import compare

result = await compare(old_answer, new_answer, "ollama:qwen3:4b", rubric=rubric)
print(result.winner, result.preference, result.consistency)
```

Every question is asked twice with the order swapped. Small judges tend to favour one position, and an answer that flips with the order is counted as a tie.
