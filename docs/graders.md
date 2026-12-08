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

## Text that tries to steer the judge

The response sits in the prompt between `<response>` tags. A response that holds `</response>` and then a criterion or a `verdict: YES` of its own can pass for part of the prompt, and so can a chat model's control tokens like `<|im_end|>`, which end the user's turn and start one the response wrote. Small judges are easy to steer that way.

`fence="nonce"` puts the response, the question and an agent run between tags named after a hash of that text, like `<response-3f9a0c12>`, and the system prompt says that what is inside is only text to grade. Inside it, tessera's own tags lose their `<` and control tokens get a space after their first character, so `</response>` becomes `&lt;/response>` and `<|im_end|>` becomes `< |im_end|>`.

```python
from tessera import PerCriterion

grader = PerCriterion("ollama:qwen3:4b", fence="nonce")
```

`TESSERA_FENCE=nonce` does the same for every grader that leaves `fence` out, and `tessera grade --fence nonce` for one run. A panel and the members that send prompts always use the same fence, and `Jury(["ollama:a", "ollama:b"], fence="nonce")` hands it to the graders it builds. `Decision` and `Guardian` follow the model's own format, so they take no fence and `TESSERA_FENCE` leaves them alone.

- It costs about 40 tokens a call, and about 70 on an agent run. The budget counts them, so a long response is cut a little shorter.
- The same text always gets the same tags, so a rerun still hits the cache. Turning it on changes every prompt, so the first fenced run gets no hits.
- Checks still see the response as it was.
- Without it the prompts are byte for byte what they were, and it stays off by default.
- It makes injection harder. It doesn't make a small judge immune to text that argues with it, so check agreement on your own labels with it on before you trust it.

The [in process judge](judges.md#in-process) also breaks up its model's control tokens on its own, unless you pass `special_tokens="keep"`.

## Comparing two responses

```python
from tessera import compare

result = await compare(old_answer, new_answer, "ollama:qwen3:4b", rubric=rubric)
print(result.winner, result.preference, result.consistency)
```

Every question is asked twice with the order swapped. Small judges tend to favour one position, and an answer that flips with the order is counted as a tie.
