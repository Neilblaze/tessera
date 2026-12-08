"""Criteria that only apply once others hold.

A criterion with ``requires`` names criteria of the same rubric that must hold
first, like "the steps are in the right order" after "gives the steps". A
prerequisite holds when its verdict is met. For a scaled criterion that is a level at
or above the middle of its scale, the same line that marks it met in results, and for
a check a value of at least 0.5.

When a prerequisite came out unmet or N/A, the criterion that needs it is N/A, with
a reason like ``"skipped, needs gives-the-steps, which was not met"``, and it drops
out of the score like any N/A. A ``critical`` criterion skipped this way gates
nothing, since it didn't apply. A prerequisite the judge failed on doesn't count
against it, and the criterion is graded as usual. Chains work, a criterion whose
prerequisite was skipped is skipped too, and checks can be prerequisites and need
them.

Graders that ask criterion by criterion ask in layers, the criteria with nothing to
wait for first, so a skipped criterion costs no judge call. ``Batched`` asks
everything in its usual batches and ``Decision`` does when the rubric fits one
request, then the rule is applied. A rubric with no ``requires`` is graded exactly
as before.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from tessera.criterion import Criterion
from tessera.results import CriterionResult, Verdict

if TYPE_CHECKING:
    from tessera.rubric import Rubric

# how the reason of a skipped criterion starts
SKIPPED = "skipped, needs "

Ask = Callable[[list[Criterion]], Awaitable[Sequence[CriterionResult]]]


def used(rubric: Rubric) -> bool:
    """Whether any criterion of ``rubric`` requires another."""
    return any(c.requires for c in rubric.criteria)


def validate(criteria: Sequence[Criterion]) -> None:
    """Refuse an unknown id, a criterion that requires itself, and a loop."""
    ids = {c.id for c in criteria}
    unknown = [
        f"criterion {c.id!r} requires {need!r}, which is not in the rubric"
        for c in criteria
        for need in c.requires
        if need not in ids
    ]
    if unknown:
        raise ValueError("; ".join(unknown))
    selfish = [c.id for c in criteria if c.id in c.requires]
    if selfish:
        raise ValueError("; ".join(f"criterion {cid!r} requires itself" for cid in selfish))
    loop = _loop(criteria)
    if loop:
        names = [repr(cid) for cid in loop[:-1]]
        joined = ", ".join(names[:-1]) + f" and {names[-1]}"
        steps = ", ".join(f"{a} needs {b}" for a, b in zip(loop, loop[1:], strict=False))
        raise ValueError(f"criteria {joined} require each other in a loop, {steps}")


def _loop(criteria: Sequence[Criterion]) -> list[str]:
    """The ids along one loop of requires, the first id repeated at the end, or []."""
    needs = {c.id: c.requires for c in criteria}
    state: dict[str, int] = {}
    path: list[str] = []

    def visit(cid: str) -> list[str]:
        state[cid] = 1
        path.append(cid)
        for need in needs[cid]:
            if state.get(need) == 1:
                return [*path[path.index(need) :], need]
            if need not in state:
                found = visit(need)
                if found:
                    return found
        path.pop()
        state[cid] = 2
        return []

    for c in criteria:
        if c.id not in state:
            found = visit(c.id)
            if found:
                return found
    return []


def order(criteria: Sequence[Criterion]) -> list[Criterion]:
    """``criteria`` with every criterion after the ones it requires, otherwise as given."""
    placed: set[str] = set()
    out: list[Criterion] = []
    left = list(criteria)
    while left:
        ready = [c for c in left if all(need in placed for need in c.requires)]
        if not ready:
            raise ValueError("criteria require each other in a loop")
        for c in ready:
            placed.add(c.id)
            out.append(c)
        left = [c for c in left if c.id not in placed]
    return out


def skipped(criterion: Criterion, need: str, verdict: Verdict) -> CriterionResult:
    """The N/A result of ``criterion``, whose prerequisite ``need`` came out ``verdict``."""
    why = "was not met" if verdict is Verdict.UNMET else "did not apply"
    result = CriterionResult.from_verdict(criterion, Verdict.NA, f"{SKIPPED}{need}, which {why}")
    return result.model_copy(update={"attempts": 0})


def blocked(criterion: Criterion, settled: Mapping[str, CriterionResult]) -> CriterionResult | None:
    """The skipped result of ``criterion`` when a prerequisite in ``settled`` didn't hold.

    A prerequisite that is met, failed or not known yet doesn't stop it.
    """
    for need in criterion.requires:
        found = settled.get(need)
        if found is None or found.verdict in (Verdict.MET, Verdict.ERROR):
            continue
        return skipped(criterion, need, found.verdict)
    return None


def settle(
    ordered: Sequence[Criterion], found: Mapping[str, CriterionResult]
) -> dict[str, CriterionResult]:
    """Every result in ``found`` with the rule applied, plus the skipped results of
    criteria not in it whose prerequisites already failed. ``ordered`` comes from
    :func:`order`."""
    out: dict[str, CriterionResult] = {}
    for c in ordered:
        stop = blocked(c, out)
        if stop is not None:
            out[c.id] = stop
        elif c.id in found:
            out[c.id] = found[c.id]
    return out


def apply(rubric: Rubric, results: Sequence[CriterionResult]) -> list[CriterionResult]:
    """``results`` with every criterion whose prerequisite didn't hold made N/A.

    For graders that grade everything first. A prerequisite with no result in
    ``results`` counts as not known, so what needs it stays as it is.
    """
    final = settle(order(rubric.criteria), {r.id: r for r in results})
    return [final.get(r.id, r) for r in results]


async def in_layers(
    rubric: Rubric, done: Mapping[str, CriterionResult], ask: Ask
) -> list[CriterionResult]:
    """Grade the criteria of ``rubric`` missing from ``done``, a layer at a time.

    ``done`` holds results known up front, the checks say. ``ask`` grades a list of
    criteria and returns their results. Each layer holds the criteria whose
    prerequisites are all settled by then, and the ones a prerequisite already ruled
    out are skipped without asking. Returns every result in rubric order.
    """
    ordered = order(rubric.criteria)
    # the layer after which each criterion's final result is known, -1 for up front
    known: dict[str, int] = {}
    for c in ordered:
        after = max((known[need] for need in c.requires), default=-1)
        known[c.id] = after if c.id in done else after + 1
    layers: dict[int, list[Criterion]] = {}
    for c in rubric.criteria:
        if c.id not in done:
            layers.setdefault(known[c.id], []).append(c)
    found = dict(done)
    for layer in sorted(layers):
        settled = settle(ordered, found)
        asked = []
        for c in layers[layer]:
            if c.id in settled:
                found[c.id] = settled[c.id]
            else:
                asked.append(c)
        if asked:
            for result in await ask(asked):
                found[result.id] = result
    final = settle(ordered, found)
    return [final[c.id] for c in rubric.criteria]
