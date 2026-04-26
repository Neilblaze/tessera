"""Comparing the tools an agent called with the ones it should have called.

No judge involved. This is the cheap, exact part of agent evaluation, and it is
worth running before asking any model for an opinion.

Match modes follow the usual trajectory match vocabulary.

    strict     same calls in the same order, nothing extra
    ordered    the expected calls appear in order, extras in between are fine
    unordered  same calls in any order, nothing extra
    subset     every call the agent made was expected, missing some is fine
    superset   every expected call was made, extras are fine
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from tessera.agents.trajectory import ToolCall, Trajectory

MatchMode = Literal["strict", "ordered", "unordered", "subset", "superset"]
ArgsMode = Literal["exact", "subset", "ignore"]
ArgsFn = Callable[[Mapping[str, Any], Mapping[str, Any]], bool]

CallLike = ToolCall | Mapping[str, Any] | str


def as_call(value: CallLike) -> ToolCall:
    """Accept a ToolCall, a ``{"name", "arguments"}`` dict or a bare tool name."""
    if isinstance(value, ToolCall):
        return value
    if isinstance(value, str):
        return ToolCall(name=value)
    return ToolCall(
        name=str(value.get("name", "")), arguments=value.get("arguments", value.get("args"))
    )


def same_value(a: Any, b: Any, *, rel_tol: float = 1e-6) -> bool:
    """Loose equality for arguments. Case and spacing in strings don't matter."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-9)
    if isinstance(a, str) and isinstance(b, str):
        return " ".join(a.lower().split()) == " ".join(b.lower().split())
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(same_value(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def args_match(expected: Mapping[str, Any], actual: Mapping[str, Any], mode: ArgsMode) -> bool:
    if mode == "ignore":
        return True
    if mode == "subset":
        return all(k in actual and same_value(v, actual[k]) for k, v in expected.items())
    return expected.keys() == actual.keys() and all(
        same_value(v, actual[k]) for k, v in expected.items()
    )


@dataclass(frozen=True)
class ToolMatch:
    """How the agent's calls line up with the expected ones."""

    passed: bool
    mode: MatchMode
    matched: int
    expected: int
    actual: int
    pairs: list[tuple[int, int]] = field(default_factory=list)
    missing: list[ToolCall] = field(default_factory=list)
    extra: list[ToolCall] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.matched / self.actual if self.actual else 1.0

    @property
    def recall(self) -> float:
        return self.matched / self.expected if self.expected else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def match_calls(
    expected: Sequence[CallLike],
    actual: Sequence[CallLike] | Trajectory,
    *,
    mode: MatchMode = "superset",
    args: ArgsMode | ArgsFn = "subset",
) -> ToolMatch:
    """Line up ``actual`` calls against ``expected`` ones.

    ``args`` decides when two calls with the same name count as the same call.
    The default, ``subset``, only checks the arguments you wrote down, so expected
    calls can leave out things like a request id.
    """
    want = [as_call(c) for c in expected]
    got = actual.tool_calls() if isinstance(actual, Trajectory) else [as_call(c) for c in actual]

    def same(i: int, j: int) -> bool:
        e, a = want[i], got[j]
        if e.name != a.name:
            return False
        if callable(args):
            return args(e.arguments, a.arguments)
        return args_match(e.arguments, a.arguments, args)

    if mode in ("strict", "ordered"):
        pairs = _in_order(len(want), len(got), same)
    else:
        pairs = _bipartite(len(want), len(got), same)

    n = len(pairs)
    if mode == "strict":
        passed = n == len(want) == len(got) and all(i == j for i, j in pairs)
    elif mode == "ordered":
        passed = n == len(want)
    elif mode == "unordered":
        passed = n == len(want) == len(got)
    elif mode == "subset":
        passed = n == len(got)
    else:
        passed = n == len(want)

    used_e = {i for i, _ in pairs}
    used_a = {j for _, j in pairs}
    return ToolMatch(
        passed=passed,
        mode=mode,
        matched=n,
        expected=len(want),
        actual=len(got),
        pairs=pairs,
        missing=[c for i, c in enumerate(want) if i not in used_e],
        extra=[c for j, c in enumerate(got) if j not in used_a],
    )


def _in_order(n: int, m: int, same: Callable[[int, int], bool]) -> list[tuple[int, int]]:
    """Longest common subsequence of calls, as index pairs."""
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if same(i, j):
                table[i][j] = table[i + 1][j + 1] + 1
            else:
                table[i][j] = max(table[i + 1][j], table[i][j + 1])
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < n and j < m:
        if same(i, j) and table[i][j] == table[i + 1][j + 1] + 1:
            pairs.append((i, j))
            i, j = i + 1, j + 1
        elif table[i + 1][j] >= table[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def _bipartite(n: int, m: int, same: Callable[[int, int], bool]) -> list[tuple[int, int]]:
    """Maximum matching between expected and actual calls, order ignored.

    Greedy matching undercounts when a loose expected call grabs an actual call a
    stricter one needed, so this uses augmenting paths. Call lists are short.
    """
    edges = [[j for j in range(m) if same(i, j)] for i in range(n)]
    owner: dict[int, int] = {}

    def assign(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(n):
        assign(i, set())
    return sorted((i, j) for j, i in owner.items())


def tool_f1(
    expected: Sequence[CallLike],
    actual: Sequence[CallLike] | Trajectory,
    *,
    args: ArgsMode | ArgsFn = "subset",
) -> float:
    """F1 over calls, order ignored."""
    return match_calls(expected, actual, mode="unordered", args=args).f1
