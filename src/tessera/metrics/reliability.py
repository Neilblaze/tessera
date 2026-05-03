"""How often an agent succeeds when you run it more than once.

``pass@k`` is the chance that at least one of ``k`` tries succeeds, the usual number
for code generation. ``pass^k`` is the chance that all ``k`` tries succeed, which is
what matters for an agent you want to deploy. Small agents often look fine on the
first and fall apart on the second.

Both use the unbiased estimators over ``n`` recorded tries with ``c`` successes,
from Chen et al. 2021 and Yao et al. 2024 (tau bench).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of ``k`` tries drawn from ``n`` succeeds."""
    _check(n, c, k)
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that all ``k`` tries drawn from ``n`` succeed."""
    _check(n, c, k)
    return comb(c, k) / comb(n, k)


def _check(n: int, c: int, k: int) -> None:
    if n < 1 or k < 1:
        raise ValueError("n and k must be at least 1")
    if not 0 <= c <= n:
        raise ValueError("c must be between 0 and n")
    if k > n:
        raise ValueError(f"k={k} needs at least {k} tries, got {n}")


def reliability(
    tries: Mapping[str, Sequence[bool]] | Sequence[Sequence[bool]],
    ks: Iterable[int] = (1, 2, 4, 8),
) -> dict[int, dict[str, float]]:
    """Mean ``pass@k`` and ``pass^k`` over tasks, for each ``k``.

    ``tries`` holds one list of outcomes per task. Tasks with fewer than ``k`` tries
    are left out of that ``k``, and ``tasks`` in the result says how many counted.
    """
    groups = list(tries.values()) if isinstance(tries, Mapping) else list(tries)
    out: dict[int, dict[str, float]] = {}
    for k in ks:
        usable = [g for g in groups if len(g) >= k]
        if not usable:
            continue
        at = [pass_at_k(len(g), sum(map(bool, g)), k) for g in usable]
        hat = [pass_hat_k(len(g), sum(map(bool, g)), k) for g in usable]
        out[k] = {
            "pass@k": sum(at) / len(at),
            "pass^k": sum(hat) / len(hat),
            "tasks": float(len(usable)),
        }
    return out
