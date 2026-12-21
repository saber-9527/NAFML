"""
Candidate gene-combination rules for the E. coli synergy pipeline.

Each rule takes the gene-level effect profile of two single drugs and returns the
profile for the combination. A profile is a plain ``dict`` mapping gene name to a
fitness / effect value.

Conventions that every rule must honour
---------------------------------------
1. ``0`` is a REAL measurement, not a missing value. Never test a value for
   truthiness (``if not v``) — test ``v is None``.
2. A gene absent from a profile is MISSING (``None``), which is not the same as a
   measured ``0``.
3. Every rule is order-independent: ``f(a, b) == f(b, a)``.
4. No rule mutates its inputs; each returns a fresh dict.

Missing-value behaviour, shared by all five rules::

    (None, -2)   -> -2
    (-2, None)   -> -2
    (None, None) -> None

This module is standalone: it does not import, and must not be imported by, the
MOMA / GPR / flux-feature / ML pipeline.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

Fitness = Optional[float]
Profile = Dict[str, Fitness]

__all__ = [
    "combine_genes_current",
    "combine_genes_dominant",
    "combine_genes_additive",
    "combine_genes_mean",
    "combine_genes_interpolation",
    "RULES",
]


def _missing(v1: Fitness, v2: Fitness):
    """Return the resolved value when at most one side is present, else None.

    Returns a 1-tuple ``(value,)`` when the case is settled, or ``None`` when both
    values are present and the caller must apply the rule's own arithmetic. The
    tuple wrapper is what distinguishes "resolved to None" from "not applicable".
    """
    if v1 is None and v2 is None:
        return (None,)
    if v1 is None:
        return (v2,)
    if v2 is None:
        return (v1,)
    return None


def combine_genes_current(g1: Profile, g2: Profile) -> Profile:
    """Current baseline, reproduced verbatim from the existing pipeline.

    Both present:
        same sign  (v1 * v2 > 0) -> mean
        otherwise                -> min

    The sign test is ``v1 * v2 > 0``, which is FALSE whenever either value is 0.
    So a measured zero falls into the ``min`` branch, and in particular::

        (0, +2) -> min(0, 2)  =  0     # the positive effect is erased
        (0, -2) -> min(0, -2) = -2
        (0,  0) -> min(0, 0)  =  0

    This behaviour is preserved exactly. It is a real property of the baseline and
    is the main thing these candidate rules differ on.
    """
    all_genes = set(g1) | set(g2)
    combined: Profile = {}

    for g in all_genes:
        v1 = g1.get(g)
        v2 = g2.get(g)

        if v1 is None:
            combined[g] = v2
        elif v2 is None:
            combined[g] = v1
        else:
            if v1 * v2 > 0:
                combined[g] = (v1 + v2) / 2
            else:
                combined[g] = min(v1, v2)

    return combined


def combine_genes_dominant(g1: Profile, g2: Profile) -> Profile:
    """The stronger gene-level effect dominates.

    Both non-positive -> min
    Both non-negative -> max
    Mixed signs       -> min (negative effect takes priority)

    Both zero satisfies both of the first two branches and returns 0 either way.

    This is a candidate null model, not a claim about the biology.
    """
    combined: Profile = {}

    for g in set(g1) | set(g2):
        v1 = g1.get(g)
        v2 = g2.get(g)

        resolved = _missing(v1, v2)
        if resolved is not None:
            combined[g] = resolved[0]
        elif v1 <= 0 and v2 <= 0:
            combined[g] = min(v1, v2)
        elif v1 >= 0 and v2 >= 0:
            combined[g] = max(v1, v2)
        else:
            combined[g] = min(v1, v2)

    return combined


def combine_genes_additive(g1: Profile, g2: Profile) -> Profile:
    """Effects add: ``v1 + v2``. The additive null model."""
    combined: Profile = {}

    for g in set(g1) | set(g2):
        v1 = g1.get(g)
        v2 = g2.get(g)

        resolved = _missing(v1, v2)
        combined[g] = resolved[0] if resolved is not None else v1 + v2

    return combined


def combine_genes_mean(g1: Profile, g2: Profile) -> Profile:
    """Plain average of the two effects: ``(v1 + v2) / 2``."""
    combined: Profile = {}

    for g in set(g1) | set(g2):
        v1 = g1.get(g)
        v2 = g2.get(g)

        resolved = _missing(v1, v2)
        combined[g] = resolved[0] if resolved is not None else (v1 + v2) / 2

    return combined


def combine_genes_interpolation(g1: Profile, g2: Profile, alpha: float) -> Profile:
    """Continuous interpolation between Dominant and Additive.

        result = (1 - alpha) * dominant + alpha * additive

    ``alpha = 0`` reproduces :func:`combine_genes_dominant` exactly.
    ``alpha = 1`` reproduces :func:`combine_genes_additive` exactly.

    ``alpha`` must lie in [0, 1]; anything else raises ``ValueError`` rather than
    silently producing a result.
    """
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"alpha must be a real number, got {type(alpha).__name__}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must satisfy 0 <= alpha <= 1, got {alpha!r}")

    combined: Profile = {}

    for g in set(g1) | set(g2):
        v1 = g1.get(g)
        v2 = g2.get(g)

        resolved = _missing(v1, v2)
        if resolved is not None:
            combined[g] = resolved[0]
            continue

        if v1 <= 0 and v2 <= 0:
            dominant = min(v1, v2)
        elif v1 >= 0 and v2 >= 0:
            dominant = max(v1, v2)
        else:
            dominant = min(v1, v2)
        additive = v1 + v2

        combined[g] = (1.0 - alpha) * dominant + alpha * additive

    return combined


RULES: Dict[str, Callable[..., Profile]] = {
    "current": combine_genes_current,
    "dominant": combine_genes_dominant,
    "additive": combine_genes_additive,
    "mean": combine_genes_mean,
    "interpolation": combine_genes_interpolation,
}
