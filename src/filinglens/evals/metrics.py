"""Retrieval and answer metrics.

Retrieval: recall@k and MRR against gold evidence pages — no LLM needed.
Answers: numeric tolerance matching that understands financial formatting
($1,234.5 million, (4.5) accounting negatives, percents) and forgives unit
scale differences ("$1,577 million" vs "$1.577 billion" vs "1577").
"""
from __future__ import annotations

import re
from typing import Hashable, Sequence

# number with optional $, accounting parens, thousands separators, decimals,
# and a trailing scale word / percent sign
_NUM_RE = re.compile(
    r"(\()?\s*-?\s*\$?\s*"
    r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
    r"\s*(\))?\s*"
    r"(%|percent|billion|million|thousand|bn|mn|bil|mil|k\b|b\b|m\b)?",
    re.IGNORECASE,
)

_SCALES = {
    "billion": 1e9, "bn": 1e9, "bil": 1e9, "b": 1e9,
    "million": 1e6, "mn": 1e6, "mil": 1e6, "m": 1e6,
    "thousand": 1e3, "k": 1e3,
    "%": 1.0, "percent": 1.0,
}

# unit-scale mismatches we forgive when comparing pred vs gold
_FORGIVEN_RATIOS = (1.0, 1e2, 1e3, 1e6, 1e9)


def parse_numbers(text: str) -> list[float]:
    """Extract scaled numeric values from financial prose."""
    values: list[float] = []
    for m in _NUM_RE.finditer(text):
        open_paren, intpart, frac, close_paren, unit = m.groups()
        raw = float(intpart.replace(",", "") + (frac or ""))
        if open_paren and close_paren:  # accounting negative: (4.5) == -4.5
            raw = -raw
        if "-" in m.group(0).split(intpart)[0]:
            raw = -abs(raw)
        scale = _SCALES.get((unit or "").lower(), 1.0)
        values.append(raw * scale)
    return values


def _close(a: float, b: float, rel_tol: float) -> bool:
    if a == b:
        return True
    denom = max(abs(a), abs(b))
    if denom == 0:
        return True
    return abs(a - b) / denom <= rel_tol


def numeric_match(
    pred_text: str,
    gold_text: str,
    rel_tol: float = 0.02,
    scale_invariant: bool = True,
) -> bool:
    """True if every number in the gold text appears in the prediction.

    With scale_invariant, values matching after multiplying either side by
    100/1e3/1e6/1e9 count — this forgives unit-of-expression differences
    while still catching genuinely wrong figures.
    """
    gold_nums = parse_numbers(gold_text)
    if not gold_nums:
        return False  # nothing checkable; caller should use a judge instead
    pred_nums = parse_numbers(pred_text)
    ratios = _FORGIVEN_RATIOS if scale_invariant else (1.0,)
    for g in gold_nums:
        found = any(
            _close(p, g * r, rel_tol) or _close(p * r, g, rel_tol)
            for p in pred_nums
            for r in ratios
        )
        if not found:
            return False
    return True


def recall_at_k(ranked: Sequence[Hashable], gold: set, k: int) -> float:
    """1.0 if any gold item appears in the top-k, else 0.0."""
    if not gold:
        return 0.0
    return 1.0 if any(item in gold for item in ranked[:k]) else 0.0


def mrr(ranked: Sequence[Hashable], gold: set) -> float:
    """Reciprocal rank of the first gold item (0.0 if absent)."""
    for i, item in enumerate(ranked, start=1):
        if item in gold:
            return 1.0 / i
    return 0.0
