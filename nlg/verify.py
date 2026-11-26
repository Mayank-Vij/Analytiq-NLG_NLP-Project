"""
Faithfulness check.

Every number that appears in the report text must be traceable to the computed
facts (within display rounding). Used on the template text (should be 100 %)
and on LLM-written text, which is rejected if it contains untraceable figures.
Small whole numbers (0-10) are ignored because they are usually counts such as
"top 3" or "4 regions" rather than data figures.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)\s?([KMB]\b|%|x\b)?")
_SCALE = {"K": 1e3, "M": 1e6, "B": 1e9}


def _flatten(obj, out: list[float]):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _flatten(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _flatten(v, out)
    elif isinstance(obj, str):
        for m in re.finditer(r"\d+(?:\.\d+)?", obj):
            out.append(float(m.group()))


def fact_numbers(facts: dict) -> list[float]:
    out: list[float] = []
    _flatten(facts, out)
    return [abs(x) for x in out]


def extract_numbers(text: str):
    """Yield (token, value, tolerance) for each figure in text."""
    for m in _TOKEN.finditer(text):
        raw, suffix = m.group(1), m.group(2)
        clean = raw.replace(",", "")
        try:
            value = abs(float(clean))
        except ValueError:
            continue
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        scale = _SCALE.get(suffix or "", 1.0)
        tol = 0.5 * (10 ** -decimals) * scale * 1.01 + 1e-9
        if decimals == 0 and suffix is None and value <= 10:
            continue                      # counts like "top 3", "4 regions"
        yield m.group(0).strip(), value * scale, tol


def verify_text(text: str, facts: dict) -> dict:
    nums = fact_numbers(facts)
    total, bad = 0, []
    for token, value, tol in extract_numbers(text):
        total += 1
        if not any(abs(value - f) <= tol for f in nums):
            bad.append(token)
    ok = total - len(bad)
    return {
        "total": total,
        "verified": ok,
        "unverified": bad,
        "score": (ok / total * 100) if total else 100.0,
    }
