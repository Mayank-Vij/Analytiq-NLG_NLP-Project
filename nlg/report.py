"""Plain data structures describing a generated report."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    table: tuple[list[str], list[list[str]]] | None = None   # (headers, rows)
    chart: dict | None = None                                 # chart spec, rendered by exporters
    caption: str | None = None

    def text(self) -> str:
        parts = list(self.paragraphs) + list(self.bullets)
        if self.table:
            parts += [" ".join(r) for r in self.table[1]]
        return "\n".join(parts)


@dataclass
class Report:
    title: str
    subtitle: str
    generated_at: str
    sections: list[Section]
    mode: str = "template"                     # "template" or "hybrid"
    notes: list[str] = field(default_factory=list)
    verification: dict = field(default_factory=dict)
    facts: dict = field(default_factory=dict)

    def full_text(self) -> str:
        return "\n".join(s.text() for s in self.sections)
