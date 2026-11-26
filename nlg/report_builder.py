"""
Report builder.

Pipeline:  data -> facts (core.insights) -> template NLG (nlg.templates)
           -> optional LLM rewrite of summary + recommendations
           -> faithfulness check (nlg.verify)

Works fully offline. If an LLM is enabled, its text is only kept when every
figure in it can be traced back to the computed facts; otherwise the
template text is used and a note is added to the report.
"""
from __future__ import annotations

from datetime import datetime

from core.insights import compute_facts
from . import templates as T
from .report import Report, Section
from .verify import verify_text

ALL_SECTIONS = ["metrics", "trends", "segments", "outliers", "relationships", "quality"]


def _llm_rewrite(summary_paras, findings, recs, body_text, name):
    """Returns (summary_paragraph, recs) or raises ValueError on failure."""
    from ai.llm_client import ask_llm

    prompt = f"""You are a business analyst writing a report on the dataset "{name}".
Below are VERIFIED FACTS computed from the data. Use ONLY these facts and numbers.
Do not invent, estimate, round differently, or calculate new numbers.

FACTS
{body_text}

DRAFT SUMMARY
{' '.join(summary_paras)}

DRAFT RECOMMENDATIONS
{chr(10).join('- ' + r for r in recs)}

TASK
1. Rewrite the draft summary as ONE fluent paragraph (max 110 words).
2. Rewrite the recommendations as 4-6 bullet points, each starting with "- ".
Keep every number exactly as written above.

OUTPUT FORMAT (exactly)
SUMMARY:
<paragraph>
RECOMMENDATIONS:
- <bullet>
"""
    out = ask_llm(prompt, max_tokens=700)
    if out.startswith("⚠️") or "SUMMARY:" not in out or "RECOMMENDATIONS:" not in out:
        raise ValueError("LLM unavailable or returned an unexpected format")
    summary = out.split("SUMMARY:", 1)[1].split("RECOMMENDATIONS:", 1)[0].strip()
    bullets = [l.strip()[2:].strip() for l in out.split("RECOMMENDATIONS:", 1)[1].splitlines()
               if l.strip().startswith(("- ", "• "))]
    if not summary or len(bullets) < 2:
        raise ValueError("LLM output was incomplete")
    return summary, bullets


def build_report(
    df, semantics, profile, raw_df=None, dataset_name: str = "the dataset",
    tone: str = "executive", use_llm: bool = False, include: list[str] | None = None,
) -> Report:
    include = include or ALL_SECTIONS
    facts = compute_facts(df, semantics, profile, raw_df)

    # 1. template body
    body: list[Section] = [T.overview(facts, dataset_name)]
    if "metrics" in include and (s := T.key_metrics(facts, tone)):
        body.append(s)
    if "trends" in include:
        body += T.trends(facts, tone)
    if "segments" in include:
        body += T.segments(facts, tone)
    if "outliers" in include and (s := T.outliers(facts, tone)):
        body.append(s)
    if "relationships" in include and (s := T.relationships(facts, tone)):
        body.append(s)
    if "quality" in include:
        body.append(T.quality(facts))

    summary_paras, findings = T.executive_summary(facts, dataset_name)
    recs = T.recommendations(facts)
    notes: list[str] = []
    mode = "template"

    # 2. optional LLM polish, gated by the faithfulness check
    if use_llm:
        body_text = "\n".join(s.text() for s in body)
        try:
            summary, llm_recs = _llm_rewrite(summary_paras, findings, recs, body_text, dataset_name)
            v1, v2 = verify_text(summary, facts), verify_text("\n".join(llm_recs), facts)
            if v1["unverified"]:
                notes.append("LLM summary contained figures not found in the data "
                             f"({', '.join(v1['unverified'][:4])}); template summary used instead.")
            else:
                summary_paras, mode = [summary], "hybrid"
            if v2["unverified"]:
                notes.append("LLM recommendations contained figures not found in the data "
                             f"({', '.join(v2['unverified'][:4])}); rule-based recommendations used instead.")
            else:
                recs, mode = llm_recs, "hybrid"
        except Exception as e:  # no key, network, rate limit, bad format ...
            notes.append(f"LLM step skipped ({e}); report generated from templates only.")

    summary_sec = Section("Executive Summary", paragraphs=summary_paras,
                          bullets=findings if mode == "template" or not use_llm or summary_paras[0].endswith("Key findings:") else [])
    rec_sec = Section("Recommendations", bullets=recs)
    sections = [summary_sec] + body + [rec_sec]

    report = Report(
        title=f"{dataset_name}: Automated Analysis Report",
        subtitle="Generated with Analytiq natural language generation",
        generated_at=datetime.now().strftime("%d %b %Y, %H:%M"),
        sections=sections, mode=mode, notes=notes, facts=facts,
    )
    report.verification = verify_text(report.full_text(), facts)
    return report
