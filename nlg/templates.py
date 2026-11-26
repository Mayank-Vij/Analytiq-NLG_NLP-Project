"""
Template-based natural language generation.

Each function turns computed facts into sentences. No LLM is involved, so
every number in the output is traceable to the data. `tone` is either
"executive" (plain, outcome-focused) or "technical" (adds statistics).
"""
from __future__ import annotations

from .fmt import label, num, pct
from .report import Section


def _rec(n: int) -> str:
    return "record" if n == 1 else "records"


# ── helpers ───────────────────────────────────────────────────────────────────
def _trend_sentence(t: dict) -> str:
    m, d, h = t["metric"], t["direction"], t["half_change_pct"]
    unit = t["unit"]
    if d == "upward":
        return (f"{m} shows an upward trend: the second half of the period averaged "
                f"{pct(abs(h))} higher per {unit} than the first half.")
    if d == "downward":
        return (f"{m} shows a downward trend: the second half of the period averaged "
                f"{pct(abs(h))} lower per {unit} than the first half.")
    if d == "volatile":
        return (f"{m} fluctuates considerably from {unit} to {unit} without a clear "
                f"long-term direction.")
    return f"{m} remained broadly stable across the period."


# ── sections ──────────────────────────────────────────────────────────────────
def overview(f: dict, name: str) -> Section:
    o, q = f["overview"], f["quality"]
    kinds = f"{o['n_numeric']} numeric, {o['n_categorical']} categorical"
    if o["n_date"]:
        kinds += f", {o['n_date']} date"
    p = [f"This report analyses {name}, a dataset of {o['rows']:,} records and "
         f"{o['columns']} columns ({kinds})."]
    if o["date_col"]:
        p.append(f"Records in '{o['date_col']}' span {o['date_start']} to {o['date_end']}.")
    p.append(f"The source data is {pct(q['complete_pct'])} complete"
             + (f", and {q['duplicates']} duplicate rows were removed during cleaning."
                if q["duplicates"] else "."))
    return Section("Dataset Overview", paragraphs=p)


def key_metrics(f: dict, tone: str) -> Section | None:
    if not f["metrics"]:
        return None
    n = f["overview"]["rows"]
    paras, rows = [], []
    for m in f["metrics"]:
        lab = label(m["name"], m["agg"])
        head = m["total"] if m["agg"] == "sum" else m["mean"]
        s = f"{lab} is {num(head)}"
        if m["agg"] == "sum":
            s += f" across {n:,} records, averaging {num(m['mean'])} per record (median {num(m['median'])})."
        else:
            s += f" (median {num(m['median'])}, range {num(m['min'])} to {num(m['max'])})."
        if m["skew"] is not None and m["skew"] > 1 and m["mean"] > m["median"]:
            s += (f" The distribution is right-skewed: a small number of very large values "
                  f"pull the mean above the median.")
        if tone == "technical" and m["std"] is not None:
            s += f" Standard deviation is {num(m['std'])}"
            s += f" and skewness is {m['skew']:.2f}." if m["skew"] is not None else "."
        paras.append(s)
        rows.append([m["name"], "Sum" if m["agg"] == "sum" else "Mean", num(m["total"]),
                     num(m["mean"]), num(m["median"]), num(m["min"]), num(m["max"])])
    return Section(
        "Key Metrics", paragraphs=paras,
        table=(["Metric", "Aggregate", "Total", "Mean", "Median", "Min", "Max"], rows),
    )


def trends(f: dict, tone: str) -> list[Section]:
    out = []
    for t in f["trends"]:
        paras = [_trend_sentence(t)]
        agg_word = "total" if t["agg"] == "sum" else "average"
        paras.append(
            f"The {t['unit']}ly {agg_word} peaked in {t['peak_label']} at {num(t['peak_value'])} "
            f"and was lowest in {t['trough_label']} at {num(t['trough_value'])}."
        )
        lp = t["last_vs_prev_pct"]
        if lp is not None:
            verb = "rose" if lp > 0 else "fell"
            s = (f"The most recent {t['unit']} ({t['last_label']}) {verb} {pct(abs(lp))} "
                 f"compared with {t['prev_label']}.")
            if lp < -15:
                s += " If the final period is incomplete, this may overstate the decline."
            paras.append(s)
        if tone == "technical" and t["r2_pct"] is not None:
            paras.append(f"A linear fit over {t['n_periods']} {t['unit']}s explains "
                         f"{t['r2_pct']:.1f}% of the variance (R² = {t['r2']:.2f}).")
        out.append(Section(
            f"Trend: {t['metric']} Over Time", paragraphs=paras,
            chart={"type": "time_series", "date": t["date_col"], "metric": t["metric"]},
            caption=f"{label(t['metric'], t['agg'])} by {t['unit']}",
        ))
    return out


def segments(f: dict, tone: str) -> list[Section]:
    out = []
    for s in f["segments"]:
        top, bot, m, c = s["top"], s["bottom"], s["metric"], s["category"]
        paras = []
        if s["agg"] == "sum":
            p = (f"By {c}, '{top['name']}' leads on {m} with {num(top['value'])} "
                 f"({pct(top['share_pct'])} of the total), while '{bot['name']}' is lowest at "
                 f"{num(bot['value'])} ({pct(bot['share_pct'])}).")
            if s["gap_ratio"]:
                p += f" That is a {s['gap_ratio']:.1f}x gap between the best and weakest segment."
            paras.append(p)
            if s["top3_share_pct"] is not None:
                paras.append(f"The top three of {s['n_segments']} {c} values account for "
                             f"{pct(s['top3_share_pct'])} of {m}.")
            hdr = [c, m, "Share"]
            rows = [[r["name"], num(r["value"]), pct(r["share_pct"])] for r in s["table"]]
        else:
            paras.append(
                f"By {c}, '{top['name']}' has the highest average {m} at {num(top['value'])} "
                f"({pct(top['vs_avg_pct'], signed=True)} versus the overall average), "
                f"while '{bot['name']}' is lowest at {num(bot['value'])}.")
            hdr = [c, f"Avg {m}", "Vs overall"]
            rows = [[r["name"], num(r["value"]), pct(r["vs_avg_pct"], signed=True)] for r in s["table"]]
        out.append(Section(
            f"Segment Analysis: {m} by {c}", paragraphs=paras, table=(hdr, rows),
            chart={"type": "category_bar", "category": c, "metric": m},
            caption=f"{label(m, s['agg'])} by {c}",
        ))
    return out


def outliers(f: dict, tone: str) -> Section | None:
    if not f["outliers"]:
        return None
    paras = []
    for o in f["outliers"]:
        s = (f"{o['count']} {_rec(o['count'])} ({pct(o['pct'])}) of {o['metric']} {'falls' if o['count'] == 1 else 'fall'} outside the "
             f"normal range (IQR method)")
        if o["high_side"] and not o["low_side"]:
            s += f", all above the upper fence of {num(o['upper_fence'])}; the maximum is {num(o['max'])}."
        elif o["low_side"] and not o["high_side"]:
            s += f", all below the lower fence of {num(o['lower_fence'])}; the minimum is {num(o['min'])}."
        else:
            s += f" ({o['high_side']} high, {o['low_side']} low)."
        paras.append(s)
    paras.append("Extreme values can represent genuine large transactions or data-entry errors, "
                 "and they should be reviewed before drawing conclusions from averages.")
    first = f["outliers"][0]["metric"]
    return Section("Distribution and Outliers", paragraphs=paras,
                   chart={"type": "histogram", "column": first},
                   caption=f"Distribution of {first}")


def relationships(f: dict, tone: str) -> Section | None:
    if not f["correlations"]:
        return None
    paras = []
    for c in f["correlations"]:
        move = "tend to rise together" if c["direction"] == "positive" else "tend to move in opposite directions"
        s = f"{c['a']} and {c['b']} show a {c['strength']} {c['direction']} correlation (r = {c['r']:.2f}), so they {move}."
        paras.append(s)
    paras.append("Correlation does not establish causation; these links indicate where to look, not why.")
    top = f["correlations"][0]
    return Section("Relationships Between Metrics", paragraphs=paras,
                   chart={"type": "scatter", "x": top["a"], "y": top["b"]},
                   caption=f"{top['a']} vs {top['b']}")


def quality(f: dict) -> Section:
    q = f["quality"]
    paras = [f"Overall completeness is {pct(q['complete_pct'])}."]
    if q["worst_columns"]:
        parts = ", ".join(f"{w['name']} ({pct(w['missing_pct'])} missing)" for w in q["worst_columns"])
        paras.append(f"Columns with notable gaps: {parts}. Missing values were imputed during "
                     f"cleaning, so figures involving these columns are less reliable.")
    else:
        paras.append(f"No column has more than {q['missing_threshold_pct']}% missing values.")
    if q["duplicates"]:
        paras.append(f"{q['duplicates']} exact duplicate rows were found and removed.")
    return Section("Data Quality Notes", paragraphs=paras)


# ── recommendations (rule-based, every rule keyed to a computed fact) ─────────
def recommendations(f: dict) -> list[str]:
    recs: list[str] = []
    for s in f["segments"]:
        n = s["n_segments"]
        top, bot = s["top"], s["bottom"]
        if s["agg"] == "sum" and top["share_pct"] is not None and top["share_pct"] >= max(35.0, 140.0 / n):
            recs.append(
                f"Reduce dependence on '{top['name']}', which contributes {pct(top['share_pct'])} of "
                f"{s['metric']} by {s['category']}; grow '{bot['name']}', currently the weakest segment.")
        elif s["agg"] == "mean" and top["vs_avg_pct"] is not None and top["vs_avg_pct"] >= 15:
            recs.append(f"Study what drives the higher average {s['metric']} in '{top['name']}' "
                        f"({pct(top['vs_avg_pct'], signed=True)} versus overall) and apply it elsewhere.")
        if s["gap_ratio"] and s["gap_ratio"] >= 2:
            recs.append(f"Investigate why '{bot['name']}' trails '{top['name']}' by {s['gap_ratio']:.1f}x on "
                        f"{s['metric']} (pricing, coverage, or demand).")
    by_dir: dict[str, list[dict]] = {}
    for t in f["trends"]:
        by_dir.setdefault(t["direction"], []).append(t)
    for d, ts in by_dir.items():
        names = " and ".join(t["metric"] for t in ts)
        if d == "upward":
            recs.append(f"Sustain the growth in {names}: identify what changed in the later part of the "
                        f"period and make it repeatable.")
        elif d == "downward":
            recs.append(f"Investigate the decline in {names} (second half {pct(abs(ts[0]['half_change_pct']))} "
                        f"below the first{' for ' + ts[0]['metric'] if len(ts) > 1 else ''}) and set a recovery target.")
        elif d == "volatile":
            recs.append(f"Reduce volatility in {names} with demand forecasting or smoother planning.")
    for o in f["outliers"][:1]:
        recs.append(f"Review the {o['count']} extreme {o['metric']} {_rec(o['count'])} ({pct(o['pct'])} of rows) to confirm "
                    f"{'it is' if o['count'] == 1 else 'they are'} valid before using averages in decisions.")
    for c in f["correlations"][:1]:
        if c["direction"] == "positive":
            recs.append(f"Because {c['a']} and {c['b']} move together (r = {c['r']:.2f}), track {c['a']} as an "
                        f"early indicator for {c['b']}.")
        else:
            recs.append(f"{c['a']} and {c['b']} move in opposite directions (r = {c['r']:.2f}); "
                        f"check for a trade-off between them.")
    for w in f["quality"]["worst_columns"][:1]:
        recs.append(f"Improve data capture for '{w['name']}' ({pct(w['missing_pct'])} missing) so future "
                    f"reports rest on complete data.")
    return recs[:6] or ["No strong issues were detected; continue monitoring the key metrics periodically."]


def executive_summary(f: dict, name: str) -> tuple[list[str], list[str]]:
    """Returns (paragraphs, key-finding bullets)."""
    o = f["overview"]
    lead = f"This report analyses {name} ({o['rows']:,} records"
    lead += f", {o['date_start']} to {o['date_end']})." if o["date_col"] else ")."
    findings: list[str] = []
    if f["metrics"]:
        m = f["metrics"][0]
        head = m["total"] if m["agg"] == "sum" else m["mean"]
        findings.append(f"{label(m['name'], m['agg'])} is {num(head)}.")
    if f["trends"]:
        findings.append(_trend_sentence(f["trends"][0]))
    if f["segments"]:
        s = f["segments"][0]
        t = s["top"]
        if s["agg"] == "sum":
            findings.append(f"'{t['name']}' is the leading {s['category']} with {pct(t['share_pct'])} of {s['metric']}.")
        else:
            findings.append(f"'{t['name']}' has the highest average {s['metric']} by {s['category']}.")
    if f["outliers"]:
        x = f["outliers"][0]
        findings.append(f"{x['count']} extreme {x['metric']} {_rec(x['count'])} ({pct(x['pct'])}) {'warrants' if x['count'] == 1 else 'warrant'} review.")
    elif f["quality"]["worst_columns"]:
        w = f["quality"]["worst_columns"][0]
        findings.append(f"{w['name']} has {pct(w['missing_pct'])} missing values.")
    return [lead + " Key findings:"], findings
