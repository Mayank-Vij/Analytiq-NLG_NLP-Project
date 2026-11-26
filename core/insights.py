"""
Facts engine.

Turns a cleaned DataFrame into a dictionary of *computed* facts (trends,
segment leaders, outliers, correlations, data-quality notes). Everything the
report says is derived from this dictionary, so no number in the report is
invented. All percentages are stored in percent units (12.4 means 12.4%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_ID_WORDS = ("id", "code", "key", "zip", "postal", "row", "index", "phone", "sku", "uuid")
_VALUE_WORDS = (
    "sales", "revenue", "profit", "income", "amount", "cost", "spend",
    "total", "turnover", "earning", "expense", "value",
)
_MEAN_WORDS = (
    "rate", "pct", "percent", "ratio", "price", "discount", "margin",
    "score", "age", "rating", "temp", "average", "avg",
)


def agg_for(col: str) -> str:
    """Totals make sense for sales/quantity; averages for rates/prices/scores."""
    name = col.lower()
    return "mean" if any(w in name for w in _MEAN_WORDS) else "sum"


def _f(x):
    """Plain python float (JSON-safe), None for NaN."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) or np.isinf(x) else x


def select_metrics(df: pd.DataFrame, semantics: dict, limit: int = 3) -> list[str]:
    """Business metrics: numeric, not ID-like, more than 5 distinct values."""
    out = []
    for c in semantics.get("numeric", []):
        if c not in df.columns or any(w in c.lower() for w in _ID_WORDS):
            continue
        if df[c].nunique() <= 5:
            continue
        out.append(c)
    # business-value metrics first (sales, revenue, profit ...), then column order
    out.sort(key=lambda c: 0 if any(w in c.lower() for w in _VALUE_WORDS) else 1)
    return out[:limit]


def _freq_for(span_days: int) -> tuple[str, str]:
    if span_days <= 45:
        return "D", "day"
    if span_days <= 800:
        return "MS", "month"
    if span_days <= 1800:
        return "QS", "quarter"
    return "YS", "year"


def _label(ts: pd.Timestamp, freq: str) -> str:
    if freq == "D":
        return ts.strftime("%d %b %Y")
    if freq == "MS":
        return ts.strftime("%b %Y")
    if freq == "QS":
        return f"Q{(ts.month - 1) // 3 + 1} {ts.year}"
    return str(ts.year)


def _metric_stats(s: pd.Series, col: str) -> dict:
    s = s.dropna()
    return {
        "name": col,
        "agg": agg_for(col),
        "total": _f(s.sum()),
        "mean": _f(s.mean()),
        "median": _f(s.median()),
        "std": _f(s.std()),
        "min": _f(s.min()),
        "max": _f(s.max()),
        "skew": _f(s.skew()),
        "cv": _f(s.std() / abs(s.mean()) * 100) if s.mean() else None,
    }


def _trend(df: pd.DataFrame, date_col: str, metric: str) -> dict | None:
    d = df[[date_col, metric]].dropna()
    if len(d) < 5:
        return None
    span = (d[date_col].max() - d[date_col].min()).days
    freq, unit = _freq_for(span)
    agg = agg_for(metric)
    series = d.set_index(date_col)[metric].resample(freq).agg(agg)
    series = series[series.index.notna()]
    series = series.dropna()
    if len(series) < 3:
        return None

    vals = series.values.astype(float)
    x = np.arange(len(vals))
    slope, intercept = np.polyfit(x, vals, 1)
    fit = slope * x + intercept
    ss_res = float(((vals - fit) ** 2).sum())
    ss_tot = float(((vals - vals.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    mean_v = float(vals.mean()) or 1.0
    drift_pct = slope * (len(vals) - 1) / abs(mean_v) * 100  # total drift as % of mean

    half = len(vals) // 2
    h1, h2 = float(vals[:half].mean()), float(vals[-half:].mean())
    half_change = (h2 - h1) / abs(h1) * 100 if h1 else 0.0
    cv = vals.std() / abs(mean_v)

    if abs(half_change) >= 10 and np.sign(slope) == np.sign(half_change):
        direction = "upward" if half_change > 0 else "downward"
    elif cv > 0.35:
        direction = "volatile"
    else:
        direction = "stable"

    first, last = float(vals[0]), float(vals[-1])
    change = (last - first) / abs(first) * 100 if first else None
    prev = float(vals[-2])
    last_vs_prev = (last - prev) / abs(prev) * 100 if prev else None
    pk, tr = int(np.argmax(vals)), int(np.argmin(vals))

    return {
        "metric": metric,
        "date_col": date_col,
        "agg": agg,
        "unit": unit,
        "freq": freq,
        "n_periods": int(len(vals)),
        "first_label": _label(series.index[0], freq),
        "last_label": _label(series.index[-1], freq),
        "first_value": _f(first),
        "last_value": _f(last),
        "change_pct": _f(change),
        "last_vs_prev_pct": _f(last_vs_prev),
        "prev_label": _label(series.index[-2], freq),
        "direction": direction,
        "half_change_pct": _f(half_change),
        "r2": _f(r2),
        "r2_pct": _f(r2 * 100),
        "peak_label": _label(series.index[pk], freq),
        "peak_value": _f(vals[pk]),
        "trough_label": _label(series.index[tr], freq),
        "trough_value": _f(vals[tr]),
        "start": series.index[0].strftime("%d %b %Y"),
        "end": d[date_col].max().strftime("%d %b %Y"),
    }


def _segment(df: pd.DataFrame, cat: str, metric: str) -> dict | None:
    agg = agg_for(metric)
    g = df.groupby(cat)[metric].agg(agg).dropna().sort_values(ascending=False)
    if len(g) < 2:
        return None
    total = float(g.sum())
    overall_mean = float(df[metric].mean()) or 1.0
    rows = []
    for name, v in g.head(5).items():
        rows.append({
            "name": str(name),
            "value": _f(v),
            "share_pct": _f(v / total * 100) if agg == "sum" and total else None,
            "vs_avg_pct": _f((v / overall_mean - 1) * 100) if agg == "mean" else None,
        })
    top_name, top_val = str(g.index[0]), float(g.iloc[0])
    bot_name, bot_val = str(g.index[-1]), float(g.iloc[-1])
    return {
        "category": cat,
        "metric": metric,
        "agg": agg,
        "n_segments": int(len(g)),
        "top": rows[0],
        "bottom": {
            "name": bot_name,
            "value": _f(bot_val),
            "share_pct": _f(bot_val / total * 100) if agg == "sum" and total else None,
        },
        "top3_share_pct": _f(g.head(3).sum() / total * 100) if agg == "sum" and total and len(g) > 4 else None,
        "gap_ratio": _f(top_val / bot_val) if bot_val > 0 else None,
        "table": rows,
    }


def _outliers(s: pd.Series, col: str) -> dict | None:
    s = s.dropna()
    if len(s) < 20:
        return None
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return None
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (s < lo) | (s > hi)
    n = int(mask.sum())
    if n == 0:
        return None
    return {
        "metric": col,
        "count": n,
        "pct": _f(n / len(s) * 100),
        "upper_fence": _f(hi),
        "lower_fence": _f(lo),
        "max": _f(s.max()),
        "min": _f(s.min()),
        "high_side": int((s > hi).sum()),
        "low_side": int((s < lo).sum()),
    }


def _correlations(df: pd.DataFrame, cols: list[str], min_abs: float = 0.5, limit: int = 3) -> list[dict]:
    cols = [c for c in cols if df[c].nunique() > 5]
    if len(cols) < 2:
        return []
    corr = df[cols].corr()
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= min_abs:
                pairs.append((a, b, float(r)))
    pairs.sort(key=lambda t: -abs(t[2]))
    out = []
    for a, b, r in pairs[:limit]:
        strength = "very strong" if abs(r) >= 0.8 else "strong" if abs(r) >= 0.65 else "moderate"
        out.append({"a": a, "b": b, "r": _f(r), "strength": strength,
                    "direction": "positive" if r > 0 else "negative"})
    return out


def compute_facts(df, semantics, profile, raw_df=None) -> dict:
    metrics = select_metrics(df, semantics)
    date_cols = [c for c in semantics.get("date", [])
                 if c in df.columns and pd.api.types.is_datetime64_any_dtype(df[c])]
    cats = [c for c in semantics.get("categorical", [])
            if c in df.columns and 2 <= df[c].nunique() <= 30]

    facts: dict = {
        "overview": {
            "rows": int(len(df)),
            "columns": int(df.shape[1]),
            "n_numeric": len(profile.get("numeric_cols", [])),
            "n_categorical": len(semantics.get("categorical", [])),
            "n_date": len(date_cols),
            "date_col": date_cols[0] if date_cols else None,
            "date_start": df[date_cols[0]].min().strftime("%d %b %Y") if date_cols else None,
            "date_end": df[date_cols[0]].max().strftime("%d %b %Y") if date_cols else None,
        },
        "metrics": [_metric_stats(df[m], m) for m in metrics],
        "trends": [],
        "segments": [],
        "outliers": [],
        "correlations": _correlations(df, metrics + [
            c for c in semantics.get("numeric", []) if c not in metrics
            and not any(w in c.lower() for w in _ID_WORDS)][:6]),
        "quality": {},
    }

    if date_cols:
        for m in metrics[:2]:
            t = _trend(df, date_cols[0], m)
            if t:
                facts["trends"].append(t)

    for cat in cats[:2]:
        for m in metrics[:1]:
            s = _segment(df, cat, m)
            if s:
                facts["segments"].append(s)

    for m in metrics:
        o = _outliers(df[m], m)
        if o:
            facts["outliers"].append(o)

    src = raw_df if raw_df is not None else df
    miss = src.isnull().mean() * 100
    worst = miss[miss > 5].sort_values(ascending=False).head(3)
    facts["quality"] = {
        "missing_pct": _f(src.isnull().mean().mean() * 100),
        "complete_pct": _f(100 - src.isnull().mean().mean() * 100),
        "missing_threshold_pct": 5,
        "duplicates": int(len(src) - len(src.drop_duplicates())),
        "worst_columns": [{"name": str(k), "missing_pct": _f(v)} for k, v in worst.items()],
    }
    return facts
