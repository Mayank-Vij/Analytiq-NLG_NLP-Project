"""Static (PNG) charts for PDF/DOCX. Uses matplotlib so no browser is needed."""
from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.insights import _freq_for, agg_for

ACCENT, ACCENT2, GRID, INK = "#4F46E5", "#06B6D4", "#E5E7EB", "#1F2937"


def _fmt(v, _=None):
    a = abs(v)
    if a >= 1e9: return f"{v / 1e9:.1f}B"
    if a >= 1e6: return f"{v / 1e6:.1f}M"
    if a >= 1e3: return f"{v / 1e3:.0f}K"
    return f"{v:,.0f}" if a >= 100 else f"{v:.4g}"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors="#4B5563", labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def render_chart(spec: dict, df) -> bytes | None:
    """Return PNG bytes for a chart spec, or None if it cannot be drawn."""
    try:
        t = spec["type"]
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        if t == "time_series":
            d, m = spec["date"], spec["metric"]
            span = (df[d].max() - df[d].min()).days
            freq, unit = _freq_for(span)
            s = df.set_index(d)[m].resample(freq).agg(agg_for(m))
            ax.plot(s.index, s.values, color=ACCENT, linewidth=2, marker="o", markersize=3)
            ax.fill_between(s.index, s.values, color=ACCENT, alpha=0.08)
            x = np.arange(len(s))
            if len(s) > 2:
                k, b = np.polyfit(x, s.values, 1)
                ax.plot(s.index, k * x + b, color=ACCENT2, linestyle="--", linewidth=1.2, label="Linear trend")
                ax.legend(frameon=False, fontsize=8)
            ax.yaxis.set_major_formatter(_fmt)
            _style(ax, f"{m} by {unit}")
            fig.autofmt_xdate()
        elif t == "category_bar":
            c, m = spec["category"], spec["metric"]
            g = df.groupby(c)[m].agg(agg_for(m)).sort_values(ascending=False).head(10)[::-1]
            bars = ax.barh([str(i) for i in g.index], g.values, color=ACCENT)
            ax.bar_label(bars, labels=[_fmt(v) for v in g.values], fontsize=8, padding=3, color=INK)
            ax.xaxis.set_major_formatter(_fmt)
            ax.grid(axis="x", color=GRID, linewidth=0.6); ax.grid(axis="y", visible=False)
            _style(ax, f"{m} by {c}")
            ax.grid(axis="y", visible=False)
        elif t == "histogram":
            col = spec["column"]
            ax.hist(df[col].dropna(), bins=30, color=ACCENT, edgecolor="white", linewidth=0.5)
            med = df[col].median()
            ax.axvline(med, color=ACCENT2, linestyle="--", linewidth=1.4, label=f"Median {_fmt(med)}")
            ax.legend(frameon=False, fontsize=8)
            ax.xaxis.set_major_formatter(_fmt)
            _style(ax, f"Distribution of {col}")
        elif t == "scatter":
            x, y = spec["x"], spec["y"]
            d = df[[x, y]].dropna()
            if len(d) > 2500:
                d = d.sample(2500, random_state=0)
            ax.scatter(d[x], d[y], s=9, color=ACCENT, alpha=0.35, edgecolors="none")
            ax.set_xlabel(x, fontsize=8); ax.set_ylabel(y, fontsize=8)
            ax.xaxis.set_major_formatter(_fmt); ax.yaxis.set_major_formatter(_fmt)
            _style(ax, f"{x} vs {y}")
        else:
            plt.close(fig)
            return None
        fig.tight_layout()
        return _png(fig)
    except Exception:
        plt.close("all")
        return None
