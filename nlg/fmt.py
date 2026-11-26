"""Number formatting shared by every template so output is consistent."""


def num(v) -> str:
    if v is None:
        return "n/a"
    a = abs(v)
    if a >= 1e9:
        return f"{v / 1e9:.2f}B"
    if a >= 1e6:
        return f"{v / 1e6:.2f}M"
    if a >= 1e4:
        return f"{v / 1e3:.1f}K"
    if float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:,.2f}"


def pct(v, signed: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{v:+.1f}%" if signed else f"{v:.1f}%"


def label(metric: str, agg: str) -> str:
    return f"Total {metric}" if agg == "sum" else f"Average {metric}"
