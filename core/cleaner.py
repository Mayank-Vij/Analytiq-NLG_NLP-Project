import pandas as pd


def _is_text(series: pd.Series) -> bool:
    """True for object or string dtype (pandas 3 uses a dedicated str dtype)."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _to_datetime(series: pd.Series) -> pd.Series:
    """Parse dates; retry day-first (dd/mm/yyyy) when month-first parses poorly."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mf = pd.to_datetime(series, errors="coerce")
        if mf.notna().mean() >= 0.95:
            return mf
        df_ = pd.to_datetime(series, errors="coerce", dayfirst=True)
        return df_ if df_.notna().sum() > mf.notna().sum() else mf


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.drop_duplicates(inplace=True)

    # Date detection FIRST (before numeric coercion)
    for col in df.columns:
        if _is_text(df[col]) and any(
            kw in col.lower() for kw in ["date", "time", "year", "month", "day"]
        ):
            parsed = _to_datetime(df[col])
            if parsed.notna().mean() > 0.6:
                df[col] = parsed
                continue

    # Numeric coercion for remaining object cols
    for col in df.columns:
        if _is_text(df[col]):
            cleaned = df[col].str.replace(",", "", regex=False).str.strip()
            converted = pd.to_numeric(cleaned, errors="coerce")
            if converted.notna().mean() > 0.7:
                df[col] = converted

    # Fill missing values
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            pass
        else:
            df[col] = df[col].fillna("Unknown")

    return df
