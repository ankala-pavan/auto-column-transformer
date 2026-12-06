"""Detect numeric / categorical / text / datetime columns."""
import pandas as pd


def is_text_like(s: pd.Series) -> bool:
    """Heuristic: is this string column free-form text (not a category/ID)?"""
    s = s.dropna().astype(str)
    if s.empty:
        return False
    uniq   = s.nunique() / len(s)
    words  = s.str.split().str.len().mean()
    spaces = s.str.contains(r'\s').mean()
    digits = s.str.contains(r'\d').mean()
    return (uniq > 0.7) and (words >= 3) and (spaces > 0.5) and (digits < 0.3)


def detect_column_types(df: pd.DataFrame) -> dict:
    """Return dict of {numeric, categorical, text, datetime, drop} column lists."""
    numeric_cols     = df.select_dtypes(include='number').columns.tolist()
    datetime_cols    = df.select_dtypes(include='datetime64').columns.tolist()
    object_cols      = df.select_dtypes(include='object').columns.tolist()

    text_cols, category_cols = [], []
    for col in object_cols:
        (text_cols if is_text_like(df[col]) else category_cols).append(col)

    # drop columns that are entirely NaN (breaks imputers/scalers)
    def has_data(c): return df[c].notna().any()
    numeric_cols  = [c for c in numeric_cols  if has_data(c)]
    datetime_cols = [c for c in datetime_cols if has_data(c)]
    category_cols = [c for c in category_cols if has_data(c)]
    text_cols     = [c for c in text_cols     if has_data(c)]

    return {
        'numeric':     numeric_cols,
        'categorical': category_cols,
        'text':        text_cols,
        'datetime':    datetime_cols,
    }