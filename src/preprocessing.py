"""Text cleaning and dataset validation helpers.

Design notes
- Negation words (not, no, never, ...) are KEPT because they flip sentiment.
- No statistical fitting happens here, so there is no data leakage. TF-IDF is
  fitted inside the scikit-learn Pipeline, on training data only.
"""
import re
from typing import Optional

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATIONS = {
    "not", "no", "never", "nor", "none", "nothing", "neither", "cannot",
    "hardly", "barely", "without",
}
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS

TEXT_COLUMNS = ["text", "review", "review_text", "reviewtext", "feedback", "comment", "content", "body"]
LABEL_COLUMNS = ["sentiment", "label", "class", "target"]
RATING_COLUMNS = ["rating", "stars", "score", "overall"]
DATE_COLUMNS = ["date", "timestamp", "time", "reviewtime", "created_at"]
LABEL_MAP = {"positive": "Positive", "pos": "Positive", "negative": "Negative",
             "neg": "Negative", "neutral": "Neutral", "neu": "Neutral"}


class DataValidationError(ValueError):
    """Raised when an input file or DataFrame cannot be used."""


def clean_text(text) -> str:
    """Lowercase, expand contractions, strip noise, drop stop words (keep negations)."""
    if not isinstance(text, str):
        return ""
    t = text.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = t.replace("\u2019", "'")
    t = re.sub(r"\bwon't\b", "will not", t)
    t = re.sub(r"\bcan't\b", "can not", t)
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    tokens = [w for w in t.split() if len(w) > 1 and w not in STOP_WORDS]
    return " ".join(tokens)


def _find_column(df: pd.DataFrame, candidates) -> Optional[str]:
    lowered = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    return None


def read_csv_safe(file_or_path) -> pd.DataFrame:
    """Read a CSV from a path or file-like object; raise DataValidationError on problems."""
    name = str(getattr(file_or_path, "name", file_or_path))
    if not name.lower().endswith(".csv"):
        raise DataValidationError("Invalid file format: please provide a .csv file.")
    try:
        df = pd.read_csv(file_or_path)
    except FileNotFoundError:
        raise DataValidationError(f"File not found: {name}")
    except pd.errors.EmptyDataError:
        raise DataValidationError("The CSV file is empty.")
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"The file could not be parsed as CSV: {exc}")
    if df.empty:
        raise DataValidationError("The CSV file contains no rows.")
    return df


def prepare_text_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a DataFrame that has review text (labels optional).

    Returns a frame with columns: text, clean_text, [sentiment], [date].
    Drops missing/blank rows and exact duplicate reviews.
    """
    text_col = _find_column(df, TEXT_COLUMNS)
    if text_col is None:
        raise DataValidationError(
            f"Missing review text column. Expected one of: {', '.join(TEXT_COLUMNS)}. "
            f"Found: {', '.join(map(str, df.columns))}")
    out = pd.DataFrame({"text": df[text_col]})

    label_col = _find_column(df, LABEL_COLUMNS)
    rating_col = _find_column(df, RATING_COLUMNS)
    if label_col is not None:
        out["sentiment"] = df[label_col].astype(str).str.strip().str.lower().map(LABEL_MAP)
    elif rating_col is not None:
        r = pd.to_numeric(df[rating_col], errors="coerce")
        out["sentiment"] = pd.cut(r, bins=[0, 2, 3, 5], labels=["Negative", "Neutral", "Positive"]).astype(object)

    date_col = _find_column(df, DATE_COLUMNS)
    if date_col is not None:
        out["date"] = pd.to_datetime(df[date_col], errors="coerce")

    out = out.dropna(subset=["text"])
    out["text"] = out["text"].astype(str).str.strip()
    out = out[out["text"] != ""]
    out = out.drop_duplicates(subset="text").reset_index(drop=True)
    out["clean_text"] = out["text"].map(clean_text)
    out = out[out["clean_text"] != ""].reset_index(drop=True)
    if out.empty:
        raise DataValidationError("No usable reviews remain after cleaning.")
    return out


def prepare_training_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Like prepare_text_dataframe but labels are required and must be valid."""
    out = prepare_text_dataframe(df)
    if "sentiment" not in out.columns:
        raise DataValidationError(
            "No label column found. Provide 'sentiment' (Positive/Negative/Neutral) or a numeric 'rating' (1-5).")
    out = out.dropna(subset=["sentiment"]).reset_index(drop=True)
    if out["sentiment"].nunique() < 2:
        raise DataValidationError("Need at least two sentiment classes to train.")
    return out
