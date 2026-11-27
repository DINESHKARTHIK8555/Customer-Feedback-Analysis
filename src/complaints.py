"""Rule-based complaint categorisation and common-term extraction.

IMPORTANT: categories come from simple keyword matching (see CATEGORY_KEYWORDS),
not from a trained model. A review matching no keyword is "Other"; reviews that
mention several topics get the category with the most keyword hits.
"""
from typing import Iterable, List

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from src.preprocessing import clean_text

CATEGORY_KEYWORDS = {
    "Product Quality": ["broke", "broken", "defective", "quality", "cheap", "flimsy", "damaged", "stopped",
                        "faulty", "poor", "scratched", "malfunction", "fell", "battery"],
    "Delivery": ["delivery", "shipping", "shipped", "arrived", "late", "delay", "delayed", "courier",
                 "package", "tracking", "lost", "packaging"],
    "Customer Service": ["service", "support", "staff", "rude", "refund", "response", "agent",
                         "helpline", "ignored", "representative", "manager", "complaint"],
    "Pricing": ["price", "expensive", "overpriced", "cost", "costly", "charge", "charged", "fee",
                "money", "pricey", "worth"],
}


def categorize_complaint(text: str) -> str:
    padded = f" {clean_text(text)} "
    scores = {cat: sum(1 for kw in kws if f" {kw} " in padded) for cat, kws in CATEGORY_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "Other"


def categorize_many(texts: Iterable[str]) -> List[str]:
    return [categorize_complaint(t) for t in texts]


def top_terms(texts: Iterable[str], n: int = 15, ngram_range=(1, 2)) -> pd.DataFrame:
    """Most frequent words/phrases (negations kept) in the given texts."""
    cleaned = [c for c in (clean_text(t) for t in texts) if c]
    if not cleaned:
        return pd.DataFrame(columns=["term", "count"])
    vec = CountVectorizer(ngram_range=ngram_range)
    X = vec.fit_transform(cleaned)
    df = pd.DataFrame({"term": vec.get_feature_names_out(), "count": X.sum(axis=0).A1})
    return df.sort_values("count", ascending=False).head(n).reset_index(drop=True)
