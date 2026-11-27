import pandas as pd
import pytest

from src.complaints import categorize_complaint, top_terms
from src.preprocessing import (DataValidationError, clean_text, prepare_text_dataframe,
                               prepare_training_dataframe, read_csv_safe)


def test_lowercase_and_noise_removal():
    assert clean_text("GREAT <b>product</b>!!! http://x.com 123") == "great product"


def test_negations_preserved():
    out = clean_text("This is NOT good, I never liked it and there is no support")
    for w in ("not", "never", "no"):
        assert w in out.split()


def test_contractions_become_not():
    assert "not" in clean_text("It doesn't work and I can't return it").split()


def test_non_string_returns_empty():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_missing_values_dropped():
    df = pd.DataFrame({"text": ["good item", None, "  ", "bad item"], "sentiment": ["positive", "negative", "negative", "negative"]})
    out = prepare_training_dataframe(df)
    assert len(out) == 2


def test_duplicates_removed():
    df = pd.DataFrame({"text": ["same review", "same review", "other review"], "sentiment": ["positive"] * 2 + ["negative"]})
    assert len(prepare_training_dataframe(df)) == 2


def test_missing_text_column():
    with pytest.raises(DataValidationError, match="Missing review text column"):
        prepare_text_dataframe(pd.DataFrame({"foo": [1, 2]}))


def test_missing_label_column_for_training():
    with pytest.raises(DataValidationError, match="No label column"):
        prepare_training_dataframe(pd.DataFrame({"text": ["a good one", "a bad one"]}))


def test_rating_mapped_to_sentiment():
    df = pd.DataFrame({"review": ["great stuff", "meh stuff", "awful stuff"], "rating": [5, 3, 1]})
    out = prepare_training_dataframe(df)
    assert set(out["sentiment"]) == {"Positive", "Neutral", "Negative"}


def test_invalid_file_format(csv_file):
    with pytest.raises(DataValidationError, match="Invalid file format"):
        read_csv_safe(csv_file("text\nhello", name="data.txt"))


def test_empty_csv(csv_file):
    with pytest.raises(DataValidationError):
        read_csv_safe(csv_file("", name="empty.csv"))


def test_missing_file():
    with pytest.raises(DataValidationError, match="not found"):
        read_csv_safe("nope.csv")


def test_complaint_categories():
    assert categorize_complaint("Delivery was late and the courier lost it") == "Delivery"
    assert categorize_complaint("Rude staff and no refund") == "Customer Service"
    assert categorize_complaint("Way too expensive, overpriced") == "Pricing"
    assert categorize_complaint("It broke, very poor quality") == "Product Quality"
    assert categorize_complaint("I dislike the colour") == "Other"


def test_top_terms_empty():
    assert top_terms([]).empty
