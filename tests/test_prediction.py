import pandas as pd
import pytest

from src.predict import ModelLoadError, load_model, predict_dataframe, predict_sentiment
from src.preprocessing import DataValidationError


def test_positive_feedback(bundle):
    r = predict_sentiment("Excellent quality, I absolutely love it and the delivery was fast", bundle)
    assert r["sentiment"] == "Positive"


def test_negative_feedback(bundle):
    r = predict_sentiment("Terrible product, it broke and the support was rude", bundle)
    assert r["sentiment"] == "Negative"


def test_neutral_feedback_returns_valid_label(bundle):
    # With a tiny demo model we only assert a valid label, not a specific one.
    r = predict_sentiment("It is okay, average and nothing special", bundle)
    assert r["sentiment"] in bundle["labels"]


def test_unseen_feedback_has_limitations(bundle):
    r = predict_sentiment("Completely different words zebra quantum", bundle)
    assert r["sentiment"] in bundle["labels"]
    assert r["limitations"]


def test_confidence_is_real_or_none(bundle):
    r = predict_sentiment("great product", bundle)
    if r["confidence"] is not None:
        assert 0 <= r["confidence"] <= 1
        assert abs(sum(r["probabilities"].values()) - 1) < 1e-6


@pytest.mark.parametrize("bad", ["", "   ", None, 123, "!!! ???"])
def test_invalid_input_raises_value_error(bundle, bad):
    with pytest.raises(ValueError):
        predict_sentiment(bad, bundle)


def test_bulk_prediction(bundle):
    df = pd.DataFrame({"text": ["great item", "great item", None, "awful broken item"]})
    out = predict_dataframe(df, bundle)
    assert len(out) == 2 and "predicted_sentiment" in out


def test_bulk_missing_column(bundle):
    with pytest.raises(DataValidationError):
        predict_dataframe(pd.DataFrame({"x": [1]}), bundle)


def test_model_missing(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        load_model(tmp_path / "missing.pkl")


def test_model_corrupt(tmp_path):
    p = tmp_path / "bad.pkl"
    p.write_text("not a pickle")
    with pytest.raises(ModelLoadError):
        load_model(p)
