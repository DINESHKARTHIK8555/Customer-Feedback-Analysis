from src.complaints import categorize_complaint, categorize_many, top_terms


def test_known_categories():
    assert categorize_complaint("The delivery was late") == "Delivery"
    assert categorize_complaint("It broke and feels cheap") == "Product Quality"
    assert categorize_complaint("Rude staff and no refund") == "Customer Service"
    assert categorize_complaint("Far too expensive for what it is") == "Pricing"


def test_unmatched_is_other():
    assert categorize_complaint("zebra quantum") == "Other"


def test_categorize_many_and_top_terms():
    texts = ["late delivery", "late delivery again", "broke quickly"]
    assert categorize_many(texts) == ["Delivery", "Delivery", "Product Quality"]
    terms = top_terms(texts, n=3)
    assert len(terms) == 3 and terms.loc[0, "count"] >= terms.loc[2, "count"]
    assert top_terms([], n=3).empty
