from src.preprocessing import clean_review_text

def test_empty_and_missing():
    assert clean_review_text(None) == ""
    assert clean_review_text("  ") == ""

def test_html_and_whitespace():
    assert clean_review_text("<b>Love</b>  this") == "Love this"
