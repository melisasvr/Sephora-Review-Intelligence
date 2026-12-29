from src.aspect_analysis import analyze_aspects
from src.complaint_detection import detect_complaints
from src.model_training import make_weak_labels
import pandas as pd

def test_aspect_mentions():
    result = analyze_aspects(["This moisturizer is hydrating and gentle."])
    assert "Hydration" in result.aspect.tolist()

def test_complaint_detection():
    result = detect_complaints(["This is overpriced and not worth the price."])
    assert not result.empty

def test_rating_weak_labels():
    labels = make_weak_labels(pd.Series([1,3,5]))
    assert labels.tolist() == ["Negative", "Neutral", "Positive"]
