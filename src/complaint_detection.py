from collections import Counter
import pandas as pd

COMPLAINT_RULES = {
    "High price / poor value": ["too expensive", "overpriced", "not worth", "pricey", "cost too much"],
    "Irritation / sensitivity": ["irritation", "irritated", "burning", "stinging", "redness", "rash"],
    "Unpleasant fragrance": ["strong scent", "bad smell", "chemical smell", "fragrance is", "too fragranced"],
    "Ineffective results": ["does not work", "didn't work", "no results", "no difference", "not effective"],
    "Packaging problems": ["pump broke", "broken pump", "leaking", "hard to dispense", "packaging broke"],
    "Uncomfortable texture": ["too sticky", "greasy", "pills up", "too thick", "unpleasant texture"],
}

def detect_complaints(texts: list[str]) -> pd.DataFrame:
    """Count review-level matches for transparent complaint phrase groups."""
    counts = Counter()
    examples = {}
    for text in texts:
        lower = str(text).lower()
        for category, phrases in COMPLAINT_RULES.items():
            matches = [p for p in phrases if p in lower]
            if matches:
                counts[category] += 1
                examples.setdefault(category, str(text)[:350])
    return pd.DataFrame([
        {"complaint": k, "review_count": v, "representative_excerpt": examples.get(k, "")}
        for k, v in counts.most_common()
    ], columns=["complaint", "review_count", "representative_excerpt"])
