from collections import Counter
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

def discover_topics(texts: list[str], max_features: int = 1500, top_terms: int = 6) -> pd.DataFrame:
    """Lightweight unsupervised theme discovery using TF-IDF term co-occurrence proxy.
    This is intentionally not described as BERTopic or full document clustering.
    """
    docs = [str(t) for t in texts if str(t).strip()]
    if len(docs) < 3:
        return pd.DataFrame(columns=["theme_terms", "term_frequency"])
    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features, ngram_range=(1,2), min_df=2)
    matrix = vectorizer.fit_transform(docs)
    terms = vectorizer.get_feature_names_out()
    freq = (matrix > 0).sum(axis=0).A1
    order = freq.argsort()[::-1][:top_terms * 5]
    return pd.DataFrame([
        {"theme_terms": terms[i], "term_frequency": int(freq[i])} for i in order
    ])
