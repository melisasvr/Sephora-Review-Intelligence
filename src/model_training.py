from typing import Any
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

def make_weak_labels(ratings: pd.Series) -> pd.Series:
    """Map 1-2 stars negative, 3 neutral, 4-5 positive; labels are rating proxies."""
    values = pd.to_numeric(ratings, errors="coerce")
    return values.map(lambda x: "Negative" if x <= 2 else "Neutral" if x == 3 else "Positive" if x >= 4 else None)

def evaluate_classical_models(texts: pd.Series, ratings: pd.Series, test_size: float = .2,
                               random_state: int = 42) -> dict[str, Any]:
    """Train TF-IDF baselines with vectorization fitted only inside training pipeline."""
    data = pd.DataFrame({"text": texts, "label": make_weak_labels(ratings)}).dropna()
    data = data[data.text.astype(str).str.strip().ne("")]
    if data.label.nunique() < 2 or len(data) < 20:
        raise ValueError("At least 20 non-empty reviews and two rating-derived classes are required.")
    x_train, x_test, y_train, y_test = train_test_split(
        data.text, data.label, test_size=test_size, random_state=random_state, stratify=data.label
    )
    models = {
        "TF-IDF + Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "TF-IDF + Linear SVM": LinearSVC(class_weight="balanced"),
    }
    results = {}
    for name, estimator in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1,2), min_df=2, stop_words="english")),
            ("classifier", estimator),
        ])
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_test)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
        results[name] = {
            "accuracy": accuracy_score(y_test, pred), "macro_precision": p,
            "macro_recall": r, "macro_f1": f,
            "confusion_matrix": confusion_matrix(y_test, pred, labels=["Negative","Neutral","Positive"]).tolist(),
            "labels": ["Negative","Neutral","Positive"],
            "classification_report": classification_report(y_test, pred, zero_division=0, output_dict=True),
            "pipeline": pipe,
        }
    return results
