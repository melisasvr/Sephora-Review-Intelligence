from collections import Counter
import pandas as pd

def answer_question(question: str, reviews: pd.DataFrame, text_col: str = "clean_text",
                    max_evidence: int = 5) -> dict:
    """Offline extractive assistant. Returns claims only from selected review evidence."""
    if not question.strip():
        raise ValueError("Question cannot be empty.")
    texts = reviews[text_col].dropna().astype(str)
    if texts.empty:
        return {"answer": "No usable customer reviews are available for this selection.", "evidence": [], "method": "Offline extractive mode"}
    terms = [w.lower() for w in question.split() if len(w) > 3]
    scored = []
    for text in texts:
        lower = text.lower()
        score = sum(lower.count(t) for t in terms)
        scored.append((score, text))
    evidence = [t for score, t in sorted(scored, reverse=True) if score > 0][:max_evidence]
    if not evidence:
        evidence = texts.head(max_evidence).tolist()
    common = Counter(w for t in texts for w in t.lower().split() if len(w) > 4)
    keywords = ", ".join(w for w, _ in common.most_common(5))
    answer = (
        f"Across {len(texts):,} loaded reviews, frequently occurring terms include {keywords}. "
        "The excerpts below are examples from the selected review set; they should be read as customer-reported experiences, not verified product claims."
    )
    return {"answer": answer, "evidence": evidence, "method": "Offline extractive retrieval; no LLM or generated factual claims."}
