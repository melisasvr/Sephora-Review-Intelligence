
from functools import lru_cache
import os
import logging
from typing import Sequence

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_pipeline(model_name: str):
    """
    Load a Hugging Face sentiment pipeline lazily.

    The model is cached so it is not reloaded for every prediction.
    CPU inference is used by default.
    """
    from transformers import pipeline

    logger.info("Loading sentiment model: %s", model_name)

    return pipeline(
        "sentiment-analysis",
        model=model_name,
        device=-1,
    )


def predict_sentiment(
    texts: Sequence[str],
    backend: str = "transformer",
    model_name: str | None = None,
    batch_size: int = 16,
) -> list[dict]:
    """
    Predict sentiment using a pretrained transformer model.

    Returns one result per input:
        {
            "label": "Positive" or "Negative" or None,
            "confidence": float or None
        }

    Empty reviews receive None rather than a fabricated prediction.
    """

    if backend != "transformer":
        raise ValueError(
            "Only transformer inference is implemented."
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    model_name = model_name or os.getenv(
        "SENTIMENT_MODEL",
        "distilbert-base-uncased-finetuned-sst-2-english",
    )

    results = [
        {"label": None, "confidence": None}
        for _ in texts
    ]

    # Keep original positions so empty reviews do not shift predictions.
    valid_items = []

    for index, text in enumerate(texts):
        if text is None:
            continue

        cleaned = str(text).strip()

        if not cleaned or cleaned.lower() == "nan":
            continue

        valid_items.append((index, cleaned[:1500]))

    if not valid_items:
        return results

    pipe = _load_pipeline(model_name)

    for start in range(0, len(valid_items), batch_size):
        batch_items = valid_items[start:start + batch_size]
        batch_texts = [item[1] for item in batch_items]

        predictions = pipe(
            batch_texts,
            truncation=True,
            batch_size=batch_size,
        )

        for (original_index, _), prediction in zip(
            batch_items,
            predictions,
        ):
            raw_label = prediction["label"].upper()

            if raw_label == "POSITIVE":
                label = "Positive"
            elif raw_label == "NEGATIVE":
                label = "Negative"
            else:
                label = None

            results[original_index] = {
                "label": label,
                "confidence": float(prediction["score"]),
            }

    return results
