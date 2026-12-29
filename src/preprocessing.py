
import re
import html
import pandas as pd


def clean_review_text(value: object) -> str:
    """
    Normalize customer review text while preserving:
    - Words and capitalization
    - Punctuation
    - Negation
    - Contractions
    - Emojis

    Removes HTML markup, URLs, and unnecessary whitespace.
    """

    if value is None or pd.isna(value):
        return ""

    text = str(value)

    if text.strip().lower() in {"nan", "none", "null"}:
        return ""

    # Decode HTML entities such as &amp; and &quot;.
    text = html.unescape(text)

    # Remove HTML tags.
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Normalize unusual whitespace characters.
    text = text.replace("\xa0", " ")
    text = text.replace("\u200b", "")

    # Collapse repeated whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_reviews(series: pd.Series) -> pd.Series:
    """Clean a pandas review-text series."""
    return series.map(clean_review_text)


def prepare_reviews_for_nlp(
    df: pd.DataFrame,
    text_column: str = "review_text",
) -> pd.DataFrame:
    """
    Prepare review records for text-based NLP analysis.

    Original records are not modified.
    Returns a copy containing only non-empty cleaned reviews.
    """

    if text_column not in df.columns:
        raise KeyError(
            f"Column '{text_column}' not found in dataframe."
        )

    result = df.copy()

    result["cleaned_review"] = clean_reviews(
        result[text_column]
    )

    result = result[
        result["cleaned_review"].str.strip().ne("")
    ].copy()

    return result.reset_index(drop=True)
