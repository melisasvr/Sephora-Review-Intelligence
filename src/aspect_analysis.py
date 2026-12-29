
import re
import pandas as pd


ASPECT_TERMS = {
    "Price": [
        "price", "expensive", "overpriced", "worth it",
        "value for money", "affordable", "cost", "cheap",
    ],
    "Texture": [
        "texture", "sticky", "greasy", "thick",
        "lightweight", "absorbs", "smooth", "watery",
        "creamy", "silky", "tacky",
    ],
    "Packaging": [
        "packaging", "pump", "bottle", "jar",
        "leak", "dispenser", "container", "applicator",
    ],
    "Fragrance": [
        "scent", "fragrance", "smell", "perfume",
        "odor", "unscented", "fragrance-free",
    ],
    "Hydration": [
        "hydrating", "hydration", "moisturizing",
        "moisturiser", "moisturizer", "moisture",
        "drying", "dry skin", "dehydrated",
    ],
    "Effectiveness": [
        "works", "working", "effective", "results",
        "breakout", "improvement", "improved",
        "cleared", "clearing", "reduced",
    ],
    "Skin compatibility": [
        "irritation", "irritated", "sensitive",
        "burning", "redness", "acne", "breakout",
        "reaction", "rash", "pimples",
    ],
    "Ingredients": [
        "ingredient", "ingredients", "formula",
        "niacinamide", "retinol", "salicylic acid",
        "hyaluronic acid", "glycolic acid",
    ],
}


POSITIVE = {
    "love", "loved", "great", "good", "amazing",
    "excellent", "effective", "hydrating", "soft",
    "gentle", "worth", "beautiful", "smooth",
    "perfect", "wonderful", "fantastic", "nice",
    "recommend", "helpful", "comfortable",
}


NEGATIVE = {
    "bad", "poor", "hate", "hated", "irritating",
    "expensive", "sticky", "greasy", "drying",
    "burning", "breakout", "broke", "uncomfortable",
    "disappointed", "disappointing", "awful",
    "terrible", "waste", "overpriced", "rough",
    "clogged", "damaged",
}


NEGATIONS = {
    "not", "no", "never", "neither", "hardly",
    "barely", "isn't", "wasn't", "doesn't",
    "didn't", "don't", "cannot", "can't",
}

NEGATION_EXCEPTIONS = {
    "not only",
    "no longer",
}


def _compile_aspect_patterns():
    """Compile aspect terms with word boundaries."""
    patterns = {}

    for aspect, terms in ASPECT_TERMS.items():
        patterns[aspect] = [
            (
                term,
                re.compile(
                    r"(?<!\w)" +
                    re.escape(term) +
                    r"(?!\w)",
                    re.IGNORECASE,
                ),
            )
            for term in terms
        ]

    return patterns


ASPECT_PATTERNS = _compile_aspect_patterns()


def _split_sentences(text: str) -> list[str]:
    """Split text into approximate sentences."""
    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        text,
    )

    return [s.strip() for s in sentences if s.strip()]


def _classify_local_sentiment(
    sentence: str,
    aspect_start: int,
    aspect_end: int,
    window_size: int = 80,
) -> str:
    """
    Estimate sentiment using words near an aspect mention.

    This is a heuristic, not a trained aspect-based sentiment model.
    """

    start = max(0, aspect_start - window_size)
    end = min(len(sentence), aspect_end + window_size)

    context = sentence[start:end].lower()

    # Identify sentiment words.
    positive_hits = list(
        re.finditer(
            r"\b(" + "|".join(map(re.escape, POSITIVE)) + r")\b",
            context,
        )
    )

    negative_hits = list(
        re.finditer(
            r"\b(" + "|".join(map(re.escape, NEGATIVE)) + r")\b",
            context,
        )
    )

    # Check for nearby negation.
    def is_negated(match):
        preceding = context[max(0, match.start() - 25):match.start()]

        words = re.findall(r"\b[\w']+\b", preceding)

        if not words:
            return False

        recent_words = words[-3:]

        return any(
            word in NEGATIONS
            for word in recent_words
        )

    positive_score = sum(
        -1 if is_negated(hit) else 1
        for hit in positive_hits
    )

    negative_score = sum(
        -1 if is_negated(hit) else 1
        for hit in negative_hits
    )

    score = positive_score - negative_score

    if score > 0:
        return "positive"

    if score < 0:
        return "negative"

    return "neutral"


def analyze_aspects(texts: list[str]) -> pd.DataFrame:
    """
    Analyze aspect mentions and estimate their local sentiment.

    Each aspect is counted at most once per review.
    Multiple aspects can be identified in one review.

    Output:
        aspect, mentions, positive, negative, neutral
    """

    counts = {
        aspect: {
            "mentions": 0,
            "positive": 0,
            "negative": 0,
            "neutral": 0,
        }
        for aspect in ASPECT_TERMS
    }

    for text in texts:

        if text is None or pd.isna(text):
            continue

        text = str(text).strip()

        if not text or text.lower() == "nan":
            continue

        sentences = _split_sentences(text)

        for aspect, patterns in ASPECT_PATTERNS.items():

            # Store one sentiment result per review and aspect.
            aspect_sentiments = []

            for sentence in sentences:

                matches = []

                for term, pattern in patterns:
                    for match in pattern.finditer(sentence):
                        matches.append(match)

                if not matches:
                    continue

                for match in matches:
                    sentiment = _classify_local_sentiment(
                        sentence,
                        match.start(),
                        match.end(),
                    )

                    aspect_sentiments.append(sentiment)

            if not aspect_sentiments:
                continue

            # Count the aspect only once per review.
            # Use majority sentiment when multiple mentions exist.
            counts[aspect]["mentions"] += 1

            sentiment_counts = {
                label: aspect_sentiments.count(label)
                for label in ["positive", "negative", "neutral"]
            }

            highest = max(sentiment_counts.values())

            winners = [
                label
                for label, count in sentiment_counts.items()
                if count == highest
            ]

            # Resolve ties as neutral rather than guessing.
            if len(winners) == 1:
                final_sentiment = winners[0]
            else:
                final_sentiment = "neutral"

            counts[aspect][final_sentiment] += 1

    result = pd.DataFrame([
        {
            "aspect": aspect,
            **values,
        }
        for aspect, values in counts.items()
    ])

    return result.sort_values(
        "mentions",
        ascending=False,
    ).reset_index(drop=True)
