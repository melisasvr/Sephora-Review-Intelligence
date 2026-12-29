
from pathlib import Path
from typing import Iterable
import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exported DataFrame index columns."""
    unnamed = [
        col for col in df.columns
        if re.match(r"^Unnamed:\s*\d+$", str(col))
    ]

    if unnamed:
        df = df.drop(columns=unnamed)

    return df


def load_products(path: str | Path) -> pd.DataFrame:
    """Load product metadata from a local CSV file."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Product CSV not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    df = _clean_columns(df)

    if df.empty:
        raise ValueError("Product CSV is empty.")

    if "product_id" in df.columns:
        df = df.drop_duplicates(subset=["product_id"])

    logger.info("Loaded %s products from %s", len(df), path.name)

    return df.reset_index(drop=True)


def load_reviews(
    paths: Iterable[str | Path],
    sample_size: int | None = None,
    random_state: int = 42,
    chunksize: int = 100_000,
) -> pd.DataFrame:
    """
    Load multiple review CSV files in chunks.

    Removes exported index columns and duplicate reviews.
    Optionally limits the final dataset to sample_size rows.
    """
    paths = sorted(Path(p) for p in paths)

    if not paths:
        raise FileNotFoundError("No review CSV files were supplied.")

    frames = []

    for path in paths:
        if not path.exists():
            logger.warning("Skipping missing review file: %s", path)
            continue

        try:
            for chunk in pd.read_csv(
                path,
                chunksize=chunksize,
                low_memory=False,
            ):
                chunk = _clean_columns(chunk)

                if not chunk.empty:
                    frames.append(chunk)

            logger.info("Processed review file: %s", path.name)

        except pd.errors.EmptyDataError:
            logger.warning("Empty CSV skipped: %s", path)

    if not frames:
        raise ValueError(
            "No review rows could be loaded. "
            "Check CSV paths and contents."
        )

    df = pd.concat(frames, ignore_index=True)

    rows_before = len(df)

    # Use available review fields to identify duplicate records.
    # These columns are present in the Sephora review dataset.
    duplicate_columns = [
        col for col in [
            "author_id",
            "product_id",
            "submission_time",
            "review_text",
            "review_title",
        ]
        if col in df.columns
    ]

    if len(duplicate_columns) >= 2:
        df = df.drop_duplicates(
            subset=duplicate_columns,
            keep="first",
        )
    else:
        # Fallback when review identifiers are unavailable.
        df = df.drop_duplicates(keep="first")

    duplicates_removed = rows_before - len(df)

    logger.info(
        "Removed %s duplicate reviews.",
        duplicates_removed,
    )

    # Apply the final sample limit after combining and deduplicating.
    if sample_size is not None:
        if sample_size <= 0:
            raise ValueError("sample_size must be greater than zero.")

        if len(df) > sample_size:
            df = df.sample(
                n=sample_size,
                random_state=random_state,
            )

    df = df.reset_index(drop=True)

    logger.info("Final review dataset: %s rows", len(df))

    return df


def merge_reviews_products(
    reviews: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join individual customer reviews with product metadata.

    Review-level fields take precedence when column names overlap.
    Product-level rating is renamed to product_rating to distinguish
    it from the individual customer's review rating.
    """
    if "product_id" not in reviews.columns:
        logger.warning(
            "product_id missing from reviews; "
            "returning reviews without product join."
        )
        return reviews.copy()

    if "product_id" not in products.columns:
        logger.warning(
            "product_id missing from products; "
            "returning reviews without product join."
        )
        return reviews.copy()

    products = products.copy()

    # Prevent duplicate product IDs from multiplying review rows.
    products = products.drop_duplicates(
        subset=["product_id"],
        keep="first",
    )

    # Keep individual review ratings separate from aggregate ratings.
    if "rating" in products.columns:
        products = products.rename(
            columns={"rating": "product_rating"}
        )

    # Rename overlapping product fields to avoid ambiguous columns.
    overlapping = (
        set(reviews.columns)
        & set(products.columns)
    ) - {"product_id"}

    products = products.rename(
        columns={
            col: f"{col}_product"
            for col in overlapping
        }
    )

    merged = reviews.merge(
        products,
        on="product_id",
        how="left",
        validate="many_to_one",
    )

    logger.info(
        "Merged %s reviews with product metadata.",
        len(merged),
    )

    return merged


def inspect_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Return column, dtype, missing-value and unique-value diagnostics."""
    return pd.DataFrame({
        "column": df.columns,
        "dtype": [str(dtype) for dtype in df.dtypes],
        "missing": [
            int(df[col].isna().sum())
            for col in df.columns
        ],
        "unique": [
            int(df[col].nunique(dropna=True))
            for col in df.columns
        ],
    })
