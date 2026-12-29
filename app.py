from pathlib import Path
import os
import html
import re

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.data_loader import (
    load_products,
    load_reviews,
    merge_reviews_products,
    inspect_schema,
)
from src.preprocessing import clean_review_text
from src.sentiment_analysis import predict_sentiment
from src.visualizations import (
    rating_chart,
    sentiment_chart,
    top_products_chart,
)
from src.aspect_analysis import analyze_aspects
from src.complaint_detection import detect_complaints
from src.topic_modeling import discover_topics
from src.insights_generator import answer_question


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sephora Review Intelligence",
    page_icon="💄",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

RAW_DIR = BASE_DIR / "data" / "raw"
PRODUCT_PATH = RAW_DIR / "product_info.csv"

REVIEW_PATHS = tuple(sorted(RAW_DIR.glob("reviews*.csv")))

DEFAULT_SAMPLE_SIZE = 25000
DEFAULT_NLP_LIMIT = 3000


# ============================================================
# DARK THEME
# ============================================================

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
    }

    .stApp {
        background: #111116;
        color: #F0EDF3;
    }

    [data-testid="stHeader"] {
        background: rgba(17,17,22,0.95);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        color: #F5EDF3 !important;
        letter-spacing: -0.4px;
    }

    p, label, span {
        color: inherit;
    }

    [data-testid="stSidebar"] {
        background: #19171F;
        border-right: 1px solid #302A37;
    }

    [data-testid="stSidebar"] * {
        color: #EDE6EF;
    }

    [data-testid="stSidebar"] input {
        color: #F5EDF3 !important;
    }

    .sidebar-brand {
        font-size: 1.25rem;
        font-weight: 750;
        color: #F5EDF3;
    }

    .sidebar-description {
        color: #A89BAB;
        font-size: 0.82rem;
        margin-top: 5px;
        margin-bottom: 20px;
    }

    .dashboard-subtitle {
        color: #A99EAD;
        font-size: 0.95rem;
        margin-bottom: 25px;
    }

    .status-pill {
        display: inline-block;
        background: #233B32;
        color: #83D6AE;
        border: 1px solid #315B48;
        padding: 5px 11px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 650;
    }

    [data-testid="stMetric"] {
        background: #1C1A23;
        border: 1px solid #34303C;
        border-radius: 13px;
        padding: 17px;
    }

    [data-testid="stMetricLabel"] {
        color: #A99EAD !important;
    }

    [data-testid="stMetricValue"] {
        color: #F5EDF3 !important;
        font-weight: 750;
    }

    [data-testid="stMetricDelta"] {
        color: #B9A7B8 !important;
    }

    [data-testid="stTabs"] button {
        color: #A99EAD;
        font-weight: 600;
        padding-top: 12px;
        padding-bottom: 12px;
    }

    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #E79ABC !important;
        border-bottom-color: #D8799A !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #1B1922;
        border-color: #35303D;
        border-radius: 14px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #35303D;
        border-radius: 10px;
    }

    .stButton > button {
        background: #C66B91;
        color: #FFFFFF;
        border: none;
        border-radius: 9px;
        font-weight: 650;
    }

    .stButton > button:hover {
        background: #A94F76;
        color: #FFFFFF;
    }

    .stTextInput input,
    .stTextArea textarea {
        background: #211E29 !important;
        color: #F5EDF3 !important;
        border: 1px solid #403849 !important;
        border-radius: 9px;
    }

    [data-baseweb="select"] > div {
        background: #211E29 !important;
        border-color: #403849 !important;
    }

    [data-testid="stAlert"] {
        background: #211E29;
    }

    .review-card {
        background: #211E29;
        border: 1px solid #393242;
        border-radius: 11px;
        padding: 15px;
        margin-bottom: 11px;
        color: #E9E0E9;
        line-height: 1.6;
        overflow-wrap: anywhere;
    }

    .review-label {
        color: #E79ABC;
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .info-card {
        background: #211E29;
        border: 1px solid #393242;
        border-radius: 12px;
        padding: 18px;
    }

    hr {
        border-color: #35303D !important;
    }

    #MainMenu, footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def find_column(df, candidates):
    return next(
        (column for column in candidates if column in df.columns),
        None,
    )


def format_number(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:,.0f}"


def safe_mean(series):
    values = pd.to_numeric(series, errors="coerce")
    return values.mean()


def render_heading(title, description=None):
    st.subheader(title)
    if description:
        st.caption(description)


def get_product_value(row, column):
    if column not in row.index:
        return "N/A"

    value = row[column]

    if pd.isna(value):
        return "N/A"

    return str(value)


def get_text_sample(df, limit=5000):
    available = df[
        df["clean_text"].str.strip().ne("")
    ]

    if len(available) > limit:
        return available.sample(
            n=limit,
            random_state=42,
        )

    return available


# ============================================================
# CACHED DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def get_data(product_file, review_files, sample_size, random_state):

    products = load_products(product_file)

    reviews = load_reviews(
        review_files,
        sample_size=sample_size,
        random_state=random_state,
    )

    merged = merge_reviews_products(
        reviews,
        products,
    )

    return merged, products


@st.cache_data(show_spinner=False)
def get_aspect_results(texts):
    return analyze_aspects(list(texts))


@st.cache_data(show_spinner=False)
def get_complaint_results(texts):
    return detect_complaints(list(texts))


@st.cache_data(show_spinner=False)
def get_topic_results(texts):
    return discover_topics(list(texts))


@st.cache_data(show_spinner=False)
def get_transformer_predictions(texts, model_name):

    return predict_sentiment(
        list(texts),
        backend="transformer",
        model_name=model_name,
        batch_size=16,
    )


# ============================================================
# GROQ INTEGRATION
# ============================================================

def get_groq_key():

    key = os.getenv("GROQ_API_KEY", "").strip()

    if key:
        return key

    try:
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


def retrieve_evidence(df, question, limit=8):

    stopwords = {
        "what", "which", "where", "when", "does",
        "this", "that", "with", "from", "about",
        "have", "has", "are", "the", "and", "for",
        "how", "can", "you", "customers", "customer",
        "reviews", "review", "product", "products",
        "most", "their", "they", "some",
    }

    terms = [
        word.lower()
        for word in re.findall(r"[a-zA-Z]{3,}", question)
        if word.lower() not in stopwords
    ]

    if not terms:
        return df.head(limit)

    searchable = df["clean_text"].fillna("").str.lower()

    scores = pd.Series(0, index=df.index, dtype="int32")

    for term in terms:
        scores += searchable.str.count(
            re.escape(term)
        ).clip(upper=3)

    matches = df.loc[scores[scores > 0].index].copy()

    if matches.empty:
        return df.sample(
            min(limit, len(df)),
            random_state=42,
        )

    matches["_relevance"] = scores.loc[matches.index]

    return matches.sort_values(
        "_relevance",
        ascending=False,
    ).head(limit)


def generate_groq_answer(question, evidence_df):

    key = get_groq_key()

    if not key:
        return None

    try:
        from groq import Groq

        client = Groq(api_key=key)

        evidence = "\n\n".join(
            [
                f"Review {i + 1}: {str(text)[:1200]}"
                for i, text in enumerate(
                    evidence_df["clean_text"].tolist()
                )
            ]
        )

        model = os.getenv(
            "GROQ_MODEL",
            "openai/gpt-oss-120b",
        )

        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a customer review analyst. "
                        "Answer only using the supplied customer reviews. "
                        "Do not invent statistics, customer experiences, "
                        "or product claims. If the evidence is insufficient, "
                        "say so clearly. Distinguish recurring patterns "
                        "from individual opinions. Keep the answer concise."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\n"
                        f"Customer review evidence:\n{evidence}"
                    ),
                },
            ],
            temperature=0.2,
            max_tokens=700,
        )

        answer = response.choices[0].message.content

        return {
            "answer": answer,
            "evidence": evidence_df["clean_text"].tolist(),
            "method": f"Groq · {model} · keyword-retrieved review evidence",
        }

    except ImportError:
        raise RuntimeError(
            "The Groq package is missing. Install it with: pip install groq"
        )

    except Exception as error:
        raise RuntimeError(f"Groq request failed: {error}") from error


def generate_insights(question, analysis_df):

    evidence_df = retrieve_evidence(
        analysis_df,
        question,
        limit=8,
    )

    groq_result = generate_groq_answer(
        question,
        evidence_df,
    )

    if groq_result is not None:
        return groq_result

    result = answer_question(
        question,
        analysis_df,
        text_col="clean_text",
    )

    if isinstance(result, dict):
        result["method"] = (
            result.get("method", "Offline extractive analysis")
            + " · Groq API not configured"
        )

    return result


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">💄 Sephora Intelligence</div>
        <div class="sidebar-description">
            Customer Review Analytics Platform
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### Dataset")

    st.caption("Local data directory")
    st.code("data/raw/")

    sample_size = st.select_slider(
        "Reviews to analyze",
        options=[
            5000,
            10000,
            25000,
            50000,
            100000,
            250000,
            500000,
            1000000,
        ],
        value=DEFAULT_SAMPLE_SIZE,
        format_func=lambda x: f"{x:,}",
    )

    seed = st.number_input(
        "Sampling seed",
        min_value=0,
        max_value=99999,
        value=42,
    )

    st.divider()

    st.markdown("### NLP Settings")

    run_nlp = st.checkbox(
        "Enable Transformer sentiment",
        value=False,
    )

    nlp_limit = st.select_slider(
        "Transformer review limit",
        options=[500, 1000, 2000, 3000, 5000],
        value=DEFAULT_NLP_LIMIT,
    )

    st.caption(
        "Transformer predictions are limited to a sample "
        "to reduce CPU and memory usage."
    )

    st.divider()

    groq_available = bool(get_groq_key())

    if groq_available:
        st.markdown(
            '<span class="status-pill">Groq configured</span>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("Groq not configured · Offline assistant available")

    if PRODUCT_PATH.exists() and REVIEW_PATHS:
        st.markdown(
            '<span class="status-pill">Dataset detected</span>',
            unsafe_allow_html=True,
        )
    else:
        st.warning("Dataset files not found.")

    st.caption("Source: Kaggle Sephora Products and Skincare Reviews")


# ============================================================
# HEADER
# ============================================================

st.title("💄 Sephora Review Intelligence")

st.markdown(
    """
    <div class="dashboard-subtitle">
        AI-powered customer sentiment, product feedback
        and review intelligence.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATASET VALIDATION
# ============================================================

if not PRODUCT_PATH.exists():
    st.error(f"Product dataset not found: {PRODUCT_PATH}")
    st.stop()

if not REVIEW_PATHS:
    st.error("No reviews*.csv files were found in data/raw/.")
    st.stop()


# ============================================================
# LOAD DATA
# ============================================================

try:

    with st.spinner(
        "Loading product catalogue and customer reviews..."
    ):

        raw_df, products = get_data(
            str(PRODUCT_PATH),
            REVIEW_PATHS,
            int(sample_size),
            int(seed),
        )

except Exception as error:

    st.error(f"Dataset loading failed: {error}")
    st.stop()


# ============================================================
# COLUMN DETECTION
# ============================================================

text_col = find_column(raw_df, ["review_text"])
rating_col = find_column(raw_df, ["rating"])
product_id_col = find_column(raw_df, ["product_id"])
product_col = find_column(
    raw_df,
    ["product_name", "product_name_product"],
)
brand_col = find_column(
    raw_df,
    ["brand_name", "brand_name_product"],
)
category_col = find_column(raw_df, ["primary_category"])

if not text_col:
    st.error("The review_text column is missing.")
    st.stop()

if not rating_col:
    st.error("The individual review rating column is missing.")
    st.stop()


# ============================================================
# PREPARE REVIEWS
# ============================================================

df = raw_df.copy()

df["rating"] = pd.to_numeric(
    df[rating_col],
    errors="coerce",
)

df["clean_text"] = df[text_col].map(clean_review_text)

nlp_df = df[
    df["clean_text"].str.strip().ne("")
].copy()

if nlp_df.empty:
    st.error("No usable review text was found.")
    st.stop()


# ============================================================
# SENTIMENT
# ============================================================

sentiment_method = "Rating-derived sentiment proxy"

df["predicted_sentiment"] = pd.cut(
    df["rating"],
    bins=[0, 2, 3, 5],
    labels=["Negative", "Neutral", "Positive"],
    include_lowest=True,
).astype("string")

df["sentiment_confidence"] = pd.NA

if run_nlp:

    model_name = os.getenv(
        "SENTIMENT_MODEL",
        "distilbert-base-uncased-finetuned-sst-2-english",
    )

    transformer_sample = nlp_df.sample(
        n=min(nlp_limit, len(nlp_df)),
        random_state=int(seed),
    )

    try:

        with st.spinner(
            f"Running Transformer on {len(transformer_sample):,} reviews..."
        ):

            predictions = get_transformer_predictions(
                tuple(transformer_sample["clean_text"].tolist()),
                model_name,
            )

        df["predicted_sentiment"] = pd.Series(
            pd.NA,
            index=df.index,
            dtype="string",
        )

        df["sentiment_confidence"] = pd.NA

        df.loc[
            transformer_sample.index,
            "predicted_sentiment",
        ] = [item["label"] for item in predictions]

        df.loc[
            transformer_sample.index,
            "sentiment_confidence",
        ] = [item["confidence"] for item in predictions]

        sentiment_method = (
            f"Transformer predictions on {len(transformer_sample):,} reviews"
        )

    except Exception as error:
        st.error(f"Transformer inference failed: {error}")
        st.stop()


# ============================================================
# DASHBOARD METRICS
# ============================================================

review_count = len(df)
text_review_count = len(nlp_df)
empty_text_count = review_count - text_review_count

product_count = products["product_id"].nunique()

brand_count = (
    products["brand_name"].nunique()
    if "brand_name" in products.columns
    else 0
)

average_rating = safe_mean(df["rating"])

tabs = st.tabs(
    [
        "Overview",
        "Product Explorer",
        "Sentiment Intelligence",
        "Complaint Intelligence",
        "AI Insights Assistant",
    ]
)


# ============================================================
# 1. OVERVIEW
# ============================================================

with tabs[0]:

    render_heading(
        "Dashboard Overview",
        "Summary of the loaded Sephora product catalogue and review sample.",
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Reviews loaded", format_number(review_count))
    c2.metric("Products in catalogue", format_number(product_count))

    c3.metric(
        "Average review rating",
        f"{average_rating:.2f} / 5"
        if pd.notna(average_rating)
        else "N/A",
    )

    c4.metric("Brands", format_number(brand_count))

    st.caption(
        f"Text available for {text_review_count:,} reviews. "
        f"{empty_text_count:,} records have missing or empty review text. "
        f"Current review sample limit: {sample_size:,}."
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            render_heading(
                "Rating Distribution",
                "Distribution of individual customer ratings.",
            )

            st.plotly_chart(
                rating_chart(df, "rating"),
                use_container_width=True,
                key="overview_rating_distribution",
            )

    with right:

        with st.container(border=True):

            render_heading(
                "Customer Sentiment",
                sentiment_method,
            )

            st.plotly_chart(
                sentiment_chart(df),
                use_container_width=True,
                key="overview_customer_sentiment",
            )

    st.divider()

    with st.container(border=True):

        render_heading(
            "Top Reviewed Products",
            "Products with the most reviews in the current sample.",
        )

        if product_col:

            st.plotly_chart(
                top_products_chart(df, product_col),
                use_container_width=True,
                key="overview_top_products",
            )

        else:
            st.info("Product names are unavailable.")

    with st.expander("Dataset quality and schema"):

        st.markdown("**Product dataset**")

        st.dataframe(
            inspect_schema(products),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Review dataset**")

        st.dataframe(
            inspect_schema(df),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("**Missing values**")

        missing = (
            df.isna()
            .sum()
            .rename("Missing values")
            .to_frame()
        )

        st.dataframe(
            missing,
            use_container_width=True,
        )


# ============================================================
# 2. PRODUCT EXPLORER
# ============================================================

with tabs[1]:

    render_heading(
        "Product Explorer",
        "Search the complete product catalogue and explore its reviews.",
    )

    search = st.text_input(
        "Search products",
        placeholder="Search by product name or brand...",
    )

    catalogue = products.copy()

    if search.strip():

        mask = pd.Series(False, index=catalogue.index)

        for column in ["product_name", "brand_name"]:

            if column in catalogue.columns:

                mask |= (
                    catalogue[column]
                    .fillna("")
                    .astype(str)
                    .str.contains(
                        search,
                        case=False,
                        regex=False,
                    )
                )

        catalogue = catalogue[mask]

    if "primary_category" in catalogue.columns:

        categories = sorted(
            catalogue["primary_category"]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_categories = st.multiselect(
            "Filter by category",
            categories,
        )

        if selected_categories:

            catalogue = catalogue[
                catalogue["primary_category"].isin(
                    selected_categories
                )
            ]

    st.caption(
        f"{len(catalogue):,} products match your filters."
    )

    display_columns = [
        col for col in [
            "product_name",
            "brand_name",
            "primary_category",
            "rating",
            "reviews",
            "price_usd",
            "loves_count",
        ]
        if col in catalogue.columns
    ]

    st.dataframe(
        catalogue[display_columns].head(500),
        use_container_width=True,
        hide_index=True,
    )

    if not catalogue.empty:

        st.divider()

        product_ids = catalogue["product_id"].tolist()

        selected_id = st.selectbox(
            "Select a product to inspect",
            product_ids,
            format_func=lambda pid: (
                str(
                    products.loc[
                        products["product_id"] == pid,
                        "product_name",
                    ].iloc[0]
                )
                if (products["product_id"] == pid).any()
                else str(pid)
            ),
        )

        selected_product = products[
            products["product_id"] == selected_id
        ].iloc[0]

        st.markdown(
            f"### {get_product_value(selected_product, 'product_name')}"
        )

        p1, p2, p3, p4 = st.columns(4)

        p1.metric(
            "Average product rating",
            get_product_value(selected_product, "rating"),
        )

        p2.metric(
            "Reported review count",
            get_product_value(selected_product, "reviews"),
        )

        p3.metric(
            "Price (USD)",
            get_product_value(selected_product, "price_usd"),
        )

        p4.metric(
            "Loves",
            format_number(
                selected_product.get("loves_count", pd.NA)
            ),
        )

        with st.expander("Product details"):

            for column in [
                "brand_name",
                "primary_category",
                "secondary_category",
                "tertiary_category",
                "size",
                "highlights",
                "ingredients",
            ]:

                if column in selected_product.index:

                    st.write(
                        f"**{column.replace('_', ' ').title()}:** "
                        f"{get_product_value(selected_product, column)}"
                    )

        product_reviews = df[
            df["product_id"] == selected_id
        ].copy()

        st.divider()

        render_heading(
            "Customer Reviews",
            f"{len(product_reviews):,} reviews in the current sample.",
        )

        if product_reviews.empty:

            st.info(
                "No reviews for this product were selected in the current sample. "
                "Increase the review sample size to explore more records."
            )

        else:

            review_limit = st.slider(
                "Reviews to display",
                min_value=5,
                max_value=30,
                value=10,
                step=5,
                key="product_review_limit",
            )

            for _, row in product_reviews.head(review_limit).iterrows():

                title = html.escape(
                    str(row.get("review_title", "") or "")
                )

                review = html.escape(
                    str(row["clean_text"])
                )

                rating = row["rating"]

                rating_text = (
                    f"{rating} / 5"
                    if pd.notna(rating)
                    else "Not provided"
                )

                st.markdown(
                    f"""
                    <div class="review-card">
                        <div class="review-label">
                            {rating_text}
                        </div>
                        <strong>{title}</strong>
                        <div>{review[:1800]}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ============================================================
# 3. SENTIMENT INTELLIGENCE
# ============================================================

with tabs[2]:

    render_heading(
        "Sentiment Intelligence",
        "Explore customer sentiment and product feature feedback.",
    )

    st.info(f"Sentiment method: {sentiment_method}")

    st.plotly_chart(
        sentiment_chart(df),
        use_container_width=True,
        key="sentiment_intelligence_distribution",
    )

    if run_nlp:

        confidence = pd.to_numeric(
            df["sentiment_confidence"],
            errors="coerce",
        )

        if confidence.notna().any():

            st.metric(
                "Mean Transformer confidence",
                f"{confidence.mean():.3f}",
            )

    st.divider()

    with st.container(border=True):

        render_heading(
            "Aspect Analysis",
            "Customer feedback grouped by product feature.",
        )

        aspect_sample = get_text_sample(
            nlp_df,
            limit=5000,
        )

        with st.spinner("Analyzing product aspects..."):

            aspects = get_aspect_results(
                tuple(aspect_sample["clean_text"].tolist())
            )

        if aspects is not None and not aspects.empty:

            st.dataframe(
                aspects,
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.info("No aspects were detected.")

        st.caption(
            f"Aspect analysis uses up to {len(aspect_sample):,} reviews. "
            "Polarity is estimated using dictionary-based local context rules, "
            "not a separately trained aspect sentiment model."
        )

    st.divider()

    with st.expander("Sentiment methodology"):

        st.markdown(
            """
            **Rating-derived baseline**

            - 1–2 stars: Negative
            - 3 stars: Neutral
            - 4–5 stars: Positive

            This is a rating-based proxy, not an NLP prediction.

            **Transformer option**

            The configured DistilBERT SST-2 model predicts positive or
            negative sentiment. It does not provide a neutral class.
            Transformer results are calculated only for the selected sample.
            """
        )


# ============================================================
# 4. COMPLAINT INTELLIGENCE
# ============================================================

with tabs[3]:

    render_heading(
        "Complaint Intelligence",
        "Discover recurring customer complaints and review themes.",
    )

    complaint_sample = get_text_sample(
        nlp_df,
        limit=10000,
    )

    with st.container(border=True):

        render_heading(
            "Recurring Complaint Signals",
            "Reviews matching predefined complaint categories.",
        )

        with st.spinner("Analyzing customer complaints..."):

            complaints = get_complaint_results(
                tuple(complaint_sample["clean_text"].tolist())
            )

        if complaints is not None and not complaints.empty:

            st.dataframe(
                complaints,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No complaint signals were detected by the current rules."
            )

        st.caption(
            f"Analysis sample: {len(complaint_sample):,} reviews. "
            "A review can match more than one complaint category."
        )

    st.divider()

    with st.container(border=True):

        render_heading(
            "Discovered Review Themes",
            "Frequently occurring terms and themes.",
        )

        with st.spinner("Discovering review themes..."):

            topics = get_topic_results(
                tuple(complaint_sample["clean_text"].tolist())
            )

        if topics is not None and not topics.empty:

            st.dataframe(
                topics,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info("No review themes were discovered.")


# ============================================================
# 5. AI INSIGHTS ASSISTANT
# ============================================================

with tabs[4]:

    render_heading(
        "AI Insights Assistant",
        "Ask questions about actual customer reviews.",
    )

    if get_groq_key():

        st.success(
            "Groq is configured. Answers will use retrieved review evidence."
        )

    else:

        st.info(
            "Groq is not configured. The assistant will use the existing "
            "offline extractive analysis."
        )

    product_options = (
        sorted(
            df["product_name"].dropna().astype(str).unique()
        )
        if "product_name" in df.columns
        else []
    )

    chosen_product = st.selectbox(
        "Analysis scope",
        ["All loaded products"] + product_options,
        key="assistant_scope",
    )

    question = st.text_area(
        "Your question",
        placeholder=(
            "What do customers complain about most?\n"
            "What do customers like about this product?\n"
            "What do customers say about texture and hydration?"
        ),
        height=110,
    )

    if st.button(
        "Generate Insights",
        type="primary",
        key="generate_insights",
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            if chosen_product == "All loaded products":

                analysis_df = nlp_df

            else:

                analysis_df = nlp_df[
                    nlp_df["product_name"].astype(str)
                    == chosen_product
                ]

            if analysis_df.empty:

                st.warning(
                    "No usable review text is available for this selection."
                )

            else:

                try:

                    with st.spinner(
                        "Retrieving review evidence and generating insights..."
                    ):

                        response = generate_insights(
                            question,
                            analysis_df,
                        )

                    st.divider()

                    st.markdown("### Analysis")

                    st.markdown(
                        response.get(
                            "answer",
                            "No answer was returned.",
                        )
                    )

                    evidence = response.get("evidence", [])

                    if evidence:

                        st.markdown("### Supporting Customer Reviews")

                        for excerpt in evidence:

                            st.markdown(
                                f"""
                                <div class="review-card">
                                    {html.escape(str(excerpt))}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    if response.get("method"):

                        st.caption(
                            f"Method: {response['method']}"
                        )

                except Exception as error:

                    st.error(str(error))


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#8E8395;
        font-size:0.8rem;
        padding:12px 0;
    ">
        Sephora Review Intelligence
        <br>
        Customer Review Analytics · Python · Streamlit · NLP
    </div>
    """,
    unsafe_allow_html=True,
)

