import pandas as pd
import plotly.express as px

PALETTE = {"Positive":"#9c829f", "Neutral":"#d7b6b9", "Negative":"#b66c78", "Unclassified":"#c9c2c8"}

def rating_chart(df: pd.DataFrame, rating_col: str):
    values = pd.to_numeric(df[rating_col], errors="coerce").dropna()
    return px.histogram(values, x=values, nbins=5, title="Customer star-rating distribution",
                        labels={"x":"Star rating", "count":"Reviews"},
                        color_discrete_sequence=["#b58cae"])

def sentiment_chart(df: pd.DataFrame):
    counts = df["predicted_sentiment"].fillna("Unclassified").value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
    return px.pie(counts, names="Sentiment", values="Reviews", hole=.55, title="Sentiment / rating-proxy distribution",
                  color="Sentiment", color_discrete_map=PALETTE)

def top_products_chart(df: pd.DataFrame, product_col: str):
    top = df[product_col].value_counts().head(10).rename_axis("Product").reset_index(name="Reviews")
    return px.bar(top, x="Reviews", y="Product", orientation="h", title="Most-reviewed products in loaded sample",
                  color_discrete_sequence=["#a58aa8"])
