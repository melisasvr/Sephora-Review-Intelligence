import pandas as pd
from src.data_loader import merge_reviews_products, inspect_schema

def test_merge_when_product_id_exists():
    reviews = pd.DataFrame({"product_id":["a"], "review_text":["good"]})
    products = pd.DataFrame({"product_id":["a"], "product_name":["Cream"]})
    result = merge_reviews_products(reviews, products)
    assert result.loc[0, "product_name"] == "Cream"

def test_schema_reports_missing():
    df = pd.DataFrame({"x":[1, None]})
    assert inspect_schema(df).loc[0, "missing"] == 1
