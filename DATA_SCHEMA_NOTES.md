# Dataset schema notes

The Kaggle dataset is distributed as `product_info.csv` plus multiple `reviews_*.csv` batches.
Common product fields include `product_id`, `product_name`, `brand_name`, `price_usd`,
`ingredients`, `rating`, `reviews_count`, `primary_category`, `secondary_category`,
and `tertiary_category`.

Review batches commonly include fields such as `review_id`, `author_id`, `product_id`,
`rating`, `is_recommended`, `review_text`, `review_title`, `skin_tone`, `eye_color`,
`skin_type`, `hair_color`, `product_name`, and `brand_name`. Exact columns can vary by
dataset version; use the app's schema inspector as the source of truth.
