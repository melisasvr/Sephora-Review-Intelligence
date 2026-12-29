# 💄 Sephora Review Intelligence

An AI-powered customer review analytics platform built with Python and Streamlit. Explore customer sentiment, product feedback, recurring complaints, review themes, and AI-generated insights using the public Sephora skincare and beauty reviews dataset.

## Overview

Millions of customer reviews contain valuable information about product quality, customer satisfaction, and recurring problems. However, manually analyzing large collections of reviews is time-consuming.

**Sephora Review Intelligence** turns raw customer reviews into an interactive analytics dashboard. It combines data analysis, natural language processing, machine learning, and large language models to help explore customer opinions and identify patterns in product feedback.

## Features

- **Dashboard Overview:** Review volume, product catalogue statistics, average ratings, rating distributions, and customer sentiment.
- **Product Explorer:** Search and filter the product catalogue by name, brand, and category. Explore product details and customer reviews.
- **Sentiment Intelligence:** Rating-derived sentiment analysis and optional Transformer-based sentiment predictions.
- **Aspect Analysis:** Explore customer feedback about product characteristics such as texture, packaging, price, and performance.
- **Complaint Intelligence:** Identify recurring complaint signals and discover frequently occurring review themes.
- **AI Insights Assistant:** Ask natural-language questions about customer reviews and generate answers using Groq-powered LLMs with retrieved review evidence.
- **Offline Fallback:** Continue using extractive review analysis when the Groq API is not configured.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly |
| NLP | Hugging Face Transformers, TF-IDF |
| Machine Learning | Scikit-learn |
| LLM Integration | Groq API |
| LLM Model | `openai/gpt-oss-120b` |
| Data Storage | CSV |

## Dataset and Attribution

**Source:** [Sephora Products and Skincare Reviews — Kaggle](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews)

**Dataset author:** Nady Inky

The dataset contains product catalogue information and customer reviews, including ratings, review text, product names, brands, prices, and customer feedback attributes.

The Kaggle dataset page indicates a CC BY 4.0 license. Check the current dataset license and attribution requirements before redistributing the dataset or derived data.

### Expected dataset structure

Place the downloaded CSV files inside `data/raw/`:

```text
data/
└── raw/
    ├── product_info.csv
    ├── reviews_0-250.csv
    ├── reviews_250-500.csv
    ├── reviews_500-750.csv
    ├── reviews_750-1250.csv
    └── reviews_1250-end.csv
```

**Important:** The dataset CSV files are not included in this repository. Download them directly from Kaggle. Do not commit raw or processed datasets to Git.

## Project Structure

```text
sephora-review-intelligence/
│
├── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── sentiment_analysis.py
│   ├── aspect_analysis.py
│   ├── complaint_detection.py
│   ├── topic_modeling.py
│   ├── model_training.py
│   ├── insights_generator.py
│   └── visualizations.py
│
├── tests/
│
├── .env.example
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/YOUR_USERNAME/sephora-review-intelligence.git
cd sephora-review-intelligence
```

### 2. Create a virtual environment

This project can be installed using Python 3.11 or another Python version supported by the dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Add the dataset

Download the Kaggle dataset and place the CSV files inside:

```text
data/raw/
```

### 5. Configure Groq API (Optional)

The AI Insights Assistant supports Groq-powered responses.

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Get an API key from [Groq Console](https://console.groq.com/keys).

The `.env` file is excluded from Git. Never commit or share your API key.

If Groq is not configured, the application uses its existing offline extractive analysis instead.

### 6. Run the application

```powershell
python -m streamlit run app.py
```

The dashboard will be available locally in your browser.

## Running Tests

Run the test suite from the project root:

```powershell
python -m pytest -q
```

## NLP Methodology

### Text Preprocessing

Review text is normalized before analysis. The preprocessing workflow preserves negation and punctuation where relevant to sentiment interpretation.

### Sentiment Analysis

The dashboard supports two sentiment approaches:

**1. Rating-derived sentiment baseline**

Customer star ratings are mapped into three sentiment categories:

- 1–2 stars: Negative
- 3 stars: Neutral
- 4–5 stars: Positive

This is a rating-derived proxy, not an NLP model prediction.

**2. Transformer-based sentiment analysis**

An optional pretrained Hugging Face model is used:

`distilbert-base-uncased-finetuned-sst-2-english`

The model predicts positive or negative sentiment. It is a binary classifier and does not produce a neutral category.

Transformer inference is optional and limited to a configurable review sample to reduce CPU and memory usage.

### Aspect Analysis

Aspect analysis uses predefined product-related keywords and local context rules to identify feedback about characteristics such as:

- Price
- Texture
- Packaging
- Hydration
- Ingredients
- Product performance

This is a lightweight rule-based approach, not a validated production aspect-based sentiment analysis model.

### Complaint Detection

Complaint detection uses predefined phrase groups to identify recurring customer concerns. A single review may match multiple complaint categories.

### Topic Discovery

Topic discovery uses TF-IDF-based term analysis to identify frequently occurring words and review themes. It is a lightweight exploration method rather than BERTopic or advanced topic clustering.

## Machine Learning Methodology

The `src/model_training.py` module compares two traditional machine learning approaches:

- TF-IDF + Logistic Regression
- TF-IDF + Linear Support Vector Machine

The TF-IDF vectorizer is included inside a Scikit-learn Pipeline and fitted only on the training split to prevent data leakage.

The evaluation labels are derived from customer star ratings. Consequently, the reported metrics measure agreement with rating-derived sentiment categories, not independently human-annotated sentiment.

Transformer predictions are handled separately and are not evaluated against their own predictions.

## AI Insights Assistant

The AI Insights Assistant allows users to ask natural-language questions about customer reviews.

Example questions:

- What do customers complain about most?
- What do customers like about this product?
- What do customers mention about hydration and texture?
- What recurring packaging problems appear in customer reviews?
- What are the most common negative experiences?

When configured, the assistant:

1. Retrieves relevant review excerpts using keyword-based matching.
2. Sends the retrieved evidence and user's question to a Groq-hosted LLM.
3. Generates a concise answer grounded in the supplied reviews.
4. Displays supporting customer review excerpts.

The application uses `openai/gpt-oss-120b` as its default Groq model.

If the Groq API is unavailable or not configured, the assistant falls back to the existing offline extractive analysis.

**Note:** Review retrieval currently uses keyword matching, not semantic vector search. The LLM answers are grounded in retrieved excerpts, so they should not be interpreted as statistically representative conclusions about the entire dataset.

## Limitations

- The dataset is a historical snapshot and does not represent live Sephora data.
- Sampling affects observed review frequencies and patterns.
- Keyword-based analysis can miss paraphrases and misunderstand context.
- Aspect analysis and complaint detection are heuristic baselines.
- The pretrained SST-2 model is a general-domain English binary sentiment classifier.
- Customer reviews are subjective and should not be treated as medical evidence.
- Product-level rating metadata may differ from ratings calculated from individual review rows.
- Rating-derived sentiment is not equivalent to independently verified customer sentiment.
- Groq-generated insights depend on the quality and relevance of retrieved review excerpts.
- Correlations and recurring phrases do not establish causal relationships.

## Resource-Conscious Operation

The dashboard is designed to work with sampled review data.

Recommended starting point:

- 10,000–25,000 reviews for initial exploration.
- Enable Transformer inference only when needed.
- Increase the review sample gradually based on available memory and CPU resources.
- For full-scale processing, persist processed batches and avoid repeatedly analyzing previously processed review IDs.

CPU-only execution is supported.

## Future Improvements

- Manually annotate a stratified review sample for better evaluation.
- Evaluate domain-specific and multilingual sentiment models.
- Implement validated aspect-based sentiment analysis.
- Add semantic search and vector-based review retrieval.
- Explore BERTopic for more advanced topic discovery.
- Add temporal sentiment and complaint trend analysis.
- Include confidence intervals and more robust evaluation metrics.
- Improve LLM answer traceability with review IDs and source references.
- Add automated testing and continuous integration.
- Deploy the dashboard to a cloud environment.

## Contributing

Contributions, suggestions, and bug reports are welcome.

To contribute:

1. Fork this repository.
2. Create a feature branch:

   ```bash
   git checkout -b feature/your-feature-name
   ```

3. Make your changes and add or update tests where appropriate.
4. Run the test suite:

   ```bash
   python -m pytest -q
   ```

5. Commit your changes:

   ```bash
   git commit -m "Add: describe your changes"
   ```

6. Push your branch and open a Pull Request.

Please keep contributions focused, document significant changes, and avoid committing API keys, credentials, or dataset files.

For larger changes, open an issue first to discuss the proposed improvement.

## License

The source code of this project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

The MIT License applies to the project's original source code. Third-party datasets, libraries, pretrained models, and external services remain subject to their respective licenses and terms of use.

## Author

**Melisa Sever**

AI & Software Engineer

[GitHub](https://github.com/melisasvr)

---

- Built with Python, Streamlit, NLP, Machine Learning, and LLMs.