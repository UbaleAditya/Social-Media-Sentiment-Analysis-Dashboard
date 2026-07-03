# Social Media Sentiment Analysis Dashboard

## Overview
An industry-oriented Machine Learning project that automates the analysis of public sentiment from social media data. This dashboard classifies text into positive, negative, or neutral categories using NLP and Logistic Regression.

## Industry Relevance
Companies like Netflix, Swiggy, and Zomato utilize these techniques to monitor customer satisfaction, product reviews, and brand reputation in real-time.

## Tech Stack
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **NLP & Modeling:** NLTK, Scikit-learn
* **Dashboard:** Streamlit, Plotly

## How to Run
1. Clone this repository: `git clone <your-repo-url>`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the dashboard: `streamlit run app/dashboard.py`

## TweetClaw Export Data

Convert a reviewed TweetClaw CSV, JSON, JSONL, or NDJSON export into the
existing `data/tweets.csv` training file:

```bash
python tweetclaw_to_tweets_csv.py exports/tweetclaw.json
python src/process_data.py
python src/train_model.py
```

The converter writes the `Text,Sentiment` columns expected by the current
cleaning and training scripts. Rows without text or a usable sentiment label are
skipped unless you intentionally set `--default-sentiment neutral`.

## Learning Outcomes
This project demonstrates end-to-end ML pipeline development, from data cleaning and model training to deployment in a web-based dashboard.
