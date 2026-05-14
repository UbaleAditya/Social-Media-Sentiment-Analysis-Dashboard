import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load cleaned data
data = pd.read_csv("data/tweets_cleaned.csv")

# Vectorization
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['Cleaned_Text'])
y = data['Sentiment']

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save files
joblib.dump(model, "models/sentiment_model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")
print("Model trained and saved!")