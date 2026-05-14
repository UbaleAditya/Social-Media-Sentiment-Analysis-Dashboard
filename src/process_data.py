import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def clean_text(text):
    # Remove special characters and links
    text = re.sub(r"http\S+|[^A-Za-z\s]", "", text)
    text = text.lower()
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

# Load and clean
df = pd.read_csv("data/tweets.csv")
df['Cleaned_Text'] = df['Text'].apply(clean_text)
df.to_csv("data/tweets_cleaned.csv", index=False)
print("Data cleaned successfully!")