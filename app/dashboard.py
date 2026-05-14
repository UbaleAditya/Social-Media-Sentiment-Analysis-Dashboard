import streamlit as st
import joblib
import pandas as pd
import plotly.express as px

# Load model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Page Config
st.set_page_config(page_title="Sentiment AI", layout="wide")
st.title("📊 Social Media Sentiment Analysis Dashboard")
st.markdown("---")

# Sidebar
st.sidebar.header("User Settings")
input_type = st.sidebar.radio("Choose Data Source:", ["Single Input", "Upload CSV File"])

if input_type == "Single Input":
    user_input = st.text_area("Enter your social media comment here:")
    if st.button("Analyze Sentiment"):
        vec = vectorizer.transform([user_input])
        pred = model.predict(vec)[0]
        color = "green" if pred == "positive" else "red" if pred == "negative" else "gray"
        st.markdown(f"### Result: :{color}[{pred.upper()}]")

else:
    uploaded_file = st.file_uploader("Upload CSV", type="csv")
    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        # Ensure your CSV has a column named 'Cleaned_Text'
        data['Predicted'] = model.predict(vectorizer.transform(data['Cleaned_Text']))
        
        st.write("### Analysis Preview")
        st.dataframe(data.head())
        
        # Professional Pie Chart
        fig = px.pie(data, names='Predicted', title='Sentiment Distribution', hole=0.3)
        st.plotly_chart(fig, use_container_width=True)