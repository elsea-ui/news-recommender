import streamlit as st
import requests
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# -------------------------------
# 1. Config
# -------------------------------
API_KEY = os.getenv("API_KEY")  # Loaded from Streamlit secrets
BASE_URL = "https://newsapi.org/v2/"

# -------------------------------
# 2. Helper functions
# -------------------------------
def fetch_news(query=None):
    if query:
        url = f"{BASE_URL}everything?q={query}&language=en&pageSize=50&apiKey={API_KEY}"
    else:
        url = f"{BASE_URL}top-headlines?language=en&pageSize=50&apiKey={API_KEY}"
    response = requests.get(url)
    data = response.json()
    articles = []
    for item in data.get("articles", []):
        articles.append({
            "title": item["title"],
            "description": item.get("description") or "",
            "content": item.get("content") or "",
            "url": item["url"],
            "source": item["source"]["name"]
        })
    df = pd.DataFrame(articles)
    if not df.empty:
        df["text"] = df["title"].fillna("") + " " + df["description"].fillna("") + " " + df["content"].fillna("")
    return df

def build_model(texts):
    tfidf = TfidfVectorizer(stop_words="english", max_df=0.6, min_df=2, ngram_range=(1,2))
    tfidf_matrix = tfidf.fit_transform(texts)
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

def recommend_by_index(index, cosine_sim, df, top_n=5):
    sim_scores = list(enumerate(cosine_sim[index]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    top_indices = [i for i, _ in sim_scores[1:top_n+1]]
    return df.iloc[top_indices][["title","source","url"]]

# -------------------------------
# 3. Streamlit UI
# -------------------------------
st.set_page_config(page_title="Live News Recommender", layout="wide")
st.title("📰 Live News Recommender (NewsAPI)")
st.write("Find similar articles from live news using TF-IDF + cosine similarity.")

mode = st.radio("Choose mode:", ["Pick an Article", "Search by Keyword"])

if mode == "Pick an Article":
    df = fetch_news()
    if df.empty:
        st.warning("No news articles found.")
    else:
        cosine_sim = build_model(df["text"])
        article_titles = df["title"].tolist()
        selected_title = st.selectbox("Choose an article:", article_titles)
        if selected_title:
            idx = df.index[df["title"] == selected_title][0]
            st.subheader("📌 Selected Article")
            st.markdown(f"**{df.iloc[idx]['title']}**")
            st.write(df.iloc[idx]['description'])
            st.markdown(f"[Read full article]({df.iloc[idx]['url']})")
            st.subheader("🔍 Recommended Articles")
            recs = recommend_by_index(idx, cosine_sim, df, top_n=5)
            for _, row in recs.iterrows():
                st.markdown(f"- **{row['title']}** ({row['source']}) 👉 [Read here]({row['url']})")
else:
    query = st.text_input("Enter a keyword (e.g., AI, Bitcoin, Football):")
    if query:
        df = fetch_news(query)
        if df.empty:
            st.warning("No articles found for your query.")
        else:
            cosine_sim = build_model(df["text"])
            st.subheader(f"📌 Articles for '{query}'")
            for i, row in df.head(5).iterrows():
                st.markdown(f"**{row['title']}** ({row['source']}) 👉 [Read here]({row['url']})")
            st.subheader("🔍 Recommended Articles (based on first result)")
            recs = recommend_by_index(0, cosine_sim, df, top_n=5)
            for _, row in recs.iterrows():
                st.markdown(f"- **{row['title']}** ({row['source']}) 👉 [Read here]({row['url']})")
