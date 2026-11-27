
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

base = Path(__file__).parent

movies = pd.read_csv(base / "movies.csv")

movies["tags"] = (
    movies["genres"].fillna("") + " " +
    movies["keywords"].fillna("")
)

vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(movies["tags"])
similarity = cosine_similarity(vectors)

def recommend(movie):
    index = movies[movies["title"] == movie].index[0]
    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    return [(i, s) for i, s in scores if i != index][:5] 
    
def show_poster(title):
    for folder in [base, base / "posters"]:
        if folder.exists():
            for poster in folder.iterdir():
                if (
                    poster.is_file()
                    and poster.stem.lower().strip() == title.lower().strip()
                    and poster.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
                ):
                    st.image(str(poster), use_container_width=True)
                    return

    st.info("🎬 Poster coming soon")
st.title("🎬 Movie Recommendation System")
st.subheader("Discover Your Next Favourite Movie")

st.metric("Total Movies Available", len(movies))

selected_movie = st.selectbox(
    "Select your favourite movie",
    movies["title"].tolist()
)

if st.button("Recommend Movies", type="primary"):

    st.subheader("Your Selected Movie")

    left, right = st.columns([1, 4])

    with left:
        show_poster(selected_movie)

    with right:
        st.header(selected_movie)

    st.divider()
    st.subheader("Recommended Movies")

    recommendations = recommend(selected_movie)
    columns = st.columns(5)

    for col, (index, score) in zip(columns, recommendations):
        with col:
            title = movies.iloc[index]["title"]

            show_poster(title)

            st.subheader(title)
            st.write(movies.iloc[index]["genres"])
            st.metric("Similarity", f"{score * 100:.1f}%")

st.divider()
st.caption("Machine Learning Internship Project")
st.caption("TF-IDF and Cosine Similarity")
