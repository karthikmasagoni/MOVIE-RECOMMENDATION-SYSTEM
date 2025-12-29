import pandas as pd
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

## LOADING DATASET ##

movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

print(movies.columns)
print(ratings.columns)

## MERGING DATASETS ##

data = pd.merge(ratings, movies, on="movieId")

## CREATING USER-MOVIE MATRIX ## 

movie_matrix = data.pivot_table(
    index="title",
    columns="userId",
    values="rating"
).fillna(0)

## COMPUTING COSINE SIMILARITIES ##

similarity_matrix = cosine_similarity(movie_matrix)

## COVERTING TO DATAFRAME ##

similarity_df = pd.DataFrame(
    similarity_matrix,
    index=movie_matrix.index,
    columns=movie_matrix.index
)

## RECOMMENDATION FUNTION ##

def recommend_movies(movie_name, num_recommendations=5):
    if movie_name not in similarity_df.index:
        return []

    similar_scores = similarity_df[movie_name]
    similar_movies = (
        similar_scores
        .sort_values(ascending=False)
        .iloc[1:num_recommendations+1]
    )
    return list(similar_movies.index)

## OUTPUT IN STREAMLIT UI ##

st.title("Movie Recommendation System")

movie_selected = st.selectbox(
    "Select a movie:",
    movie_matrix.index
)

if st.button("Recommend"):
    recommendations = recommend_movies(movie_selected)

    if recommendations:
        st.subheader("Recommended Movies:")
        for movie in recommendations:
            st.write("👉", movie)
    else:
        st.write("No recommendations found.")