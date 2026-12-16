import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


st.title("Word Embeddings Visualizer")

default = ("king, queen, man, woman, cat, dog, puppy, kitten, "
           "car, truck, bus, apple, banana, orange")
words = [w.strip() for w in
         st.text_area("Words (comma separated)", default).split(",")
         if w.strip()]

#print (words)
if st.button("Visualize"):
    if len(words) < 3:
        st.warning("Enter at least 3 words.")
        st.stop()

    with st.spinner("Embedding..."):
        vectors = np.array(load_model().encode(words))

    points = PCA(n_components=2).fit_transform(vectors)
 
    print (points)
    # points[:, 0] and points[:, 1] use NumPy slicing on the 14 × 2 array from PCA, where each row is one word's (x, y):
    # points[:, 0] takes all rows, column 0, so every word's x value.
    # points[:, 1] takes all rows, column 1, so every word's y value.
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(points[:, 0], points[:, 1])
    for (x, y), word in zip(points, words):
        ax.annotate(word, (x, y), xytext=(5, 5), textcoords="offset points")
    ax.set_title(f"{len(words)} words: {vectors.shape[1]} dimensions reduced to 2D")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    st.pyplot(fig)

    with st.expander("Show first 8 values of each vector"):
        for word, vec in zip(words, vectors):
            st.write(f"**{word}**: {np.round(vec[:8], 3).tolist()}")