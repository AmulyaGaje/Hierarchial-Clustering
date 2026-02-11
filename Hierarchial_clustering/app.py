import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage

# ==================================
# APP CONFIGURATION
# ==================================
st.set_page_config(page_title="News Topic Discovery Dashboard", layout="wide")

st.title("🟣 News Topic Discovery Dashboard")
st.markdown(
    "This system uses Hierarchical Clustering to automatically group similar news articles based on textual similarity."
)

# ==================================
# SIDEBAR – DATASET HANDLING
# ==================================
st.sidebar.header("📂 Dataset Handling")

uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

@st.cache_data
def load_data(file):
    try:
        df = pd.read_csv(file, encoding="utf-8")
    except:
        df = pd.read_csv(file, encoding="latin1")
    return df

if uploaded_file is not None:

    df = load_data(uploaded_file)

    # Automatically detect text column
    text_column = None
    for col in df.columns:
        if df[col].dtype == object:
            text_column = col
            break

    if text_column is None:
        st.error("No text column detected!")
        st.stop()

    st.success(f"Detected text column: {text_column}")

    # ==================================
    # TEXT VECTORIZATION CONTROLS
    # ==================================
    st.sidebar.header("📝 Text Vectorization Controls")

    max_features = st.sidebar.slider("Maximum TF-IDF Features", 100, 2000, 1000)

    use_stopwords = st.sidebar.checkbox("Use English Stopwords", value=True)

    ngram_option = st.sidebar.selectbox(
        "N-gram Range",
        ["Unigrams", "Bigrams", "Unigrams + Bigrams"]
    )

    if ngram_option == "Unigrams":
        ngram_range = (1,1)
    elif ngram_option == "Bigrams":
        ngram_range = (2,2)
    else:
        ngram_range = (1,2)

    # ==================================
    # HIERARCHICAL CONTROLS
    # ==================================
    st.sidebar.header("🌳 Hierarchical Clustering Controls")

    linkage_method = st.sidebar.selectbox(
        "Linkage Method",
        ["ward", "complete", "average", "single"]
    )

    dendro_samples = st.sidebar.slider(
        "Number of Articles for Dendrogram",
        20, 200, 100
    )

    # ==================================
    # TEXT CLEANING
    # ==================================
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text)
        return text

    df[text_column] = df[text_column].apply(clean_text)

    # ==================================
    # TF-IDF VECTORIZATION
    # ==================================
    vectorizer = TfidfVectorizer(
        stop_words="english" if use_stopwords else None,
        max_features=max_features,
        ngram_range=ngram_range
    )

    X = vectorizer.fit_transform(df[text_column])

    # ==================================
    # DENDROGRAM SECTION
    # ==================================
    if st.button("🟦 Generate Dendrogram"):

        st.subheader("Dendrogram Visualization")

        subset = X[:dendro_samples].toarray()

        Z = linkage(subset, method=linkage_method)

        fig, ax = plt.subplots(figsize=(10,5))
        dendrogram(Z)
        plt.title("Dendrogram")
        plt.xlabel("Article Index")
        plt.ylabel("Distance")
        st.pyplot(fig)

        st.info(
            "Look for large vertical gaps. Cut the tree before the largest jump to decide the number of clusters."
        )

    # ==================================
    # APPLY CLUSTERING
    # ==================================
    st.subheader("Apply Clustering")

    n_clusters = st.number_input(
        "Number of Clusters",
        min_value=2,
        max_value=15,
        value=5
    )

    if st.button("🟩 Apply Clustering"):

        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage_method
        )

        labels = model.fit_predict(X.toarray())
        df["Cluster"] = labels

        # ==================================
        # CLUSTER SUMMARY
        # ==================================
        st.subheader("Cluster Summary")

        feature_names = vectorizer.get_feature_names_out()

        summary_data = []

        for cluster in range(n_clusters):
            cluster_indices = np.where(labels == cluster)[0]
            cluster_text = X[cluster_indices]

            mean_tfidf = np.mean(cluster_text.toarray(), axis=0)
            top_indices = mean_tfidf.argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_indices]

            snippet = df.iloc[cluster_indices[0]][text_column][:150]

            summary_data.append([
                cluster,
                len(cluster_indices),
                ", ".join(top_words),
                snippet
            ])

        summary_df = pd.DataFrame(
            summary_data,
            columns=["Cluster ID", "Number of Articles", "Top Keywords", "Sample Snippet"]
        )

        st.dataframe(summary_df)

        # ==================================
        # VALIDATION SECTION
        # ==================================
        st.subheader("📊 Validation")

        score = silhouette_score(X, labels)

        st.metric("Silhouette Score", round(score, 3))

        if score > 0.6:
            st.success("Clusters are well separated.")
        elif score > 0.3:
            st.warning("Clusters moderately separated.")
        else:
            st.error("Clusters overlap significantly.")

        # ==================================
        # BUSINESS INTERPRETATION
        # ==================================
        st.subheader("Business Insights")

        for cluster in range(n_clusters):
            st.markdown(
                f"🟣 Cluster {cluster}: Articles in this group share similar themes and vocabulary patterns."
            )

        # ==================================
        # USER GUIDANCE
        # ==================================
        st.info(
            "Articles grouped in the same cluster share similar vocabulary and themes. "
            "These clusters can be used for automatic tagging, recommendations, and content organization."
        )
