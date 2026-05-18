import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.title("Student Performance Clustering")

# Upload dataset
uploaded_file = st.file_uploader(
    "Upload StudentsPerformance.csv",
    type=["csv"]
)

if uploaded_file is not None:

    # Read dataset
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset")
    st.write(df.head())

    # Select features
    X = df[['math score', 'reading score', 'writing score']]

    # Remove outliers
    Q1 = X.quantile(0.25)
    Q3 = X.quantile(0.75)

    IQR = Q3 - Q1

    X = X[~((X < (Q1 - 1.0 * IQR)) |
            (X > (Q3 + 1.0 * IQR))).any(axis=1)]

    # Scale data
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # KMeans
    kmeans = KMeans(n_clusters=3, random_state=42)

    clusters = kmeans.fit_predict(X_scaled)

    X['Cluster'] = clusters

    # Cluster labels
    cluster_means = X.groupby('Cluster').mean()

    sorted_clusters = cluster_means.mean(axis=1).sort_values()

    risk_cluster = sorted_clusters.index[0]
    average_cluster = sorted_clusters.index[1]
    topper_cluster = sorted_clusters.index[2]

    cluster_names = {
        topper_cluster: "Topper",
        average_cluster: "Average Student",
        risk_cluster: "Risk Student"
    }

    X['Student Type'] = X['Cluster'].map(cluster_names)

    st.subheader("Clustered Students")
    st.write(X.head())

    # Visualization
    st.subheader("Cluster Visualization")

    fig, ax = plt.subplots(figsize=(10,7))

    sns.scatterplot(
        x=X['math score'],
        y=X['reading score'],
        hue=X['Student Type'],
        palette='deep',
        s=120,
        ax=ax
    )

    plt.title("Student Performance Clustering")

    st.pyplot(fig)