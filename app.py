import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn import metrics
from collections import Counter

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Fraude con KMeans", layout="wide")
st.title("Análisis de Fraude - KMeans")

# ---------------- CARGA DATA ----------------
df = pd.read_csv("creditcard.csv")

# ---------------- INFO DATASET ----------------
st.subheader("Información del Dataset")
st.write("Shape:", df.shape)
st.write("Distribución de clases:")
st.write(df["Class"].value_counts())

# ---------------- CONTROL DE K ----------------
st.sidebar.title("Parámetros")
k = st.sidebar.slider("Número de clusters (k)", min_value=2, max_value=12, value=6)

# ---------------- DISTRIBUCIONES ----------------
st.subheader("Distribución de Features")

features = df.drop("Class", axis=1)

fig, axs = plt.subplots(4, 4, figsize=(14, 12))
axs = axs.flatten()

for i, f in enumerate(features.columns[:16]):
    sns.histplot(df[f][df["Class"] == 1], ax=axs[i], color="red", kde=True)
    sns.histplot(df[f][df["Class"] == 0], ax=axs[i], color="blue", kde=True)
    axs[i].set_title(f)
    axs[i].set_xlabel("")

plt.tight_layout()
st.pyplot(fig)

# ---------------- KMEANS ----------------
st.subheader("KMeans Clustering")

df2 = df.drop(["Time", "Amount"], axis=1)
X = df2[["V10", "V14"]].copy()
y = df2["Class"].copy()

kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X)

st.write("Clusters generados:")
st.write(clusters)

# ---------------- EVALUACIÓN ----------------
counter = Counter(clusters.tolist())
bad_counter = Counter(clusters[y == 1].tolist())

cluster_table = []
for key in sorted(counter.keys()):
    cluster_table.append({
        "Cluster": key,
        "Total": counter[key],
        "Maliciosos": bad_counter[key]
    })

st.subheader("Contenido de Clusters")
st.table(pd.DataFrame(cluster_table))

# ---------------- MÉTRICAS ----------------
def purity_score(y_true, y_pred):
    cm = metrics.cluster.contingency_matrix(y_true, y_pred)
    return np.sum(np.max(cm, axis=0)) / np.sum(cm)

st.subheader("Métricas")
st.metric("Purity Score", round(purity_score(y, clusters), 4))
st.metric("Silhouette", round(metrics.silhouette_score(X, clusters, sample_size=10000), 4))
st.metric("Calinski-Harabasz", round(metrics.calinski_harabasz_score(X, clusters), 2))
