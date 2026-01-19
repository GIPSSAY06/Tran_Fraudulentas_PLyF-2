import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from django.shortcuts import render
from sklearn.cluster import KMeans
from sklearn import metrics
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
PLOTS_PATH = os.path.join(BASE_DIR, "app", "static", "plots")

os.makedirs(PLOTS_PATH, exist_ok=True)

def purity_score(y_true, y_pred):
    contingency_matrix = metrics.cluster.contingency_matrix(y_true, y_pred)
    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)

def index(request):
    k = int(request.GET.get("k", 6))

    df = pd.read_csv(DATA_PATH)
    shape = df.shape
    class_counts = df["Class"].value_counts().to_dict()

    # --- Distribuciones ---
    features = df.drop("Class", axis=1)
    dist_path = os.path.join(PLOTS_PATH, "dist.png")

    plt.figure(figsize=(12, 24))
    for i, f in enumerate(features.columns[:16]):
        plt.subplot(4, 4, i + 1)
        sns.histplot(df[f][df["Class"] == 1], color="r", kde=True)
        sns.histplot(df[f][df["Class"] == 0], color="b", kde=True)
        plt.title(f)
        plt.xlabel("")
    plt.tight_layout()
    plt.savefig(dist_path)
    plt.close()

    # --- KMeans ---
    df2 = df.drop(["Time", "Amount"], axis=1)
    X = df2[["V10", "V14"]].copy()
    y = df2["Class"].copy()

    kmeans = KMeans(n_clusters=k, random_state=42)
    clusters = kmeans.fit_predict(X)

    counter = Counter(clusters.tolist())
    bad_counter = Counter(clusters[y == 1].tolist())

    cluster_info = []
    for key in sorted(counter.keys()):
        cluster_info.append({
            "label": key,
            "total": counter[key],
            "malicious": bad_counter[key]
        })

    purity = round(purity_score(y, clusters), 4)
    silhouette = round(metrics.silhouette_score(X, clusters, sample_size=10000), 4)
    calinski = round(metrics.calinski_harabasz_score(X, clusters), 2)

    return render(request, "index.html", {
        "k": k,
        "shape": shape,
        "class_counts": class_counts,
        "cluster_info": cluster_info,
        "purity": purity,
        "silhouette": silhouette,
        "calinski": calinski,
        "dist_plot": "/static/plots/dist.png"
    })
