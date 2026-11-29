import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Analisis Clustering Telco Customer Churn",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Analisis Clustering Telco Customer Churn")
st.write(
    "Aplikasi ini mengimplementasikan K-Means, K-Medoids, K-Modes, "
    "dan K-Prototypes untuk mengelompokkan pelanggan Telco."
)

SAMPLE_SIZE = 1500  # sampel untuk perhitungan jarak/silhouette agar memori aman
RANDOM_STATE = 42


# ----------------------------------------------------------------------
# K-Medoids (implementasi sendiri, tanpa scikit-learn-extra)
# ----------------------------------------------------------------------
def kmedoids_fit(X, k, max_iter=100, random_state=42, fit_size=2000):
    """K-Medoids (alternating/Voronoi iteration) dengan jarak Euclidean.

    Medoid dicari pada sampel (fit_size) agar efisien, lalu seluruh data
    dialokasikan ke medoid terdekat.
    """
    rng = np.random.RandomState(random_state)
    n = X.shape[0]
    idx = rng.choice(n, size=min(fit_size, n), replace=False)
    Xs = X[idx]
    D = pairwise_distances(Xs, metric="euclidean")

    # Inisialisasi ala k-medoids++
    medoids = [int(rng.randint(len(Xs)))]
    for _ in range(1, k):
        d_min = D[:, medoids].min(axis=1)
        probs = d_min ** 2
        probs = probs / probs.sum() if probs.sum() > 0 else None
        medoids.append(int(rng.choice(len(Xs), p=probs)))
    medoids = np.array(medoids)

    for _ in range(max_iter):
        assign = D[:, medoids].argmin(axis=1)
        new_medoids = medoids.copy()
        for c in range(k):
            members = np.where(assign == c)[0]
            if len(members) == 0:
                continue
            sub = D[np.ix_(members, members)]
            new_medoids[c] = members[sub.sum(axis=1).argmin()]
        if np.array_equal(new_medoids, medoids):
            break
        medoids = new_medoids

    medoid_points = Xs[medoids]
    labels = pairwise_distances(X, medoid_points).argmin(axis=1)
    return labels, medoid_points


def hamming_matrix(arr):
    """Jumlah atribut yang berbeda antar baris (data kategorik ter-encode)."""
    return pairwise_distances(arr, metric="hamming") * arr.shape[1]


# ----------------------------------------------------------------------
# Sidebar & data
# ----------------------------------------------------------------------
st.sidebar.header("Pengaturan Analisis")
uploaded_file = st.sidebar.file_uploader(
    "Unggah dataset CSV",
    type=["csv"],
    help="Gunakan dataset WA_Fn-UseC_-Telco-Customer-Churn.csv",
)
default_path = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


@st.cache_data
def load_data(file, path):
    if file is not None:
        return pd.read_csv(file)
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None


df_raw = load_data(uploaded_file, default_path)

if df_raw is None:
    st.info(
        "Silakan unggah file **WA_Fn-UseC_-Telco-Customer-Churn.csv** "
        "melalui sidebar. Jika menjalankan aplikasi secara lokal, file CSV "
        "juga dapat diletakkan satu folder dengan app.py."
    )
    st.stop()

df = df_raw.copy()

required_columns = {
    "customerID", "SeniorCitizen", "tenure",
    "MonthlyCharges", "TotalCharges", "Churn",
}
missing_columns = required_columns.difference(df.columns)
if missing_columns:
    st.error(f"Kolom wajib tidak ditemukan: {', '.join(sorted(missing_columns))}")
    st.stop()

st.subheader("1. Data Awal")
c1, c2, c3 = st.columns(3)
c1.metric("Jumlah baris", f"{df.shape[0]:,}")
c2.metric("Jumlah kolom", f"{df.shape[1]:,}")
c3.metric("Duplikasi", f"{df.duplicated().sum():,}")
st.dataframe(df.head(10))
with st.expander("Informasi tipe data dan missing values"):
    info_df = pd.DataFrame({
        "Tipe Data": df.dtypes.astype(str),
        "Missing Values": df.isna().sum(),
        "Persentase Missing (%)": (df.isna().mean() * 100).round(2),
    })
    st.dataframe(info_df)

# ----------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------
st.subheader("2. Preprocessing")
duplicate_count = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing_total = int(df["TotalCharges"].isna().sum())
median_total = df["TotalCharges"].median()
df["TotalCharges"] = df["TotalCharges"].fillna(median_total)

st.write(f"- Baris duplikat yang dihapus: **{duplicate_count}**")
st.write(f"- Missing pada `TotalCharges` setelah konversi numerik: **{missing_total}**")
st.write(f"- Missing `TotalCharges` diisi dengan median: **{median_total:.2f}**")

# customerID tidak dipakai clustering. Churn disimpan sebagai target evaluasi.
df_cluster = df.drop(columns=["customerID"]).copy()
target = df_cluster["Churn"].copy()

numerical_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
categorical_cols = [
    c for c in df_cluster.columns if c not in numerical_cols and c != "Churn"
]

scaler = StandardScaler()
X_num_scaled = pd.DataFrame(
    scaler.fit_transform(df_cluster[numerical_cols]),
    columns=numerical_cols,
    index=df_cluster.index,
)
X_cat = df_cluster[categorical_cols].fillna("Missing").astype(str)

with st.expander("Lihat data numerik dan kategorik setelah preprocessing"):
    st.markdown("**Data numerik terstandardisasi**")
    st.dataframe(X_num_scaled.head())
    st.markdown("**Data kategorik**")
    st.dataframe(X_cat.head())

st.sidebar.subheader("Parameter Clustering")
optimal_k = st.sidebar.slider("Jumlah cluster (k)", min_value=2, max_value=10, value=3)
run_analysis = st.sidebar.button("Jalankan Analisis", type="primary")

if not run_analysis:
    st.warning("Atur jumlah cluster pada sidebar, lalu klik **Jalankan Analisis**.")
    st.stop()

if len(df_cluster) <= optimal_k:
    st.error("Jumlah baris data harus lebih besar daripada jumlah cluster.")
    st.stop()

# ----------------------------------------------------------------------
# Clustering
# ----------------------------------------------------------------------
Xn = X_num_scaled.to_numpy()
# Encode kategorik ke integer (untuk perhitungan jarak Hamming)
X_cat_codes = X_cat.apply(lambda s: s.astype("category").cat.codes).to_numpy()

rng = np.random.RandomState(RANDOM_STATE)
sample_n = min(SAMPLE_SIZE, len(df_cluster))
sample_idx = rng.choice(len(df_cluster), size=sample_n, replace=False)

with st.spinner("Menjalankan empat metode clustering. Proses dapat memerlukan waktu..."):
    k_values = list(range(2, min(11, len(df_cluster))))

    # Elbow & silhouette K-Means
    inertia, km_silhouette = [], []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(Xn)
        inertia.append(model.inertia_)
        km_silhouette.append(
            silhouette_score(Xn, labels, sample_size=sample_n, random_state=RANDOM_STATE)
        )

    # Elbow & silhouette K-Modes
    D_cat_sample = hamming_matrix(X_cat_codes[sample_idx])
    kmodes_costs, kmodes_silhouette = [], []
    for k in k_values:
        model = KModes(n_clusters=k, init="Huang", n_init=2, random_state=RANDOM_STATE)
        labels_all = model.fit_predict(X_cat)
        kmodes_costs.append(model.cost_)
        lab_s = labels_all[sample_idx]
        if len(np.unique(lab_s)) > 1:
            kmodes_silhouette.append(
                silhouette_score(D_cat_sample, lab_s, metric="precomputed")
            )
        else:
            kmodes_silhouette.append(np.nan)

    # Model final
    kmeans = KMeans(n_clusters=optimal_k, init="k-means++", n_init=10, random_state=RANDOM_STATE)
    labels_kmeans = kmeans.fit_predict(Xn)

    labels_kmedoids, _ = kmedoids_fit(Xn, optimal_k, random_state=RANDOM_STATE)

    kmodes = KModes(n_clusters=optimal_k, init="Huang", n_init=3, random_state=RANDOM_STATE)
    labels_kmodes = kmodes.fit_predict(X_cat)

    X_mixed = pd.concat([X_num_scaled.reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)
    categorical_indices = list(range(len(numerical_cols), len(numerical_cols) + len(categorical_cols)))
    kprototypes = KPrototypes(
        n_clusters=optimal_k, init="Cao", n_init=2, random_state=RANDOM_STATE, verbose=0
    )
    labels_kprototypes = kprototypes.fit_predict(
        X_mixed.to_numpy(), categorical=categorical_indices
    )

    df_result = df_cluster.copy()
    df_result["Cluster_KMeans"] = labels_kmeans
    df_result["Cluster_KMedoids"] = labels_kmedoids
    df_result["Cluster_KModes"] = labels_kmodes
    df_result["Cluster_KPrototypes"] = labels_kprototypes
    df_result["Churn"] = target.values

# ----------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------
st.subheader("3. Penentuan Jumlah Cluster")
tab1, tab2, tab3 = st.tabs(["K-Means: Elbow", "K-Means: Silhouette", "K-Modes"])
with tab1:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(k_values, inertia, marker="o")
    ax.set(xlabel="Jumlah Cluster (k)", ylabel="Inertia", title="Elbow Method - K-Means")
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)
with tab2:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(k_values, km_silhouette, marker="o")
    ax.set(xlabel="Jumlah Cluster (k)", ylabel="Silhouette Score", title="Silhouette - K-Means")
    ax.grid(True)
    st.pyplot(fig)
    plt.close(fig)
with tab3:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(k_values, kmodes_costs, marker="o")
    axes[0].set(title="Elbow - K-Modes", xlabel="Jumlah Cluster (k)", ylabel="Cost")
    axes[0].grid(True)
    axes[1].plot(k_values, kmodes_silhouette, marker="o")
    axes[1].set(title="Silhouette - K-Modes", xlabel="Jumlah Cluster (k)", ylabel="Silhouette Score")
    axes[1].grid(True)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Silhouette K-Modes dihitung menggunakan sampel {sample_n:,} baris untuk menghemat memori.")

st.subheader(f"4. Hasil Clustering (k = {optimal_k})")
cluster_cols = {
    "K-Means": "Cluster_KMeans",
    "K-Medoids": "Cluster_KMedoids",
    "K-Modes": "Cluster_KModes",
    "K-Prototypes": "Cluster_KPrototypes",
}
cols = st.columns(4)
for col, (name, column) in zip(cols, cluster_cols.items()):
    counts = df_result[column].value_counts().sort_index()
    col.metric(name, f"{len(counts)} cluster")
    col.dataframe(counts.rename("Jumlah Pelanggan"))

st.subheader("5. Evaluasi Model")
labels_map = {
    "K-Means": labels_kmeans,
    "K-Medoids": labels_kmedoids,
    "K-Modes": labels_kmodes,
    "K-Prototypes": labels_kprototypes,
}

# Matriks jarak hanya pada sampel agar tidak menghabiskan memori
D_num_s = pairwise_distances(Xn[sample_idx], metric="euclidean")
D_cat_s = hamming_matrix(X_cat_codes[sample_idx])
D_mixed_s = D_num_s + kprototypes.gamma * D_cat_s
distance_map = {
    "K-Means": D_num_s,
    "K-Medoids": D_num_s,
    "K-Modes": D_cat_s,
    "K-Prototypes": D_mixed_s,
}

evaluation_rows = []
for name, labels in labels_map.items():
    lab_s = np.asarray(labels)[sample_idx]
    sil = (
        silhouette_score(distance_map[name], lab_s, metric="precomputed")
        if len(np.unique(lab_s)) > 1 else np.nan
    )
    row = {
        "Metode": name,
        "Silhouette": sil,
        "Davies-Bouldin": np.nan,
        "Calinski-Harabasz": np.nan,
    }
    if name in ["K-Means", "K-Medoids"]:
        row["Davies-Bouldin"] = davies_bouldin_score(Xn, labels)
        row["Calinski-Harabasz"] = calinski_harabasz_score(Xn, labels)
    evaluation_rows.append(row)
evaluation = pd.DataFrame(evaluation_rows)
st.dataframe(evaluation.round(4))
st.caption(
    f"Silhouette dihitung pada sampel {sample_n:,} baris. Davies-Bouldin dan "
    "Calinski-Harabasz hanya untuk metode berbasis data numerik."
)

st.subheader("6. Visualisasi Cluster dengan PCA")
X_pca = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Xn)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (name, column) in zip(axes.flatten(), cluster_cols.items()):
    sns.scatterplot(
        x=X_pca[:, 0], y=X_pca[:, 1],
        hue=df_result[column], palette="Set2",
        ax=ax, s=20, legend="brief",
    )
    ax.set_title(name)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("7. Analisis Churn pada Setiap Cluster")
for name, column in cluster_cols.items():
    st.markdown(f"**{name}**")
    churn_table = pd.crosstab(df_result[column], df_result["Churn"], normalize="index") * 100
    st.dataframe(churn_table.round(2))
    fig, ax = plt.subplots(figsize=(8, 4))
    churn_table.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title(f"Proporsi Churn - {name}")
    ax.set_ylabel("Persentase (%)")
    ax.set_xlabel("Cluster")
    ax.legend(title="Churn")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.subheader("8. Unduh Hasil")
csv = df_result.to_csv(index=False).encode("utf-8")
st.download_button(
    "Unduh hasil clustering (CSV)",
    data=csv,
    file_name="hasil_clustering_telco.csv",
    mime="text/csv",
)
st.success("Analisis selesai.")
