import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn_extra.cluster import KMedoids
from kmodes.kmodes import KModes
from kmodes.kprototypes import KPrototypes
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score,
    calinski_harabasz_score, pairwise_distances
)
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Analisis Clustering Telco Customer Churn",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Analisis Clustering Telco Customer Churn")
st.write(
    "Aplikasi ini mengimplementasikan K-Means, K-Medoids, K-Modes, "
    "dan K-Prototypes untuk mengelompokkan pelanggan Telco."
)

st.sidebar.header("Pengaturan Analisis")
uploaded_file = st.sidebar.file_uploader(
    "Unggah dataset CSV",
    type=["csv"],
    help="Gunakan dataset WA_Fn-UseC_-Telco-Customer-Churn.csv"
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
    "MonthlyCharges", "TotalCharges", "Churn"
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
st.dataframe(df.head(10), use_container_width=True)
with st.expander("Informasi tipe data dan missing values"):
    info_df = pd.DataFrame({
        "Tipe Data": df.dtypes.astype(str),
        "Missing Values": df.isna().sum(),
        "Persentase Missing (%)": (df.isna().mean() * 100).round(2)
    })
    st.dataframe(info_df, use_container_width=True)

st.subheader("2. Preprocessing")
duplicate_count = int(df.duplicated().sum())
df = df.drop_duplicates().copy()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
missing_total = int(df["TotalCharges"].isna().sum())
median_total = df["TotalCharges"].median()
df["TotalCharges"] = df["TotalCharges"].fillna(median_total)

st.write(f"- Baris duplikat yang dihapus: **{duplicate_count}**")
st.write(f"- Missing pada `TotalCharges` setelah konversi numerik: **{missing_total}**")
st.write(f"- Missing `TotalCharges` diisi dengan median: **{median_total:.2f}**")

# customerID tidak dipakai dalam clustering. Churn disimpan sebagai target evaluasi.
df_cluster = df.drop(columns=["customerID"]).copy()
target = df_cluster["Churn"].copy()

numerical_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
categorical_cols = [
    col for col in df_cluster.columns
    if col not in numerical_cols and col != "Churn"
]

X_num = df_cluster[numerical_cols].copy()
scaler = StandardScaler()
X_num_scaled = pd.DataFrame(
    scaler.fit_transform(X_num),
    columns=numerical_cols,
    index=df_cluster.index
)
X_cat = df_cluster[categorical_cols].fillna("Missing").astype(str)

with st.expander("Lihat data numerik dan kategorik setelah preprocessing"):
    st.markdown("**Data numerik terstandardisasi**")
    st.dataframe(X_num_scaled.head(), use_container_width=True)
    st.markdown("**Data kategorik**")
    st.dataframe(X_cat.head(), use_container_width=True)

st.sidebar.subheader("Parameter Clustering")
optimal_k = st.sidebar.slider("Jumlah cluster (k)", min_value=2, max_value=10, value=3)
run_analysis = st.sidebar.button("Jalankan Analisis", type="primary")

if not run_analysis:
    st.warning("Atur jumlah cluster pada sidebar, lalu klik **Jalankan Analisis**.")
    st.stop()

if len(df_cluster) <= optimal_k:
    st.error("Jumlah baris data harus lebih besar daripada jumlah cluster.")
    st.stop()

with st.spinner("Menjalankan empat metode clustering. Proses dapat memerlukan waktu..."):
    # Elbow dan silhouette K-Means
    k_values = list(range(2, min(11, len(df_cluster))))
    inertia, km_silhouette = [], []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_num_scaled)
        inertia.append(model.inertia_)
        km_silhouette.append(silhouette_score(X_num_scaled, labels))

    # K-Modes: cost dihitung pada data kategorik.
    kmodes_costs, kmodes_silhouette = [], []
    # Perhitungan silhouette kategorik dibatasi pada sampel agar penggunaan memori terkendali.
    sample_n = min(1500, len(X_cat))
    X_cat_sample = X_cat.sample(n=sample_n, random_state=42) if sample_n < len(X_cat) else X_cat
    D_cat_sample = pairwise_distances(
        X_cat_sample.to_numpy(),
        metric=lambda a, b: np.sum(a != b)
    )
    for k in k_values:
        model = KModes(n_clusters=k, init="Huang", n_init=5, random_state=42)
        labels_all = model.fit_predict(X_cat)
        kmodes_costs.append(model.cost_)
        if sample_n < len(X_cat):
            # Fit model sampel tersendiri agar label sesuai dengan matriks jarak sampel.
            sample_model = KModes(n_clusters=k, init="Huang", n_init=3, random_state=42)
            sample_labels = sample_model.fit_predict(X_cat_sample)
            score_labels = sample_labels
        else:
            score_labels = labels_all
        kmodes_silhouette.append(
            silhouette_score(D_cat_sample, score_labels, metric="precomputed")
        )

    # Model final
    kmeans = KMeans(n_clusters=optimal_k, init="k-means++", n_init=10, random_state=42)
    labels_kmeans = kmeans.fit_predict(X_num_scaled)

    kmedoids = KMedoids(
        n_clusters=optimal_k, metric="euclidean", method="pam",
        init="k-medoids++", random_state=42
    )
    labels_kmedoids = kmedoids.fit_predict(X_num_scaled)

    kmodes = KModes(
        n_clusters=optimal_k, init="Huang", n_init=5, random_state=42
    )
    labels_kmodes = kmodes.fit_predict(X_cat)

    X_mixed = pd.concat(
        [X_num_scaled.reset_index(drop=True), X_cat.reset_index(drop=True)],
        axis=1
    )
    categorical_indices = list(range(len(numerical_cols), len(numerical_cols) + len(categorical_cols)))
    kprototypes = KPrototypes(
        n_clusters=optimal_k, init="Cao", n_init=5,
        random_state=42, verbose=0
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
    if sample_n < len(X_cat):
        st.caption(f"Silhouette K-Modes dihitung menggunakan sampel {sample_n:,} baris untuk menghemat memori.")

st.subheader(f"4. Hasil Clustering (k = {optimal_k})")
cluster_cols = {
    "K-Means": "Cluster_KMeans",
    "K-Medoids": "Cluster_KMedoids",
    "K-Modes": "Cluster_KModes",
    "K-Prototypes": "Cluster_KPrototypes"
}
cols = st.columns(4)
for col, (name, column) in zip(cols, cluster_cols.items()):
    counts = df_result[column].value_counts().sort_index()
    col.metric(name, f"{len(counts)} cluster")
    st.write("") if False else None
    with col:
        st.dataframe(counts.rename("Jumlah Pelanggan"), use_container_width=True)

st.subheader("5. Evaluasi Model")
# Matriks jarak digunakan untuk silhouette kategorik dan campuran.
D_num = pairwise_distances(X_num_scaled, metric="euclidean")
D_cat = pairwise_distances(X_cat.to_numpy(), metric=lambda a, b: np.sum(a != b))
D_mixed = D_num + kprototypes.gamma * D_cat

evaluation_rows = []
labels_map = {
    "K-Means": labels_kmeans,
    "K-Medoids": labels_kmedoids,
    "K-Modes": labels_kmodes,
    "K-Prototypes": labels_kprototypes
}
distance_map = {
    "K-Means": D_num,
    "K-Medoids": D_num,
    "K-Modes": D_cat,
    "K-Prototypes": D_mixed
}
for name, labels in labels_map.items():
    row = {
        "Metode": name,
        "Silhouette": silhouette_score(distance_map[name], labels, metric="precomputed"),
        "Davies-Bouldin": np.nan,
        "Calinski-Harabasz": np.nan
    }
    if name in ["K-Means", "K-Medoids"]:
        row["Davies-Bouldin"] = davies_bouldin_score(X_num_scaled, labels)
        row["Calinski-Harabasz"] = calinski_harabasz_score(X_num_scaled, labels)
    evaluation_rows.append(row)
evaluation = pd.DataFrame(evaluation_rows)
st.dataframe(evaluation.round(4), use_container_width=True)
st.caption("Davies-Bouldin dan Calinski-Harabasz ditampilkan untuk metode berbasis data numerik, mengikuti pendekatan notebook.")

st.subheader("6. Visualisasi Cluster dengan PCA")
X_pca = PCA(n_components=2).fit_transform(X_num_scaled)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (name, column) in zip(axes.flatten(), cluster_cols.items()):
    sns.scatterplot(
        x=X_pca[:, 0], y=X_pca[:, 1],
        hue=df_result[column], palette="Set2",
        ax=ax, s=20, legend="brief"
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
    churn_table = pd.crosstab(
        df_result[column], df_result["Churn"], normalize="index"
    ) * 100
    st.dataframe(churn_table.round(2), use_container_width=True)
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
    mime="text/csv"
)
st.success("Analisis selesai.")
