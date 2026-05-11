from sklearn.cluster import DBSCAN
import hdbscan
from tslearn.metrics import dtw_path
from tslearn.utils import to_time_series_dataset
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from scipy.spatial.distance import pdist, squareform
from tqdm import tqdm  # untuk progress bar
import warnings
warnings.filterwarnings('ignore')

# =====================================
# DTW DISTANCE MATRIX FUNCTION
# =====================================
@st.cache_data
def compute_dtw_distance_matrix(ts_data):
    """
    Menghitung distance matrix menggunakan DTW
    """
    n_samples = ts_data.shape[0]
    distance_matrix = np.zeros((n_samples, n_samples))
    
    with st.spinner('Computing DTW distance matrix...'):
        for i in tqdm(range(n_samples), desc="DTW Distance Matrix"):
            for j in range(i+1, n_samples):
                # Hitung DTW distance antara dua time series
                dtw_dist = dtw_path(ts_data[i], ts_data[j])[1] / len(ts_data[i])
                distance_matrix[i, j] = dtw_dist
                distance_matrix[j, i] = dtw_dist
    
    return distance_matrix

# =====================================
# DBSCAN-DTW CLUSTERING
# =====================================
def dbscan_dtw_clustering(ts_data, eps=0.5, min_samples=2, metric='precomputed'):
    """
    DBSCAN clustering dengan DTW distance matrix
    """
    # Hitung distance matrix
    distance_matrix = compute_dtw_distance_matrix(ts_data)
    
    # DBSCAN dengan precomputed distance
    dbscan = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric='precomputed'
    )
    
    labels = dbscan.fit_predict(distance_matrix)
    
    return labels, distance_matrix

# =====================================
# PARAMETER TUNING UNTUK DBSCAN
# =====================================
def find_best_dbscan_params(distance_matrix, min_samples_range=[2,3,4,5], eps_range=None):
    """
    Mencari parameter terbaik untuk DBSCAN menggunakan Silhouette Score
    """
    if eps_range is None:
        # Estimasi eps dari distance matrix
        max_dist = np.max(distance_matrix)
        eps_range = np.linspace(0.1, max_dist/2, 10)
    
    best_score = -1
    best_params = {}
    results = []
    
    for eps in eps_range:
        for min_samples in min_samples_range:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
            labels = dbscan.fit_predict(distance_matrix)
            
            # Hitung jumlah cluster (exclude noise -1)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            
            if n_clusters >= 2:
                # Filter non-noise samples untuk silhouette score
                mask = labels != -1
                if np.sum(mask) >= 2 and len(set(labels[mask])) >= 2:
                    score = silhouette_score(
                        distance_matrix[mask][:, mask], 
                        labels[mask], 
                        metric='precomputed'
                    )
                    
                    results.append({
                        'eps': eps,
                        'min_samples': min_samples,
                        'n_clusters': n_clusters,
                        'n_noise': np.sum(labels == -1),
                        'silhouette_score': score
                    })
                    
                    if score > best_score:
                        best_score = score
                        best_params = {'eps': eps, 'min_samples': min_samples}
    
    return best_params, results

# =====================================
# HDBSCAN-DTW CLUSTERING
# =====================================
def hdbscan_dtw_clustering(ts_data, min_cluster_size=3, min_samples=None, 
                           metric='precomputed', cluster_selection_epsilon=0.0):
    """
    HDBSCAN clustering dengan DTW distance matrix
    """
    # Hitung distance matrix
    distance_matrix = compute_dtw_distance_matrix(ts_data)
    
    # HDBSCAN dengan precomputed distance
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='precomputed',
        cluster_selection_epsilon=cluster_selection_epsilon,
        prediction_data=True
    )
    
    labels = clusterer.fit_predict(distance_matrix)
    
    # Dapatkan juga cluster probabilities
    probabilities = clusterer.probabilities_
    
    return labels, probabilities, distance_matrix, clusterer

# =====================================
# PARAMETER TUNING UNTUK HDBSCAN
# =====================================
def find_best_hdbscan_params(distance_matrix, min_cluster_size_range=[2,3,4,5,6]):
    """
    Mencari parameter terbaik untuk HDBSCAN
    """
    best_score = -1
    best_params = {}
    results = []
    
    for min_cluster_size in min_cluster_size_range:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_cluster_size//2,
            metric='precomputed'
        )
        
        labels = clusterer.fit_predict(distance_matrix)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        
        if n_clusters >= 2:
            mask = labels != -1
            if np.sum(mask) >= 2 and len(set(labels[mask])) >= 2:
                score = silhouette_score(
                    distance_matrix[mask][:, mask], 
                    labels[mask], 
                    metric='precomputed'
                )
                
                results.append({
                    'min_cluster_size': min_cluster_size,
                    'n_clusters': n_clusters,
                    'n_noise': np.sum(labels == -1),
                    'silhouette_score': score
                })
                
                if score > best_score:
                    best_score = score
                    best_params = {'min_cluster_size': min_cluster_size}
    
    return best_params, results

# =====================================
# COMPARISON UI (Tambahkan ke sidebar)
# =====================================
st.sidebar.title("🔬 Clustering Method Comparison")

clustering_method = st.sidebar.selectbox(
    "Choose Clustering Method",
    ["TimeSeriesKMeans (DTW)", "DBSCAN-DTW", "HDBSCAN-DTW", "Compare All"]
)

# Parameter untuk DBSCAN
if clustering_method in ["DBSCAN-DTW", "Compare All"]:
    st.sidebar.subheader("DBSCAN Parameters")
    dbscan_eps = st.sidebar.slider("DBSCAN eps (radius)", 0.1, 2.0, 0.5, 0.05)
    dbscan_min_samples = st.sidebar.slider("DBSCAN min_samples", 2, 10, 2)

# Parameter untuk HDBSCAN
if clustering_method in ["HDBSCAN-DTW", "Compare All"]:
    st.sidebar.subheader("HDBSCAN Parameters")
    hdbscan_min_cluster = st.sidebar.slider("HDBSCAN min_cluster_size", 2, 10, 3)
    hdbscan_min_samples = st.sidebar.slider("HDBSCAN min_samples", 1, 10, None)

# Auto-tune option
auto_tune = st.sidebar.checkbox("Auto-tune parameters (slower)", value=False)

# =====================================
# CLUSTERING COMPARISON
# =====================================
st.header("🧠 Clustering Comparison: DBSCAN-DTW vs HDBSCAN-DTW")

# Siapkan data (sama seperti sebelumnya)
pivot_df = df.pivot_table(
    index='LastUpdated',
    columns='SystemCodeNumber',
    values='OccupancyRate'
)

pivot_df = pivot_df.ffill().bfill()
data = pivot_df.T.values

scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)
ts_data = to_time_series_dataset(data_scaled)

# Method selection
if clustering_method == "TimeSeriesKMeans (DTW)":
    # Original method
    model = TimeSeriesKMeans(
        n_clusters=n_clusters,
        metric='dtw',
        random_state=42
    )
    labels = model.fit_predict(ts_data)
    
elif clustering_method == "DBSCAN-DTW":
    if auto_tune:
        # Hitung distance matrix untuk auto-tune
        dist_matrix = compute_dtw_distance_matrix(ts_data)
        best_params, tuning_results = find_best_dbscan_params(dist_matrix)
        labels, dist_matrix = dbscan_dtw_clustering(
            ts_data, 
            eps=best_params['eps'], 
            min_samples=best_params['min_samples']
        )
        st.info(f"Best DBSCAN params: eps={best_params['eps']:.3f}, min_samples={best_params['min_samples']}")
    else:
        labels, dist_matrix = dbscan_dtw_clustering(
            ts_data, 
            eps=dbscan_eps, 
            min_samples=dbscan_min_samples
        )
        
elif clustering_method == "HDBSCAN-DTW":
    if auto_tune:
        dist_matrix = compute_dtw_distance_matrix(ts_data)
        best_params, tuning_results = find_best_hdbscan_params(dist_matrix)
        labels, probs, dist_matrix, clusterer = hdbscan_dtw_clustering(
            ts_data,
            min_cluster_size=best_params['min_cluster_size'],
            min_samples=best_params['min_cluster_size']//2
        )
        st.info(f"Best HDBSCAN params: min_cluster_size={best_params['min_cluster_size']}")
    else:
        labels, probs, dist_matrix, clusterer = hdbscan_dtw_clustering(
            ts_data,
            min_cluster_size=hdbscan_min_cluster,
            min_samples=hdbscan_min_samples
        )
        
else:  # Compare All
    st.subheader("📊 Method Comparison Results")
    
    # 1. KMeans
    kmeans_model = TimeSeriesKMeans(
        n_clusters=n_clusters,
        metric='dtw',
        random_state=42
    )
    kmeans_labels = kmeans_model.fit_predict(ts_data)
    
    # 2. DBSCAN
    dbscan_labels, _ = dbscan_dtw_clustering(ts_data, eps=dbscan_eps, min_samples=dbscan_min_samples)
    
    # 3. HDBSCAN
    hdbscan_labels, hdbscan_probs, _, _ = hdbscan_dtw_clustering(
        ts_data, 
        min_cluster_size=hdbscan_min_cluster,
        min_samples=hdbscan_min_samples
    )
    
    # Comparison Table
    comparison_data = {
        'Method': ['TimeSeriesKMeans', 'DBSCAN-DTW', 'HDBSCAN-DTW'],
        'N_Clusters': [
            len(set(kmeans_labels)) - (1 if -1 in kmeans_labels else 0),
            len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0),
            len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
        ],
        'N_Noise': [
            np.sum(kmeans_labels == -1) if -1 in kmeans_labels else 0,
            np.sum(dbscan_labels == -1) if -1 in dbscan_labels else 0,
            np.sum(hdbscan_labels == -1) if -1 in hdbscan_labels else 0
        ]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.table(comparison_df)
    
    # Visual comparison
    col1, col2, col3 = st.columns(3)
    
    # PCA untuk visualisasi
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(data_scaled)
    
    with col1:
        fig1 = px.scatter(
            x=pca_result[:, 0], 
            y=pca_result[:, 1],
            color=kmeans_labels.astype(str),
            title="TimeSeriesKMeans",
            template='plotly_white'
        )
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        fig2 = px.scatter(
            x=pca_result[:, 0], 
            y=pca_result[:, 1],
            color=dbscan_labels.astype(str),
            title="DBSCAN-DTW",
            template='plotly_white'
        )
        st.plotly_chart(fig2, use_container_width=True)
    
    with col3:
        fig3 = px.scatter(
            x=pca_result[:, 0], 
            y=pca_result[:, 1],
            color=hdbscan_labels.astype(str),
            title="HDBSCAN-DTW",
            template='plotly_white'
        )
        st.plotly_chart(fig3, use_container_width=True)
    
    st.stop()  # Stop here for compare mode

# =====================================
# METRICS COMPARISON FUNCTION
# =====================================
def compare_clustering_metrics(ts_data, labels_list, method_names):
    """
    Membandingkan berbagai metrics untuk setiap metode clustering
    """
    results = []
    
    for labels, method_name in zip(labels_list, method_names):
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = np.sum(labels == -1) if -1 in labels else 0
        
        metrics = {
            'Method': method_name,
            'N_Clusters': n_clusters,
            'N_Noise': n_noise,
            'Noise_Pct': f"{n_noise/len(labels)*100:.1f}%"
        }
        
        # Silhouette score (hanya untuk non-noise)
        if n_clusters >= 2:
            mask = labels != -1
            if np.sum(mask) >= 2:
                # Hitung distance matrix untuk non-noise
                ts_non_noise = ts_data[mask]
                dist_matrix_non_noise = squareform(pdist(ts_non_noise.reshape(ts_non_noise.shape[0], -1)))
                score = silhouette_score(dist_matrix_non_noise, labels[mask], metric='precomputed')
                metrics['Silhouette_Score'] = round(score, 4)
            else:
                metrics['Silhouette_Score'] = 'N/A'
        else:
            metrics['Silhouette_Score'] = 'N/A'
        
        results.append(metrics)
    
    return pd.DataFrame(results)

