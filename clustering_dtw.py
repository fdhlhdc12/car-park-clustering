# =====================================
# IMPORT LIBRARIES (Urutan yang Benar)
# =====================================

# Standard library
import warnings
warnings.filterwarnings('ignore')

# Data manipulation
import pandas as pd
import numpy as np

# Visualization - STREAMLIT HARUS PALING AWAL untuk decorator
import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt

# Time series clustering
from tslearn.clustering import TimeSeriesKMeans
from tslearn.utils import to_time_series_dataset
from tslearn.metrics import dtw_path
from tslearn.preprocessing import TimeSeriesScalerMinMax

# Machine learning
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.cluster import DBSCAN

# HDBSCAN
import hdbscan

# Utilities
from tqdm import tqdm
from datetime import datetime

# =====================================
# STREAMLIT PAGE CONFIG
# =====================================
st.set_page_config(
    page_title="Advanced DTW Clustering",
    page_icon="🚗",
    layout="wide"
)

# =====================================
# CUSTOM CSS
# =====================================
st.markdown(
    """
    <style>
    .main {
        background-color: #f4f9ff;
    }
    
    h1, h2, h3 {
        color: #1e3a5f;
    }
    
    .stMetric {
        background-color: #dcefff;
        padding: 15px;
        border-radius: 12px;
    }
    
    div[data-testid="stDataFrame"] {
        background-color: white;
        border-radius: 10px;
        padding: 10px;
    }
    
    section[data-testid="stSidebar"] {
        background-color: #dcefff;
    }
    
    .cluster-card {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# =====================================
# FUNCTIONS
# =====================================

@st.cache_data
def load_data():
    """Load dataset"""
    try:
        df = pd.read_csv("dataset.csv")
        return df
    except FileNotFoundError:
        st.error("File dataset.csv tidak ditemukan!")
        return None

@st.cache_data
def preprocess_data(df):
    """Preprocessing data"""
    df['LastUpdated'] = pd.to_datetime(df['LastUpdated'])
    df['OccupancyRate'] = (df['Occupancy'] / df['Capacity']) * 100
    return df

@st.cache_data
def prepare_timeseries(df, selected_date=None):
    """Prepare time series data for clustering"""
    # Pivot table
    pivot_df = df.pivot_table(
        index='LastUpdated',
        columns='SystemCodeNumber',
        values='OccupancyRate'
    )
    
    # Fill missing values
    pivot_df = pivot_df.ffill().bfill()
    
    # Filter data (opsional: pilih bulan tertentu)
    if selected_date:
        pivot_df = pivot_df[pivot_df.index.month == selected_date]
    
    # Scaling per time series
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(pivot_df.T.values)
    
    return pivot_df, data_scaled, scaler

@st.cache_data
def compute_dtw_distance_matrix(ts_data):
    """Compute DTW distance matrix"""
    n_samples = ts_data.shape[0]
    distance_matrix = np.zeros((n_samples, n_samples))
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i in range(n_samples):
        status_text.text(f"Computing DTW distances... ({i+1}/{n_samples})")
        for j in range(i+1, n_samples):
            # Hitung DTW distance
            path, dist = dtw_path(ts_data[i], ts_data[j])
            distance_matrix[i, j] = dist / len(ts_data[i])
            distance_matrix[j, i] = distance_matrix[i, j]
        progress_bar.progress((i + 1) / n_samples)
    
    progress_bar.empty()
    status_text.empty()
    
    return distance_matrix

def kmeans_dtw_clustering(ts_data, n_clusters):
    """TimeSeriesKMeans dengan DTW"""
    model = TimeSeriesKMeans(
        n_clusters=n_clusters,
        metric="dtw",
        random_state=42,
        verbose=False
    )
    labels = model.fit_predict(ts_data)
    return labels, model

def dbscan_dtw_clustering(ts_data, eps, min_samples):
    """DBSCAN dengan DTW distance"""
    distance_matrix = compute_dtw_distance_matrix(ts_data)
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
    labels = dbscan.fit_predict(distance_matrix)
    return labels, distance_matrix

def hdbscan_dtw_clustering(ts_data, min_cluster_size, min_samples):
    """HDBSCAN dengan DTW distance"""
    distance_matrix = compute_dtw_distance_matrix(ts_data)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric='precomputed',
        prediction_data=True
    )
    labels = clusterer.fit_predict(distance_matrix)
    probabilities = clusterer.probabilities_
    return labels, probabilities, distance_matrix

def plot_cluster_profiles(pivot_df, labels):
    """Plot cluster profiles (average occupancy)"""
    cluster_profiles = {}
    
    for cluster_id in sorted(set(labels)):
        if cluster_id == -1:
            continue
        cluster_parks = pivot_df.columns[labels == cluster_id]
        cluster_profile = pivot_df[cluster_parks].mean(axis=1)
        cluster_profiles[cluster_id] = cluster_profile
    
    fig, ax = plt.subplots(figsize=(12, 6))
    for cluster_id, profile in cluster_profiles.items():
        ax.plot(profile.index, profile.values, label=f'Cluster {cluster_id}', linewidth=2)
    
    ax.set_xlabel('Time')
    ax.set_ylabel('Occupancy Rate (%)')
    ax.set_title('Average Occupancy Pattern by Cluster')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

# =====================================
# MAIN APP
# =====================================

def main():
    st.title("🚗 Advanced Time Series Clustering with DTW")
    
    st.markdown("""
    Dashboard analisis clustering time series menggunakan:
    - **Dynamic Time Warping (DTW)** - Mengukur kemiripan pola waktu
    - **TimeSeriesKMeans** - Clustering berbasis K-Means
    - **DBSCAN-DTW** - Density-based clustering
    - **HDBSCAN-DTW** - Hierarchical density-based clustering
    - **PCA Visualization** - Visualisasi 2D
    - **Silhouette Score** - Evaluasi clustering
    """)
    
    # =====================================
    # LOAD DATA
    # =====================================
    df = load_data()
    
    if df is None:
        st.stop()
    
    # =====================================
    # PREPROCESSING
    # =====================================
    df = preprocess_data(df)
    
    # =====================================
    # SIDEBAR
    # =====================================
    st.sidebar.title("⚙️ Configuration")
    
    # Method selection
    clustering_method = st.sidebar.selectbox(
        "Choose Clustering Method",
        ["TimeSeriesKMeans (DTW)", "DBSCAN-DTW", "HDBSCAN-DTW", "Compare All Methods"]
    )
    
    # Date filter
    available_months = df['LastUpdated'].dt.month.unique()
    selected_month = st.sidebar.selectbox(
        "Filter by Month (Optional)",
        options=['All'] + list(available_months),
        format_func=lambda x: 'All Months' if x == 'All' else f"Month {x}"
    )
    
    # Parameters based on method
    if clustering_method == "TimeSeriesKMeans (DTW)":
        n_clusters = st.sidebar.slider("Number of Clusters", 2, 8, 3)
    
    elif clustering_method == "DBSCAN-DTW":
        eps = st.sidebar.slider("Eps (radius)", 0.1, 2.0, 0.5, 0.05)
        min_samples = st.sidebar.slider("Min Samples", 2, 10, 2)
    
    elif clustering_method == "HDBSCAN-DTW":
        min_cluster_size = st.sidebar.slider("Min Cluster Size", 2, 10, 3)
        min_samples_hdb = st.sidebar.slider("Min Samples", 1, 10, 2)
    
    # Auto-tune option
    auto_tune = st.sidebar.checkbox("Auto-tune parameters (slower)", value=False)
    
    # Visualization options
    st.sidebar.subheader("Visualization Options")
    show_distance_matrix = st.sidebar.checkbox("Show Distance Matrix", value=False)
    show_cluster_profiles = st.sidebar.checkbox("Show Cluster Profiles", value=True)
    
    # =====================================
    # DATASET OVERVIEW
    # =====================================
    st.header("📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", df.shape[0])
    
    with col2:
        st.metric("Total Parking Lots", df['SystemCodeNumber'].nunique())
    
    with col3:
        st.metric("Date Range", f"{df['LastUpdated'].min().date()} to {df['LastUpdated'].max().date()}")
    
    with col4:
        st.metric("Avg Occupancy Rate", f"{df['OccupancyRate'].mean():.1f}%")
    
    # Show sample data
    with st.expander("View Sample Data"):
        st.dataframe(df.head(10))
    
    # =====================================
    # SELECT PARKING FOR VISUALIZATION
    # =====================================
    st.header("📈 Individual Parking Visualization")
    
    selected_parking = st.selectbox(
        "Select Parking Area to View",
        df['SystemCodeNumber'].unique()
    )
    
    filtered_df = df[df['SystemCodeNumber'] == selected_parking]
    
    fig_ts = px.line(
        filtered_df,
        x='LastUpdated',
        y='OccupancyRate',
        title=f'Occupancy Rate - {selected_parking}',
        template='plotly_white',
        labels={'OccupancyRate': 'Occupancy Rate (%)', 'LastUpdated': 'Date'}
    )
    fig_ts.update_traces(line_color='#5DADE2', line_width=2)
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(fig_ts, use_container_width=True)
    with col2:
        st.metric("Average Occupancy", f"{filtered_df['OccupancyRate'].mean():.1f}%")
        st.metric("Max Occupancy", f"{filtered_df['OccupancyRate'].max():.1f}%")
        st.metric("Min Occupancy", f"{filtered_df['OccupancyRate'].min():.1f}%")
    
    # =====================================
    # PREPARE TIME SERIES FOR CLUSTERING
    # =====================================
    st.header("🧠 Time Series Clustering")
    
    with st.spinner("Preparing time series data..."):
        month_val = None if selected_month == 'All' else selected_month
        pivot_df, data_scaled, scaler = prepare_timeseries(df, month_val)
        
        # Convert to time series dataset
        ts_data = to_time_series_dataset(data_scaled)
    
    st.info(f"📊 Clustering {len(pivot_df.columns)} parking lots with {len(pivot_df)} time points each")
    
    # =====================================
    # PERFORM CLUSTERING
    # =====================================
    
    if clustering_method == "TimeSeriesKMeans (DTW)":
        with st.spinner(f"Performing TimeSeriesKMeans with {n_clusters} clusters..."):
            labels, model = kmeans_dtw_clustering(ts_data, n_clusters)
            distance_matrix = None
            
        # Evaluasi
        n_clusters_found = len(set(labels))
        if n_clusters_found >= 2:
            score = silhouette_score(data_scaled, labels)
            st.metric("Silhouette Score", f"{score:.4f}")
        else:
            st.warning("Only 1 cluster found. Try different number of clusters.")
    
    elif clustering_method == "DBSCAN-DTW":
        if auto_tune:
            st.info("Auto-tuning disabled for DBSCAN. Using manual parameters.")
        
        with st.spinner(f"Performing DBSCAN-DTW with eps={eps}, min_samples={min_samples}..."):
            labels, distance_matrix = dbscan_dtw_clustering(ts_data, eps, min_samples)
        
        n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = np.sum(labels == -1)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Clusters Found", n_clusters_found)
        with col2:
            st.metric("Noise Points", n_noise)
        with col3:
            if n_clusters_found >= 2:
                mask = labels != -1
                if np.sum(mask) >= 2:
                    score = silhouette_score(data_scaled[mask], labels[mask])
                    st.metric("Silhouette Score", f"{score:.4f}")
    
    elif clustering_method == "HDBSCAN-DTW":
        with st.spinner(f"Performing HDBSCAN-DTW with min_cluster_size={min_cluster_size}..."):
            labels, probabilities, distance_matrix = hdbscan_dtw_clustering(
                ts_data, min_cluster_size, min_samples_hdb
            )
        
        n_clusters_found = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = np.sum(labels == -1)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Clusters Found", n_clusters_found)
        with col2:
            st.metric("Noise Points", n_noise)
        with col3:
            if n_clusters_found >= 2:
                mask = labels != -1
                if np.sum(mask) >= 2:
                    score = silhouette_score(data_scaled[mask], labels[mask])
                    st.metric("Silhouette Score", f"{score:.4f}")
    
    else:  # Compare All Methods
        st.subheader("📊 Method Comparison")
        
        with st.spinner("Running all clustering methods..."):
            # KMeans
            kmeans_labels, _ = kmeans_dtw_clustering(ts_data, 3)
            
            # DBSCAN
            dbscan_labels, _ = dbscan_dtw_clustering(ts_data, eps=0.5, min_samples=2)
            
            # HDBSCAN
            hdbscan_labels, _, _ = hdbscan_dtw_clustering(ts_data, min_cluster_size=3, min_samples=2)
            
            # Comparison DataFrame
            comparison = pd.DataFrame({
                'Method': ['TimeSeriesKMeans', 'DBSCAN-DTW', 'HDBSCAN-DTW'],
                'Clusters': [
                    len(set(kmeans_labels)),
                    len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0),
                    len(set(hdbscan_labels)) - (1 if -1 in hdbscan_labels else 0)
                ],
                'Noise': [
                    0,
                    np.sum(dbscan_labels == -1),
                    np.sum(hdbscan_labels == -1)
                ]
            })
            
            st.dataframe(comparison, use_container_width=True)
            
            # Visual comparison with PCA
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(data_scaled)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                fig1 = px.scatter(
                    x=pca_result[:, 0], y=pca_result[:, 1],
                    color=kmeans_labels.astype(str),
                    title="TimeSeriesKMeans",
                    template='plotly_white'
                )
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                fig2 = px.scatter(
                    x=pca_result[:, 0], y=pca_result[:, 1],
                    color=dbscan_labels.astype(str),
                    title="DBSCAN-DTW",
                    template='plotly_white'
                )
                st.plotly_chart(fig2, use_container_width=True)
            
            with col3:
                fig3 = px.scatter(
                    x=pca_result[:, 0], y=pca_result[:, 1],
                    color=hdbscan_labels.astype(str),
                    title="HDBSCAN-DTW",
                    template='plotly_white'
                )
                st.plotly_chart(fig3, use_container_width=True)
            
            st.stop()
    
    # =====================================
    # CLUSTER RESULTS
    # =====================================
    
    # Create results dataframe
    cluster_result = pd.DataFrame({
        'ParkingLot': pivot_df.columns,
        'Cluster': labels
    })
    
    # Add probability if HDBSCAN
    if clustering_method == "HDBSCAN-DTW" and 'probabilities' in dir():
        cluster_result['Probability'] = probabilities
    
    st.subheader("📋 Cluster Assignment Results")
    st.dataframe(cluster_result, use_container_width=True)
    
    # Cluster distribution
    st.subheader("📊 Cluster Distribution")
    
    cluster_counts = cluster_result[cluster_result['Cluster'] != -1]['Cluster'].value_counts().sort_index()
    
    fig_bar = px.bar(
        x=cluster_counts.index.astype(str),
        y=cluster_counts.values,
        labels={'x': 'Cluster', 'y': 'Number of Parking Lots'},
        title='Distribution of Clusters',
        template='plotly_white',
        color=cluster_counts.index.astype(str),
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    st.plotly_chart(fig_bar, use_container_width=True)
    
    # Show which parking lots in each cluster
    with st.expander("View Parking Lots by Cluster"):
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                st.markdown(f"### 🚫 Noise/Outlier ({len(cluster_result[cluster_result['Cluster'] == cluster_id])} lots)")
            else:
                st.markdown(f"### 🔷 Cluster {cluster_id} ({len(cluster_result[cluster_result['Cluster'] == cluster_id])} lots)")
            
            parks = cluster_result[cluster_result['Cluster'] == cluster_id]['ParkingLot'].tolist()
            st.write(", ".join(parks))
    
    # =====================================
    # PCA VISUALIZATION
    # =====================================
    st.header("🌌 PCA Cluster Visualization")
    
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(data_scaled)
    
    pca_df = pd.DataFrame({
        'PCA1': pca_result[:, 0],
        'PCA2': pca_result[:, 1],
        'Cluster': labels.astype(str),
        'ParkingLot': pivot_df.columns
    })
    
    # Replace -1 with 'Noise' for better display
    pca_df['Cluster'] = pca_df['Cluster'].replace('-1', 'Noise')
    
    fig_cluster = px.scatter(
        pca_df,
        x='PCA1',
        y='PCA2',
        color='Cluster',
        hover_name='ParkingLot',
        title=f'DTW Time Series Clustering - {clustering_method}',
        template='plotly_white',
        color_discrete_sequence=px.colors.qualitative.Set1
    )
    
    fig_cluster.update_traces(marker=dict(size=12, opacity=0.7))
    st.plotly_chart(fig_cluster, use_container_width=True)
    
    # =====================================
    # CLUSTER PROFILES
    # =====================================
    if show_cluster_profiles and len(set(labels) - {-1}) > 0:
        st.header("📈 Cluster Profiles (Average Patterns)")
        
        fig_profiles = plot_cluster_profiles(pivot_df, labels)
        st.pyplot(fig_profiles)
        
        # Explain each cluster
        st.subheader("📝 Cluster Interpretation")
        
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue
            
            cluster_parks = pivot_df.columns[labels == cluster_id]
            cluster_avg = pivot_df[cluster_parks].mean(axis=1)
            
            # Calculate average by day of week if hourly data
            if hasattr(cluster_avg.index, 'dayofweek'):
                avg_by_day = cluster_avg.groupby(cluster_avg.index.dayofweek).mean()
                
                st.markdown(f"**Cluster {cluster_id}** ({len(cluster_parks)} parking lots)")
                
                col1, col2 = st.columns([3, 1])
                with col1:
                    # Simple bar chart for day patterns
                    day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                    day_data = pd.DataFrame({
                        'Day': day_names,
                        'Avg Occupancy (%)': [avg_by_day.get(i, 0) for i in range(7)]
                    })
                    fig_days = px.bar(day_data, x='Day', y='Avg Occupancy (%)', 
                                     title=f'Cluster {cluster_id} - Weekly Pattern',
                                     template='plotly_white')
                    st.plotly_chart(fig_days, use_container_width=True)
                with col2:
                    st.metric("Overall Average", f"{cluster_avg.mean():.1f}%")
                    st.metric("Peak Occupancy", f"{cluster_avg.max():.1f}%")
    
    # =====================================
    # DISTANCE MATRIX (Optional)
    # =====================================
    if show_distance_matrix and distance_matrix is not None:
        st.header("📊 DTW Distance Matrix")
        
        # Heatmap of distance matrix
        fig_heatmap = px.imshow(
            distance_matrix,
            labels=dict(x="Parking Lot", y="Parking Lot", color="DTW Distance"),
            title="DTW Distance Matrix Heatmap",
            color_continuous_scale="Viridis",
            aspect="auto"
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    # =====================================
    # DOWNLOAD RESULT
    # =====================================
    st.header("⬇️ Download Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        csv = cluster_result.to_csv(index=False)
        st.download_button(
            label="📥 Download Cluster Assignments (CSV)",
            data=csv,
            file_name=f'cluster_assignments_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
            mime='text/csv'
        )
    
    with col2:
        # Download cluster profiles
        if show_cluster_profiles:
            profile_data = []
            for cluster_id in sorted(set(labels) - {-1}):
                cluster_parks = pivot_df.columns[labels == cluster_id]
                cluster_avg = pivot_df[cluster_parks].mean(axis=1)
                for timestamp, value in cluster_avg.items():
                    profile_data.append({
                        'Cluster': cluster_id,
                        'Timestamp': timestamp,
                        'Avg_Occupancy': value
                    })
            
            if profile_data:
                profile_df = pd.DataFrame(profile_data)
                profile_csv = profile_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Cluster Profiles (CSV)",
                    data=profile_csv,
                    file_name=f'cluster_profiles_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv',
                    mime='text/csv'
                )
    
    # =====================================
    # INTERPRETATION NOTES
    # =====================================
    st.header("📝 Interpretation Guide")
    
    st.markdown(f"""
    ### Analysis Summary for {clustering_method}
    
    **Clustering Results:**
    - Total parking lots analyzed: {len(pivot_df.columns)}
    - Number of clusters formed: {n_clusters_found}
    - Noise/outliers: {n_noise if 'n_noise' in dir() else 0}
    
    **What the clusters mean:**
    - Same cluster = similar occupancy patterns over time
    - DTW allows matching patterns even with time shifts
    - PCA visualization shows cluster separation in 2D space
    
    **Recommendations:**
    - Use these clusters to understand parking usage patterns
    - Similar clusters can be managed with similar strategies
    - Outliers may require special attention or data validation
    """)

# =====================================
# RUN APP
# =====================================
if __name__ == "__main__":
    main()
