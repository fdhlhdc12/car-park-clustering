import pandas as pd
import numpy as np
from dtw import dtw  # Pastikan paket yang terinstal adalah 'dtw-python'
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. LOAD DAN PREPROCESSING DATA
# ============================================
print("="*80)
print("TIME SERIES CLUSTERING MODEL BASED ON DTW FOR CLASSIFYING CAR PARKS")
print("="*80)

# Load dataset
df = pd.read_csv('dataset.csv')
df.columns = ['car_park', 'capacity', 'occupancy', 'timestamp']
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"\n📊 Dataset Information:")
print(f"   Total records: {len(df)}")
print(f"   Number of car parks: {df['car_park'].nunique()}")
print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# ============================================
# 2. DATA PREPROCESSING
# ============================================
print("\n" + "="*80)
print("STEP 1: DATA PREPROCESSING")
print("="*80)

# Calculate occupancy rate
df['occupancy_rate'] = df['occupancy'] / df['capacity']

def fill_missing_weekly(df):
    """Fill missing values using data from the same day/time last week"""
    df_sorted = df.sort_values(['car_park', 'timestamp'])
    
    for car_park in df['car_park'].unique():
        mask = df_sorted['car_park'] == car_park
        car_park_data = df_sorted[mask].copy()
        
        car_park_data['occupancy_rate'] = car_park_data['occupancy_rate'].fillna(
            car_park_data.groupby(car_park_data['timestamp'].dt.dayofweek)['occupancy_rate'].transform('mean')
        )
        
        df_sorted.loc[mask, 'occupancy_rate'] = car_park_data['occupancy_rate']
    
    return df_sorted

df = fill_missing_weekly(df)

# Normalize occupancy rate to [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
df['occupancy_rate_normalized'] = scaler.fit_transform(df[['occupancy_rate']])

print("✓ Occupancy rate calculated")
print("✓ Missing values filled using weekly periodicity")
print("✓ Data normalized to [0, 1] range")

# ============================================
# 3. PREPARE TIME SERIES DATA
# ============================================
print("\n" + "="*80)
print("STEP 2: PREPARE TIME SERIES DATA")
print("="*80)

df_november = df[(df['timestamp'] >= '2016-11-01') & (df['timestamp'] < '2016-12-01')].copy()

def create_time_series(df, car_parks):
    """Create time series data for each car park"""
    time_series_dict = {}
    for car_park in car_parks:
        car_park_data = df[df['car_park'] == car_park].sort_values('timestamp')
        time_series_dict[car_park] = car_park_data['occupancy_rate_normalized'].values
    return time_series_dict

car_parks = df_november['car_park'].unique()
time_series_data = create_time_series(df_november, car_parks)

print(f"✓ Time series created for {len(time_series_data)} car parks")
print("✓ Data period: November 2016")

# ============================================
# 4. DTW DISTANCE CALCULATION
# ============================================
print("\n" + "="*80)
print("STEP 3: CALCULATE DTW DISTANCE MATRIX")
print("="*80)

def calculate_dtw_distance(ts1, ts2):
    """Calculate DTW distance between two time series"""
    # dtw-python returns a DTW object. Access .distance attribute.
    result = dtw(ts1, ts2, dist_method='euclidean')
    return result.distance

def create_dtw_distance_matrix(time_series_data):
    """Create DTW distance matrix for all car parks"""
    car_park_list = list(time_series_data.keys())
    n = len(car_park_list)
    distance_matrix = np.zeros((n, n))
    
    print("Calculating DTW distances...")
    for i in range(n):
        for j in range(i+1, n):
            dist = calculate_dtw_distance(
                time_series_data[car_park_list[i]], 
                time_series_data[car_park_list[j]]
            )
            distance_matrix[i, j] = dist
            distance_matrix[j, i] = dist
        
        if (i+1) % 5 == 0:
            print(f"  Processed {i+1}/{n} car parks...")
    
    return distance_matrix, car_park_list

dtw_matrix, car_park_list = create_dtw_distance_matrix(time_series_data)
print(f"✓ DTW distance matrix created: {dtw_matrix.shape}")

# ============================================
# 5. DBPAM CLUSTERING ALGORITHM
# ============================================
print("\n" + "="*80)
print("STEP 4: DBPAM CLUSTERING")
print("="*80)

def calculate_distance_radius(distance_matrix, k):
    n = distance_matrix.shape[0]
    e = []
    for i in range(n):
        sorted_distances = np.sort(distance_matrix[i])
        kth_distance = sorted_distances[min(k - 1, len(sorted_distances) - 1)]
        e.append(kth_distance)
    
    e_sorted = np.sort(e)
    if len(e_sorted) > 1:
        diffs = np.diff(e_sorted)
        radius_idx = np.argmax(diffs)
        radius = e_sorted[radius_idx]
    else:
        radius = e_sorted[0] if len(e_sorted) > 0 else 0.0
    return radius

def calculate_density(distance_matrix, radius):
    n = distance_matrix.shape[0]
    density = np.zeros(n)
    for i in range(n):
        density[i] = np.sum(distance_matrix[i] <= radius)
    return density

def initialize_centers(distance_matrix, k, density):
    n = distance_matrix.shape[0]
    centers = []
    remaining = list(range(n))
    
    if n == 0 or k == 0: return []

    c1 = np.argmax(density)
    centers.append(c1)
    remaining.remove(c1)
    
    if k > 1 and remaining:
        max_dist, c2 = -1, -1
        for i in remaining:
            dist = distance_matrix[c1, i]
            if dist > max_dist:
                max_dist, c2 = dist, i
        if c2 != -1:
            centers.append(c2)
            remaining.remove(c2)
        
    for _ in range(len(centers), k):
        if not remaining: break
        max_sum_dist, best_candidate = -1, -1
        for i in remaining:
            sum_dist = sum(distance_matrix[c, i] for c in centers)
            if sum_dist > max_sum_dist:
                max_sum_dist, best_candidate = sum_dist, i
        if best_candidate != -1:
            centers.append(best_candidate)
            remaining.remove(best_candidate)
    return centers

def assign_clusters(distance_matrix, centers):
    n = distance_matrix.shape[0]
    k = len(centers)
    labels = np.zeros(n, dtype=int)
    if k == 0: return labels

    for i in range(n):
        min_dist = float('inf')
        for idx, center_idx in enumerate(centers):
            if distance_matrix[i, center_idx] < min_dist:
                min_dist = distance_matrix[i, center_idx]
                labels[i] = idx
    return labels

def update_centers(distance_matrix, labels, k):
    new_centers = []
    for cluster_idx in range(k):
        cluster_members = np.where(labels == cluster_idx)[0]
        if len(cluster_members) == 0:
            new_centers.append(-1)
            continue
        
        min_total_dist = float('inf')
        best_medoid = cluster_members[0]
        for member in cluster_members:
            total_dist = sum(distance_matrix[member, other] for other in cluster_members)
            if total_dist < min_total_dist:
                min_total_dist = total_dist
                best_medoid = member
        new_centers.append(best_medoid)
    return new_centers

def dbpam_clustering(distance_matrix, k, max_iterations=100):
    if distance_matrix.shape[0] == 0 or k == 0:
        print("  Cannot perform clustering with empty data or k=0.")
        return np.array([]), []
    
    radius = calculate_distance_radius(distance_matrix, k)
    print(f"  Distance radius: {radius:.4f}")
    
    density = calculate_density(distance_matrix, radius)
    centers = initialize_centers(distance_matrix, k, density)
    
    actual_k = len(centers)
    if actual_k == 0:
        print("  No centers initialized. Cannot perform clustering.")
        return np.array([]), []
    if actual_k < k:
        print(f"  Warning: Initialized {actual_k} centers instead of {k}.")
        k = actual_k

    print(f"  Initial centers: {[car_park_list[c] for c in centers]}")
    
    current_labels = np.array([])
    for iteration in range(max_iterations):
        current_labels = assign_clusters(distance_matrix, centers)
        new_centers = update_centers(distance_matrix, current_labels, k)
        valid_new = [c for c in new_centers if c != -1]
        valid_old = [c for c in centers if c != -1]
        
        if set(valid_old) == set(valid_new):
            print(f"  Converged at iteration {iteration+1}")
            break
        centers = valid_new
        k = len(centers)
        if k == 0: break

    return current_labels, centers

# Perform clustering
k = 3
print(f"\nClustering {len(car_park_list)} car parks into {k} clusters...")
cluster_labels, cluster_centers = dbpam_clustering(dtw_matrix, k)

print("\n✓ Clustering completed!")
if len(np.unique(cluster_labels)) > 0:
    for cid in sorted(np.unique(cluster_labels)):
        print(f"  Cluster {cid}: {np.sum(cluster_labels == cid)} car parks")
else:
    print("  No clusters formed.")

# ============================================
# 6. VISUALIZATION
# ============================================
print("\n" + "="*80)
print("STEP 5: VISUALIZATION")
print("="*80)

results_df = pd.DataFrame({
    'car_park': car_park_list,
    'cluster': cluster_labels,
    'capacity': [df_november.loc[df_november['car_park'] == cp, 'capacity'].iloc[0] 
                 if not df_november[df_november['car_park'] == cp].empty else 0 
                 for cp in car_park_list]
})

print("\nCluster Assignments:")
for cid in range(k):
    members = results_df[results_df['cluster'] == cid]['car_park'].tolist()
    print(f"\n🔷 Cluster {cid} ({len(members)} car parks):")
    for m in members: print(f"   - {m}")

fig, axes = plt.subplots(1, k, figsize=(max(6, 6 * k), 6))
if k == 1: axes = [axes]
colors = ['#E63946', '#457B9D', '#2DC653', '#A8DADC', '#1D3557']

for cid in range(k):
    ax = axes[cid]
    cluster_parks = results_df[results_df['cluster'] == cid]['car_park'].tolist()
    for cp in cluster_parks[:5]:
        if cp in time_series_data:
            ax.plot(range(len(time_series_data[cp])), time_series_data[cp], alpha=0.6, linewidth=1, label=cp)
    ax.set_title(f'Cluster {cid} ({len(cluster_parks)} car parks)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Hour', fontsize=10)
    ax.set_ylabel('Occupancy Rate (Normalized)', fontsize=10)
    ax.legend(fontsize=7, loc='upper right')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('clustering_results.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualization saved as 'clustering_results.png'")

# ============================================
# 7. ANALYSIS BY DAY OF WEEK
# ============================================
print("\n" + "="*80)
print("STEP 6: ANALYSIS BY DAY OF WEEK")
print("="*80)

df_november['day_of_week'] = df_november['timestamp'].dt.day_name()
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

for cid in range(k):
    cluster_parks = results_df[results_df['cluster'] == cid]['car_park'].tolist()
    cluster_data = df_november[df_november['car_park'].isin(cluster_parks)]
    print(f"\n📊 Cluster {cid} - Average Occupancy by Day:")
    if not cluster_data.empty:
        daily_avg = cluster_data.groupby('day_of_week')['occupancy_rate'].mean()
        for day in day_order:
            val = f"{daily_avg[day]:.2%}" if day in daily_avg.index else "No data"
            print(f"   {day:12}: {val}")
    else:
        print("   No data available.")

# ============================================
# 8. SAVE RESULTS
# ============================================
print("\n" + "="*80)
print("STEP 7: SAVE RESULTS")
print("="*80)

results_df.to_csv('car_park_clusters.csv', index=False)
df_november.merge(results_df, on='car_park').to_csv('clustering_detailed_results.csv', index=False)

print("✓ Results saved successfully!")
print("\n📁 Output files:")
print("   1. car_park_clusters.csv")
print("   2. clustering_detailed_results.csv")
print("   3. clustering_results.png")
print("="*80)

if __name__ == "__main__":
    # Script already runs linearly, but this guard ensures safe imports if used as a module later
    pass
