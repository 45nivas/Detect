import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import json
import os

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
INPUT_FILE = "worker_movement_logs.json"
EPSILON_DISTANCE = 50  # Max distance between points to be considered neighbors (pixels)
MIN_SAMPLES = 10       # Min points to form a dense region (cluster)
IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080

def load_data(filepath):
    """
    Load tracking data.
    Expected format: List of {"track_id": int, "x": int, "y": int, "timestamp": str}
    """
    if not os.path.exists(filepath):
        print(f"File {filepath} not found. Generating dummy data for demonstration.")
        return generate_dummy_data()
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    return pd.DataFrame(data)

def generate_dummy_data():
    """Generates synthetic worker movement data behaving like 'traffic'"""
    np.random.seed(42)
    # Cluster 1: High traffic near the conveyor belt
    cluster1 = np.random.normal(loc=[500, 500], scale=[30, 30], size=(200, 2))
    # Cluster 2: High traffic near the exit
    cluster2 = np.random.normal(loc=[1500, 800], scale=[50, 50], size=(150, 2))
    # Noise: Random paths crossing the floor
    noise = np.random.uniform(low=[0, 0], high=[1920, 1080], size=(50, 2))
    
    data = np.vstack([cluster1, cluster2, noise])
    df = pd.DataFrame(data, columns=['x', 'y'])
    df['track_id'] = np.random.randint(0, 100, size=len(df))
    return df

def analyze_clusters(df):
    """
    Apply DBSCAN to identify high density areas (bottlenecks).
    """
    print("Running Unsupervised Clustering (DBSCAN)...")
    
    # We only care about spatial coordinates for this clustering
    X = df[['x', 'y']].values

    # DBSCAN
    # eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other.
    # min_samples: The number of samples (or total weight) in a neighborhood for a point to be considered as a core point.
    db = DBSCAN(eps=EPSILON_DISTANCE, min_samples=MIN_SAMPLES).fit(X)
    
    labels = db.labels_
    df['cluster'] = labels

    # Number of clusters in labels, ignoring noise if present.
    n_clusters_ = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise_ = list(labels).count(-1)

    print(f'Estimated number of high-traffic zones: {n_clusters_}')
    print(f'Estimated number of random movements (noise): {n_noise_}')
    
    return df, labels

def visualize_results(df, labels):
    """Visualize the factory floor hotspots"""
    unique_labels = set(labels)
    colors = [plt.cm.Spectral(each) for each in np.linspace(0, 1, len(unique_labels))]
    
    plt.figure(figsize=(12, 6))
    plt.title("Factory Floor: Worker Movement Heatmap & Anomalies")
    plt.xlim(0, IMAGE_WIDTH)
    plt.ylim(IMAGE_HEIGHT, 0) # Invert Y for image coordinate system
    
    for k, col in zip(unique_labels, colors):
        if k == -1:
            # Black used for noise.
            col = [0, 0, 0, 1]
            legend_label = "Transient Movement"
        else:
            legend_label = f"Hotspot {k}"

        class_member_mask = (labels == k)
        
        xy = df[class_member_mask]
        plt.scatter(xy['x'], xy['y'], s=10, c=[col], label=legend_label, alpha=0.6)

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlabel("Factory X Coordinate")
    plt.ylabel("Factory Y Coordinate")
    
    output_path = "traffic_analysis_report.png"
    plt.savefig(output_path)
    print(f"Analysis chart saved to {output_path}")

if __name__ == "__main__":
    df = load_data(INPUT_FILE)
    df_result, labels = analyze_clusters(df)
    visualize_results(df_result, labels)
