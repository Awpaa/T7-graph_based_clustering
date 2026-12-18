import csv
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from mnist import read_images, read_labels
from knn import build_knn
from mst import build_mst

#=========================================================================================
# Run with: py dbscan.py <path to gzip folder> <knn or mst> <number of points> <eps> <min_samples>
#=========================================================================================

data_path = sys.argv[1]
graph_type = sys.argv[2]
n_points = int(sys.argv[3])
eps = float(sys.argv[4])
min_samples = int(sys.argv[5])

# Load the local dataset
images = read_images(f"{data_path}/emnist-byclass-train-images-idx3-ubyte.gz")
labels_true = read_labels(f"{data_path}/emnist-byclass-train-labels-idx1-ubyte.gz")

# Shuffling the dataset to ensure randomness
#=============================================================================
indices = np.random.default_rng(42).permutation(len(images))[:n_points]
images = images[indices]
labels_true = labels_true[indices]
#=============================================================================

X = images[:n_points].astype(np.float32) / 255.0
X = X.reshape(len(X), -1)          # (n_points, 784)
y = labels_true[:n_points]

# Build the graph
graph_time_start = time.time()

if graph_type == "knn":
    graph = build_knn(X, mode='distance')
elif graph_type == "mst":
    graph = build_mst(X)
    graph.data = 1 / graph.data - 1          # DBSCAN needs distances, we make a lil switcharoo here
else:
    sys.exit("Graph type must be 'knn' or 'mst'")

graph_time_elapsed = time.time() - graph_time_start

# Cluster the graph (DBSCAN finds the number of clusters itself)
clustering_time_start = time.time()

# Cluster the graph
# clustering = SpectralClustering(n_clusters=10, affinity='precomputed', random_state=0)
# labels = clustering.fit_predict(mst)

# Cluster the graph with emnist (62 classes)
clustering = SpectralClustering(n_clusters=62, affinity='precomputed', random_state=0)
labels = clustering.fit_predict(mst)

clustering_time_elapsed = time.time() - clustering_time_start

# Compare clusters to the true labels (labels are only used for evaluation)
cluster_count = len(set(labels) - {-1})
noise_points = int(np.sum(labels == -1))
ari = adjusted_rand_score(y, labels)
nmi = normalized_mutual_info_score(y, labels)

print(f"Graph: {graph_type}, points: {n_points}")
print("Clusters:", cluster_count)
print("Noise points:", noise_points)
print("ARI:", ari)
print("NMI:", nmi)

#more timing
# cpu_time = time.process_time() - st_cpu
# wall_time = time.perf_counter() - st_wall
# print(f'CPU time:  {cpu_time:.3f} seconds')
# print(f'Wall time: {wall_time:.3f} seconds')


print(f"Data processing time: {data_process_time_elapsed:.2f} seconds")
print(f"Graph build time: {graph_build_time_elapsed:.2f} seconds")
print(f"MST build time: {mst_time_elapsed:.2f} seconds")
print(f"Clustering time: {clustering_time_elapsed:.2f} seconds")

results_dir = Path(__file__).resolve().parent / "results" / graph_type.upper() / "Density"
results_dir.mkdir(parents=True, exist_ok=True)
results_file = results_dir / "results.csv"
fieldnames = [
    "graph_type",
    "algorithm",
    "n_points",
    "eps",
    "min_samples",
    "cluster_count",
    "noise_points",
    "ari",
    "nmi",
    "graph_build_time_seconds",
    "clustering_time_seconds",
]

write_header = not results_file.exists() or results_file.stat().st_size == 0
with results_file.open("a", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
    writer.writerow({
        "graph_type": graph_type,
        "algorithm": "DBSCAN",
        "n_points": n_points,
        "eps": eps,
        "min_samples": min_samples,
        "cluster_count": cluster_count,
        "noise_points": noise_points,
        "ari": ari,
        "nmi": nmi,
        "graph_build_time_seconds": graph_time_elapsed,
        "clustering_time_seconds": clustering_time_elapsed,
    })