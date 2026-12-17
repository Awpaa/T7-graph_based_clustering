import sys
import time
import getopt

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from mnist import read_images, read_labels
from knn import build_knn
from mst import build_mst

import csv
from pathlib import Path

import tracemalloc

#===========================================================================================================
# Run with: py spectral-based.py <path to gzip folder> <knn or mst> <number of points> <number of neighbors>
#===========================================================================================================

data_path = "gzip"
graph_type = "knn"
n_points = 20000
n_neighbors = 10

arguments, values = getopt.getopt(sys.argv[1:], "p:g:n:k:", ["path", "graph", "n_points", "n_neighbors"])
for arg, val in arguments:
    if arg in ("-p", "-path"):
        data_path = val
    elif arg in ("-g", "-graph"):
        graph_type = val
    elif arg in ("-n", "-n_points"):
        n_points = int(val)
    elif arg in ("-k", "-n_neighbors"):
        n_neighbors = int(val)

# Load the local dataset
images = read_images(f"{data_path}/emnist-byclass-train-images-idx3-ubyte.gz")
labels_true = read_labels(f"{data_path}/emnist-byclass-train-labels-idx1-ubyte.gz")

# Shuffling the dataset to ensure some randomness
#=============================================================================
indices = np.random.default_rng(42).permutation(len(images))[:n_points]
images = images[indices]
labels_true = labels_true[indices]
#=============================================================================

X = images[:n_points].astype(np.float32) / 255.0
X = X.reshape(len(X), -1)          # (n_points, 784)
y = labels_true[:n_points]

# Build the graph
#=============================================================================
tracemalloc.start()

graph_time_start = time.time()
if graph_type == "knn":
    graph = build_knn(X, n_neighbors)
elif graph_type == "mst":
    graph = build_mst(X, n_neighbors)
else:
    sys.exit("Graph type must be 'knn' or 'mst'")
graph_time_elapsed = time.time() - graph_time_start

print(f"Memory usage of graph: {tracemalloc.get_traced_memory()[1] / 1024 / 1024:.4f} MB")
memory_usage_graph = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
#=============================================================================


# Cluster the graph (62 classes in emnist byclass)
#=================================================================================
tracemalloc.start()

clustering_time_start = time.time()

clustering = SpectralClustering(n_clusters=62, eigen_solver="amg", affinity='precomputed', random_state=0)
labels = clustering.fit_predict(graph)

clustering_time_elapsed = time.time() - clustering_time_start

print(f"Memory usage of clustering: {tracemalloc.get_traced_memory()[1] / 1024 / 1024:.4f} MB")
memory_usage_clustering = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
#=================================================================================

# Compare clusters to the true labels (labels are only used for evaluation)
ari = adjusted_rand_score(y, labels)
nmi = normalized_mutual_info_score(y, labels)

print(f"Graph: {graph_type}, points: {n_points}")
print("ARI:", ari)
print("NMI:", nmi)

print(f"Graph build time: {graph_time_elapsed:.2f} seconds")
print(f"Clustering time: {clustering_time_elapsed:.2f} seconds")

results_dir = Path(__file__).resolve().parent / "results" / graph_type.upper() / "Spectral"
results_dir.mkdir(parents=True, exist_ok=True)
results_file = results_dir / "results.csv"
fieldnames = [
    "graph_type",
    "algorithm",
    "n_points",
    "ari",
    "nmi",
    "graph_build_time_seconds",
    "clustering_time_seconds",
    "n_neighbors",
    "memory_usage_graph_mb",
    "memory_usage_clustering_mb",
]

write_header = not results_file.exists() or results_file.stat().st_size == 0
with results_file.open("a", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
    writer.writerow({
        "graph_type": graph_type,
        "algorithm": "Spectral",
        "n_points": n_points,
        "ari": ari,
        "nmi": nmi,
        "graph_build_time_seconds": graph_time_elapsed,
        "clustering_time_seconds": clustering_time_elapsed,
        "n_neighbors": n_neighbors,
        "memory_usage_graph_mb": memory_usage_graph / 1024 / 1024,
        "memory_usage_clustering_mb": memory_usage_clustering / 1024 / 1024,
    })
