import csv
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import DBSCAN

import tracemalloc
import time

# ------ Spectral Based Clustering ------
emnist = load_dataset("galilai-group/emnist")
mnist = load_dataset("ylecun/mnist")
subset_emnist = emnist['train'][0:10000]
subset = mnist['train'][0:70000]

#timing 
# st_cpu = time.process_time()
# st_wall = time.perf_counter()

time_start = time.time()

data_process_time_start = time.time()

# X = np.array([np.array(img) for img in subset['image']], dtype=np.float32) / 255.0
# X = X.reshape(len(X), -1)          # (1000, 784)
# y = np.array(subset['label'])

X = np.array([np.array(img) for img in subset_emnist['image']], dtype=np.float32) / 255.0
X = X.reshape(len(X), -1)          # (1000, 784)
y = np.array(subset_emnist['label'])

data_process_time_elapsed = time.time() - data_process_time_start

tracemalloc.start()

graph_build_time_start = time.time()
# Build the KNN graph and symmetrize it
graph = kneighbors_graph(X, n_neighbors=10, metric='euclidean', mode='distance')
graph = graph.maximum(graph.T)

graph_build_time_elapsed = time.time() - graph_build_time_start


mst_time_start = time.time()
# Build minimum spanning tree graph
mst = minimum_spanning_tree(graph)
#print(mst_graph)
mst_time_elapsed = time.time() - mst_time_start



# D = squareform(pdist(X))
# mst = minimum_spanning_tree(D)
# mst = mst.maximum(mst.T)

print(tracemalloc.get_traced_memory())

tracemalloc.stop()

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