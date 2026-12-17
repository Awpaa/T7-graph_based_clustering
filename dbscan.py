import sys
import time

import numpy as np
from sklearn.cluster import DBSCAN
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

clustering = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed')
labels = clustering.fit_predict(graph)

clustering_time_elapsed = time.time() - clustering_time_start

# Compare clusters to the true labels (labels are only used for evaluation)
print(f"Graph: {graph_type}, points: {n_points}")
print("Clusters:", len(set(labels) - {-1}))
print("Noise points:", np.sum(labels == -1))
print("ARI:", adjusted_rand_score(y, labels))
print("NMI:", normalized_mutual_info_score(y, labels))

print(f"Graph build time: {graph_time_elapsed:.2f} seconds")
print(f"Clustering time: {clustering_time_elapsed:.2f} seconds")