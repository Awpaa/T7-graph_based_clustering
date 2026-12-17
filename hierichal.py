import sys
import time

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from mnist import read_images, read_labels
from knn import build_knn
from mst import build_mst

#=========================================================================================
# Run with: py hierichal.py <path to gzip folder> <knn or mst> <number of points>
#=========================================================================================

data_path = sys.argv[1]
graph_type = sys.argv[2]
n_points = int(sys.argv[3])

# Load the local dataset
images = read_images(f"{data_path}/emnist-byclass-train-images-idx3-ubyte.gz")
labels_true = read_labels(f"{data_path}/emnist-byclass-train-labels-idx1-ubyte.gz")

X = images[:n_points].astype(np.float32) / 255.0
X = X.reshape(len(X), -1)          # (n_points, 784)
y = labels_true[:n_points]

# Build the graph
graph_time_start = time.time()

if graph_type == "knn":
    graph = build_knn(X)
elif graph_type == "mst":
    graph = build_mst(X)
else:
    sys.exit("Graph type must be 'knn' or 'mst'")

graph_time_elapsed = time.time() - graph_time_start

# Cluster the data, using the graph to decide which points can be merged (62 classes)
clustering_time_start = time.time()

clustering = AgglomerativeClustering(n_clusters=62, linkage='ward', connectivity=graph)
labels = clustering.fit_predict(X)

clustering_time_elapsed = time.time() - clustering_time_start

# Compare clusters to the true labels (labels are only used for evaluation)
print(f"Graph: {graph_type}, points: {n_points}")
print("ARI:", adjusted_rand_score(y, labels))
print("NMI:", normalized_mutual_info_score(y, labels))

print(f"Graph build time: {graph_time_elapsed:.2f} seconds")
print(f"Clustering time: {clustering_time_elapsed:.2f} seconds")