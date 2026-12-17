import sys
import time
import getopt

import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from mnist import read_images, read_labels
from knn import build_knn
from mst import build_mst

#=========================================================================================
# Run with: py spectral-based.py <path to gzip folder> <knn or mst> <number of points>
#=========================================================================================

# data_path = sys.argv[1]
# graph_type = sys.argv[2]
# n_points = int(sys.argv[3])

data_path = "gzip"
graph_type = "knn"
n_points = 20000

arguments, values = getopt.getopt(sys.argv[1:], "p:g:n:", ["path", "graph", "n_points"])
for arg, val in arguments:
    if arg in ("-p", "-path"):
        data_path = val
    elif arg in ("-g", "-graph"):
        graph_type = val
    elif arg in ("-n", "-n_points"):
        n_points = int(val)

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

# Cluster the graph (62 classes in emnist byclass)
clustering_time_start = time.time()

clustering = SpectralClustering(n_clusters=62, affinity='precomputed', random_state=0)
labels = clustering.fit_predict(graph)

clustering_time_elapsed = time.time() - clustering_time_start

# Compare clusters to the true labels (labels are only used for evaluation)
print(f"Graph: {graph_type}, points: {n_points}")
print("ARI:", adjusted_rand_score(y, labels))
print("NMI:", normalized_mutual_info_score(y, labels))

print(f"Graph build time: {graph_time_elapsed:.2f} seconds")
print(f"Clustering time: {clustering_time_elapsed:.2f} seconds")
