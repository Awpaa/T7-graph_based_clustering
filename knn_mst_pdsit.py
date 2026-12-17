import sys
import time
import getopt

from mnist import read_images, read_labels

from knn import build_knn
from mst import build_mst

from scipy.spatial.distance import pdist

import tracemalloc

import numpy as np

data_path = "gzip"
graph_type = "knn"

# ==========================================================================================
n_points = 1000
n_neighbors = 10
# ==========================================================================================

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

tracemalloc.start()
graph_time_start_knn = time.time()
graph1 = build_knn(X, n_neighbors, mode='distance')
graph_time_elapsed_knn = time.time() - graph_time_start_knn
print(f"Graph building time (knn): {graph_time_elapsed_knn:.4f} seconds")
print(f"Memory usage (knn): {tracemalloc.get_traced_memory()[1] / 1024 / 1024:.4f} MB")
tracemalloc.stop()

X1 = images[:n_points].astype(np.float32) / 255.0
X1 = X1.reshape(len(X1), -1)          # (n_points, 784)
y1 = labels_true[:n_points]





tracemalloc.start()
graph_time_start_mst = time.time()
graph2 = build_mst(X1, n_neighbors)
graph_time_elapsed_mst = time.time() - graph_time_start_mst
print(f"Graph building time (mst): {graph_time_elapsed_mst:.4f} seconds")
print(f"Memory usage (mst): {tracemalloc.get_traced_memory()[1] / 1024 / 1024:.4f} MB")
tracemalloc.stop()

X2 = images[:n_points].astype(np.float32) / 255.0
X2 = X2.reshape(len(X2), -1)          # (n_points, 784)
y2 = labels_true[:n_points]



tracemalloc.start()
graph_time_start_pdist = time.time()
graph4 = pdist(X2, metric='euclidean')
graph_time_elapsed_pdist = time.time() - graph_time_start_pdist
print(f"Graph building time (pdist): {graph_time_elapsed_pdist:.4f} seconds")
print(f"Memory usage (pdist): {tracemalloc.get_traced_memory()[1] / 1024 / 1024:.4f} MB")
tracemalloc.stop()
