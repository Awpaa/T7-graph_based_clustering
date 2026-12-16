import numpy as np
from datasets import load_dataset
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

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

# Compare clusters to the true digits (labels are only used for evaluation)
print("ARI:", adjusted_rand_score(y, labels))
print("NMI:", normalized_mutual_info_score(y, labels))

#more timing
# cpu_time = time.process_time() - st_cpu
# wall_time = time.perf_counter() - st_wall
# print(f'CPU time:  {cpu_time:.3f} seconds')
# print(f'Wall time: {wall_time:.3f} seconds')


print(f"Data processing time: {data_process_time_elapsed:.2f} seconds")
print(f"Graph build time: {graph_build_time_elapsed:.2f} seconds")
print(f"MST build time: {mst_time_elapsed:.2f} seconds")
print(f"Clustering time: {clustering_time_elapsed:.2f} seconds")
print(f"Program runtime: {time.time() - time_start:.2f} seconds")