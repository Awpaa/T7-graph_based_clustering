import numpy as np
from datasets import load_dataset
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

import time

# ------ Spectral Based Clustering ------

mnist = load_dataset("ylecun/mnist")
subset = mnist['train'][0:20000]

#timing 
st_cpu = time.process_time()
st_wall = time.perf_counter()



X = np.array([np.array(img) for img in subset['image']], dtype=np.float32) / 255.0
X = X.reshape(len(X), -1)          # (1000, 784)
y = np.array(subset['label'])

# Build the KNN graph and symmetrize it
# graph = kneighbors_graph(X, n_neighbors=10, metric='euclidean', mode='connectivity')
# graph = graph.maximum(graph.T)

# Build minimum spanning tree graph
#mst_graph = minimum_spanning_tree(graph)
#print(mst_graph)

D = squareform(pdist(X))
mst = minimum_spanning_tree(D)
mst = mst.maximum(mst.T)

#python3 -m profiling.sampling run mst.py

# Cluster the graph
clustering = SpectralClustering(n_clusters=10, affinity='precomputed', random_state=0)
labels = clustering.fit_predict(mst)

# Compare clusters to the true digits (labels are only used for evaluation)
print("ARI:", adjusted_rand_score(y, labels))
print("NMI:", normalized_mutual_info_score(y, labels))

#more timing
cpu_time = time.process_time() - st_cpu
wall_time = time.perf_counter() - st_wall
print(f'CPU time:  {cpu_time:.3f} seconds')
print(f'Wall time: {wall_time:.3f} seconds')