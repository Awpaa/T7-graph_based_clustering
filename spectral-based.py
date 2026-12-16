from datasets import load_dataset
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

import numpy as np
import time
import mst
import knn 

subset_emnist = load_dataset(
    "nik662/emnist-byclass-processed",
    split="train[:1000]",
)

X = np.array([np.array(img) for img in subset_emnist['image']], dtype=np.float32) / 255.0
X = X.reshape(len(X), -1)          
y = np.array(subset_emnist['label'])

clustering_time_start = time.time()

clustering = SpectralClustering(n_clusters=62, affinity='precomputed', random_state=0)
labels = clustering.fit_predict(mst)

clustering_time_elapsed = time.time() - clustering_time_start

# Compare clusters to the true digits (labels are only used for evaluation)
print("ARI:", adjusted_rand_score(y, labels))
print("NMI:", normalized_mutual_info_score(y, labels))

print(f"Clustering time: {clustering_time_elapsed:.2f} seconds")