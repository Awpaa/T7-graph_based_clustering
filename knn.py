import numpy as np
from datasets import load_dataset
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import SpectralClustering, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

mnist = load_dataset("ylecun/mnist")
subset = mnist['train'][0:1000]

X = np.array([np.array(img) for img in subset['image']], dtype=np.float32) / 255.0
X = X.reshape(len(X), -1)          # (1000, 784)
y = np.array(subset['label'])

# Build the KNN graph and symmetrize it
graph = kneighbors_graph(X, n_neighbors=10, metric='euclidean', mode='connectivity')
graph = graph.maximum(graph.T)


# Cluster the graph with Spectral Clustering
#clustering = SpectralClustering(n_clusters=10, affinity='precomputed', random_state=0)
#labels = clustering.fit_predict(graph)


#Cluster the graph with hierarchical clustering 
hier = AgglomerativeClustering(n_clusters=10, linkage='ward', connectivity=graph)
labels_hier = hier.fit_predict(X)

#Hierarchical clustering evaluation
print("ARI:", adjusted_rand_score(y, labels_hier))
print("NMI:", normalized_mutual_info_score(y, labels_hier))


# Compare clusters to the true digits (labels are only used for evaluation)
#print("ARI:", adjusted_rand_score(y, labels))
#print("NMI:", normalized_mutual_info_score(y, labels))

