# from transformers import AutoImKageProcessor, AutoModel
from PIL import Image
import torch
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from datasets import load_dataset
import numpy as np
import sklearn.cluster 
import sklearn.neighbors

# Using a split of the dataset for training and testing
share = 50
model = KNeighborsClassifier(3, metric='euclidean')
mnist = load_dataset("ylecun/mnist")
train_x = mnist['train']['image'][0:1000]
train_y = mnist['train']['label'][0:1000]
test_x = mnist['test']['image'][0:1000]
test_y = mnist['test']['label'][0:1000]

# Create numpy array from data
train_x = np.array(train_x)
test_x = np.array(test_x)

# Make data 1 dimensional for KNN
train_data_2d = train_x.reshape(train_x.shape[0], -1)
test_data_2d = test_x.reshape(test_x.shape[0], -1)

# Train da model
model.fit(train_data_2d,train_y)

graph = model.kneighbors_graph(n_neighbors=3)
graph = graph.maximum(graph.T)
#print(graph)


# Spectral clustering on KNN graph
spec_clust =sklearn.cluster.spectral_clustering(graph, n_clusters=10)
print(spec_clust)


# Evaluating the clustering performance using silhouette score
sil_score = sklearn.metrics.silhouette_score(test_data_2d, spec_clust)
print(f"Silhouette score: {sil_score:.2f}")
exit()


res = model.predict(test_data_2d)

cc = 0
for i in range(len(test_y)):
    if res[i] == test_y[i]:
        cc += 1

acc = cc / len(test_y)
print(f"{acc:.2f}")