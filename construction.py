# from transformers import AutoImKageProcessor, AutoModel
from PIL import Image
import torch
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from datasets import load_dataset
import numpy as np
import sklearn.cluster 
import sklearn.neighbors

share = 50
model = KNeighborsClassifier(3, metric='euclidean')
mnist = load_dataset("ylecun/mnist")
train_x = mnist['train']['image'][0:1000]
train_y = mnist['train']['label'][0:1000]
test_x = mnist['test']['image'][0:1000]
test_y = mnist['test']['label'][0:1000]


train_x = np.array(train_x)
test_x = np.array(test_x)

train_data_2d = train_x.reshape(train_x.shape[0], -1)
test_data_2d = test_x.reshape(test_x.shape[0], -1)

model.fit(train_data_2d,train_y)

graph = model.kneighbors_graph(n_neighbors=3)
graph = graph.maximum(graph.T)
#print(graph)

spec_clust =sklearn.cluster.spectral_clustering(graph, n_clusters=10)
print(spec_clust)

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