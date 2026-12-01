# from transformers import AutoImKageProcessor, AutoModel
from PIL import Image
import torch
from sklearn.neighbors import KNeighborsClassifier
from datasets import load_dataset

model = KNeighborsClassifier(1)
mnist = load_dataset("ylecun/mnist")
train_x = mnist['train']['image'][0:50]
train_y = mnist['train']['label'][0:50]
test_x = mnist['test']['image'][0:50]
test_y = mnist['test']['label'][0:50]

model.fit(train_x,train_y)
model.predict(test_x)