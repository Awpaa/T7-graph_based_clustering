import numpy as np
from datasets import load_dataset

mnist = load_dataset("ylecun/mnist")

np.random.seed(0)

# for i in range(10):
    # print(mnist['test'][i])