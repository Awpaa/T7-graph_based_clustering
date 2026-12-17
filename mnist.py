import gzip
from pathlib import Path
from random import shuffle

import numpy as np
import matplotlib.pyplot as plt


def read_images(path: str):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 28, 28).transpose(0, 2, 1)  # fix EMNIST orientation

def read_labels(path: str):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)

def test():
    DATA_DIR = Path("gzip") 

    x_train = read_images(f"{DATA_DIR}/emnist-byclass-train-images-idx3-ubyte.gz")
    y_train = read_labels(f"{DATA_DIR}/emnist-byclass-train-labels-idx1-ubyte.gz")
    x_test =  read_images(f"{DATA_DIR}/emnist-byclass-test-images-idx3-ubyte.gz")
    y_test =  read_labels(f"{DATA_DIR}/emnist-byclass-test-labels-idx1-ubyte.gz")

    x_train = shuffle(x_train, random_state=42)
    y_train = shuffle(y_train, random_state=42)
    x_test = shuffle(x_test, random_state=42)
    y_test = shuffle(y_test, random_state=42)

    # Mapping file: each line is "<label> <ascii code>"
    mapping = np.loadtxt(DATA_DIR / "emnist-byclass-mapping.txt", dtype=int)
    label_to_char = {int(label): chr(code) for label, code in mapping}

    print(x_train.shape, y_train.shape)  # expect (697932, 28, 28) (697932,)
    print(x_test.shape, y_test.shape)    # expect (116323, 28, 28) (116323,)

    # Sanity check: the image should look upright, and the title should match it
    plt.imshow(x_train[0], cmap="gray")
    plt.title(label_to_char[int(y_train[0])])
    plt.show()
