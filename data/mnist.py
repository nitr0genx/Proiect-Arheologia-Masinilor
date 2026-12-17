"""Download, parse and cache the MNIST handwritten digit dataset.

The four original files use the IDX format: a 4-byte magic number
(0x00000803 for images, 0x00000801 for labels), one big-endian int32 per
dimension (count, then 28, 28 for images), then the raw unsigned bytes.
"""
import gzip
import os
import urllib.request

import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def _download(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, name)
    if not os.path.exists(path):
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(BASE_URL + name, path + ".part")
        os.replace(path + ".part", path)
    return path


def _read_idx(path, expected_magic, expected_count):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic = int(np.frombuffer(raw, dtype=">i4", count=1)[0])
    if magic != expected_magic:
        raise ValueError(f"{path}: bad magic number {magic:#010x}")
    n_dims = magic & 0xFF
    dims = np.frombuffer(raw, dtype=">i4", count=n_dims, offset=4)
    if dims[0] != expected_count:
        raise ValueError(f"{path}: expected {expected_count} items, found {dims[0]}")
    header = 4 + 4 * n_dims
    data = np.frombuffer(raw, dtype=np.uint8, offset=header)
    if data.size != int(np.prod(dims)):
        raise ValueError(f"{path}: truncated file")
    return data.reshape(dims)


def load_mnist():
    """Returns X_train (60000, 784), y_train, X_test (10000, 784), y_test.
    Pixels are scaled to [0, 1]; labels are integers 0-9."""
    X_train = _read_idx(_download(FILES["train_images"]), 0x803, 60000)
    y_train = _read_idx(_download(FILES["train_labels"]), 0x801, 60000)
    X_test = _read_idx(_download(FILES["test_images"]), 0x803, 10000)
    y_test = _read_idx(_download(FILES["test_labels"]), 0x801, 10000)
    X_train = X_train.reshape(len(X_train), -1).astype(np.float64) / 255.0
    X_test = X_test.reshape(len(X_test), -1).astype(np.float64) / 255.0
    return X_train, y_train.astype(int), X_test, y_test.astype(int)
