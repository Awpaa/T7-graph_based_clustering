from scipy.sparse.csgraph import minimum_spanning_tree

from knn import build_knn


def build_mst(X, n_neighbors=10):
    # Build the KNN graph with distances, and then the minimum spanning tree
    graph = build_knn(X, n_neighbors, mode='distance')
    mst = minimum_spanning_tree(graph)
    mst = mst.maximum(mst.T)

    # Spectral clustering expects similarities (high = close), not distances
    mst.data = 1 / (1 + mst.data)
    return mst
