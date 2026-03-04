import numpy as np

def pca_projection(X, k):
    """
    Project data onto the top-k principal components.
    """
    X = np.array(X, dtype=float)
    # 1. Center
    X_c = X - X.mean(axis=0)
    # 2. Covariance (sample)
    C = (X_c.T @ X_c) / (X.shape[0] - 1)
    # 3. Eigen decomposition, sorted descending
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    idx = np.argsort(eigenvalues)[::-1]
    W = eigenvectors[:, idx[:k]]
    # 4. Project
    return (X_c @ W).tolist()