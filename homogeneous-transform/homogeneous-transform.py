import numpy as np

def apply_homogeneous_transform(T, points):
    """
    Apply 4x4 homogeneous transform T to 3D point(s).
    """
    points = np.array(points, dtype=float)
    single = points.ndim == 1
    if single:
        points = points[np.newaxis, :]
    # Append 1s to get homogeneous coords (N, 4)
    ph = np.hstack([points, np.ones((points.shape[0], 1))])
    # Apply transform: T (4,4) @ ph.T (4,N) → (4,N), then transpose back
    result = (T @ ph.T).T[:, :3]
    return result[0] if single else result