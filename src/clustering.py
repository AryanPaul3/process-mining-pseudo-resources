"""
clustering.py
=============
Phase 3: L2-Normalization and DBSCAN Clustering

Part of: Multi-Perspective Process Mining Without Resource Logs
Authors: Kajal Kumari, Aryan Paul — IIITA
"""

import numpy as np
from sklearn.preprocessing import normalize
from sklearn.cluster import DBSCAN


def run_dbscan_clustering(feature_df, eps_val=0.3, min_pts=5):
    """
    Normalizes the Activity and Timing Vectors using L2 normalization,
    concatenates them into a single feature matrix V, and applies DBSCAN.

    Each resulting cluster C_k is interpreted as a pseudo-resource:
    a group of traces sharing similar behavioral and temporal signatures.

    Parameters
    ----------
    feature_df : pd.DataFrame
        Output of extract_feature_vectors(); must contain columns
        'activity_vector' and 'timing_vector'.
    eps_val : float
        DBSCAN epsilon (neighborhood radius).
    min_pts : int
        DBSCAN min_samples (minimum points to form a dense region).

    Returns
    -------
    results_df : pd.DataFrame
        feature_df with an added column 'pseudo_resource_id'.
        Noise traces are assigned id = -1.
    V_aggregated : np.ndarray
        The final L2-normalized concatenated feature matrix.
    """
    print(f"Running DBSCAN (eps={eps_val}, min_samples={min_pts})...")

    A_matrix = np.array(feature_df["activity_vector"].tolist(), dtype=float)
    T_matrix = np.array(feature_df["timing_vector"].tolist(), dtype=float)

    # Prevent zero-division for all-zero rows
    A_matrix[np.all(A_matrix == 0, axis=1)] = 1e-10
    T_matrix[np.all(T_matrix == 0, axis=1)] = 1e-10

    A_norm = normalize(A_matrix, norm="l2", axis=1)
    T_norm = normalize(T_matrix, norm="l2", axis=1)
    V_aggregated = np.hstack((A_norm, T_norm))

    dbscan = DBSCAN(eps=eps_val, min_samples=min_pts, metric="euclidean")
    feature_df = feature_df.copy()
    feature_df["pseudo_resource_id"] = dbscan.fit_predict(V_aggregated)

    n_clusters = len(set(feature_df["pseudo_resource_id"])) - 1  # exclude noise
    n_noise = (feature_df["pseudo_resource_id"] == -1).sum()
    print(f"  Discovered {n_clusters} pseudo-resource clusters.")
    print(f"  Noise traces: {n_noise} ({100*n_noise/len(feature_df):.1f}%)")

    return feature_df, V_aggregated
