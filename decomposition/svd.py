"""Singular Value Decomposition logic."""

import numpy as np

from utils.helpers import build_sigma_matrix


def compute_svd(matrix: np.ndarray) -> dict:
    """Compute SVD using numpy.linalg.svd.

    SVD works for most real-valued square or rectangular matrices:

        A = U @ Sigma @ Vt

    Sigma contains singular values on the diagonal.
    """
    u_matrix, singular_values, vt_matrix = np.linalg.svd(matrix, full_matrices=True)
    sigma_matrix = build_sigma_matrix(singular_values, matrix.shape)
    reconstruction = u_matrix @ sigma_matrix @ vt_matrix

    return {
        "name": "Singular Value Decomposition (SVD)",
        "matrices": {
            "U (Left Singular Vectors)": u_matrix,
            "Singular Values": singular_values.reshape(1, -1),
            "Sigma Matrix": sigma_matrix,
            "Vt (Right Singular Vectors Transposed)": vt_matrix,
            "Reconstructed A = U @ Sigma @ Vt": reconstruction,
        },
        "reconstruction": reconstruction,
        "explanation": (
            "SVD factorizes a matrix into rotations/reflections and scaling. "
            "It is one of the most useful decompositions in quant finance, "
            "data science, and PCA."
        ),
    }

