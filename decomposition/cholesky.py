"""Cholesky decomposition logic."""

import numpy as np

from utils.validators import validate_cholesky_matrix


def compute_cholesky(matrix: np.ndarray) -> dict:
    """Compute Cholesky decomposition using numpy.linalg.cholesky.

    Cholesky requires a matrix to be square, symmetric, and positive definite.
    It returns a lower triangular matrix L such that:

        A = L @ L.T
    """
    validate_cholesky_matrix(matrix)

    l_matrix = np.linalg.cholesky(matrix)
    reconstruction = l_matrix @ l_matrix.T

    return {
        "name": "Cholesky Decomposition",
        "matrices": {
            "L (Lower Triangular Matrix)": l_matrix,
            "L.T (Transpose of L)": l_matrix.T,
            "Reconstructed A = L @ L.T": reconstruction,
        },
        "reconstruction": reconstruction,
        "explanation": (
            "Cholesky is a fast decomposition for symmetric positive definite "
            "matrices, which often appear as covariance matrices in finance."
        ),
    }

