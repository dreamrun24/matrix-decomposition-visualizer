"""LU decomposition logic."""

import numpy as np
from scipy.linalg import lu

from utils.validators import validate_square_matrix


def compute_lu(matrix: np.ndarray) -> dict:
    """Compute LU decomposition using scipy.linalg.lu.

    SciPy returns three matrices P, L, and U such that:

        A = P @ L @ U

    P is a permutation matrix, L is lower triangular, and U is upper
    triangular.
    """
    validate_square_matrix(matrix, "LU decomposition")

    p_matrix, l_matrix, u_matrix = lu(matrix)
    reconstruction = p_matrix @ l_matrix @ u_matrix

    return {
        "name": "LU Decomposition",
        "matrices": {
            "P (Permutation Matrix)": p_matrix,
            "L (Lower Triangular Matrix)": l_matrix,
            "U (Upper Triangular Matrix)": u_matrix,
            "Reconstructed A = P @ L @ U": reconstruction,
        },
        "reconstruction": reconstruction,
        "explanation": (
            "LU factorizes a square matrix into a lower triangular matrix "
            "and an upper triangular matrix. SciPy also returns a permutation "
            "matrix P for numerical stability."
        ),
    }

