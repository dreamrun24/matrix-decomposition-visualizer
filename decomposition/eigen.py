"""Eigenvalue decomposition logic."""

import numpy as np

from utils.validators import validate_square_matrix


def compute_eigen(matrix: np.ndarray) -> dict:
    """Compute eigenvalue decomposition using numpy.linalg.eig.

    For a diagonalizable square matrix:

        A = V @ D @ inverse(V)

    where D is a diagonal matrix of eigenvalues and V contains eigenvectors.
    Some valid matrices are not diagonalizable, so reconstruction may fail.
    """
    validate_square_matrix(matrix, "Eigenvalue decomposition")

    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    diagonal_matrix = np.diag(eigenvalues)

    try:
        reconstruction = eigenvectors @ diagonal_matrix @ np.linalg.inv(eigenvectors)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "This matrix does not have an invertible eigenvector matrix, "
            "so reconstruction is not possible."
        ) from exc

    return {
        "name": "Eigenvalue Decomposition",
        "matrices": {
            "Eigenvalues": eigenvalues.reshape(1, -1),
            "D (Diagonal Eigenvalue Matrix)": diagonal_matrix,
            "V (Eigenvector Matrix)": eigenvectors,
            "Reconstructed A = V @ D @ inv(V)": reconstruction,
        },
        "reconstruction": reconstruction,
        "explanation": (
            "Eigenvalue decomposition describes a square matrix in terms of "
            "directions that are only scaled by the transformation."
        ),
    }

