"""Validation functions for user-provided matrices."""

import numpy as np


def validate_numeric_matrix(matrix: np.ndarray) -> None:
    """Ensure the matrix contains numeric, finite values."""
    if matrix is None:
        raise ValueError("Please enter or upload a matrix first.")

    if matrix.size == 0:
        raise ValueError("The matrix cannot be empty.")

    if matrix.ndim != 2:
        raise ValueError("The input must be a two-dimensional matrix.")

    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError("All matrix entries must be numeric.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("The matrix cannot contain NaN or infinite values.")


def validate_square_matrix(matrix: np.ndarray, method_name: str) -> None:
    """Ensure a decomposition receives a square matrix when required."""
    validate_numeric_matrix(matrix)

    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError(f"{method_name} requires a square matrix.")


def is_symmetric(matrix: np.ndarray, tolerance: float = 1e-8) -> bool:
    """Return True when a matrix is approximately symmetric."""
    return np.allclose(matrix, matrix.T, atol=tolerance)


def is_positive_definite(matrix: np.ndarray) -> bool:
    """Return True when all eigenvalues are positive.

    For symmetric matrices, eigvalsh is more stable than eig.
    """
    eigenvalues = np.linalg.eigvalsh(matrix)
    return bool(np.all(eigenvalues > 0))


def validate_cholesky_matrix(matrix: np.ndarray) -> None:
    """Validate the stricter requirements for Cholesky decomposition."""
    validate_square_matrix(matrix, "Cholesky decomposition")

    if not is_symmetric(matrix):
        raise ValueError("Cholesky decomposition requires a symmetric matrix.")

    if not is_positive_definite(matrix):
        raise ValueError(
            "Cholesky decomposition requires a positive definite matrix."
        )

