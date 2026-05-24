"""Small helper functions used by the Streamlit app."""

from io import StringIO

import numpy as np
import pandas as pd


def dataframe_to_matrix(dataframe: pd.DataFrame) -> np.ndarray:
    """Convert a pandas DataFrame into a clean NumPy float matrix."""
    numeric_dataframe = dataframe.apply(pd.to_numeric, errors="coerce")

    if numeric_dataframe.isnull().values.any():
        raise ValueError("All matrix cells must contain valid numbers.")

    return numeric_dataframe.to_numpy(dtype=float)


def matrix_to_dataframe(matrix: np.ndarray) -> pd.DataFrame:
    """Convert a NumPy matrix into a DataFrame for clean Streamlit display."""
    return pd.DataFrame(np.round(matrix, 6))


def build_sigma_matrix(singular_values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Build the rectangular Sigma matrix used in SVD reconstruction."""
    rows, columns = shape
    sigma = np.zeros((rows, columns))
    diagonal_length = min(rows, columns)
    sigma[:diagonal_length, :diagonal_length] = np.diag(
        singular_values[:diagonal_length]
    )
    return sigma


def reconstruction_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Measure the numerical difference between A and reconstructed A."""
    return float(np.linalg.norm(original - reconstructed))


def is_reconstruction_close(
    original: np.ndarray,
    reconstructed: np.ndarray,
    tolerance: float = 1e-6,
) -> bool:
    """Return True when the reconstruction is close enough to the original."""
    return bool(np.allclose(original, reconstructed, atol=tolerance))


def matrix_to_csv_bytes(matrix: np.ndarray) -> bytes:
    """Convert a matrix into CSV bytes for Streamlit download buttons."""
    dataframe = pd.DataFrame(matrix)
    buffer = StringIO()
    dataframe.to_csv(buffer, index=False, header=False)
    return buffer.getvalue().encode("utf-8")


def make_random_matrix(
    rows: int,
    columns: int,
    low: int = -5,
    high: int = 6,
    seed: int | None = None,
) -> np.ndarray:
    """Create a reproducible random integer matrix as floats."""
    rng = np.random.default_rng(seed)
    return rng.integers(low, high, size=(rows, columns)).astype(float)


def make_positive_definite_matrix(size: int, seed: int | None = None) -> np.ndarray:
    """Create a symmetric positive definite matrix for Cholesky examples."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(size, size))
    return base.T @ base + size * np.eye(size)

