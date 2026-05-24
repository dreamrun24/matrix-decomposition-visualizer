"""QR decomposition logic."""

import numpy as np


def compute_qr(matrix: np.ndarray) -> dict:
    """Compute QR decomposition using numpy.linalg.qr.

    QR works for square and rectangular matrices. It returns:

        A = Q @ R

    Q has orthonormal columns and R is upper triangular/trapezoidal.
    """
    q_matrix, r_matrix = np.linalg.qr(matrix)
    reconstruction = q_matrix @ r_matrix

    return {
        "name": "QR Decomposition",
        "matrices": {
            "Q (Orthonormal Matrix)": q_matrix,
            "R (Upper Triangular Matrix)": r_matrix,
            "Reconstructed A = Q @ R": reconstruction,
        },
        "reconstruction": reconstruction,
        "explanation": (
            "QR factorizes a matrix into an orthonormal matrix Q and an upper "
            "triangular matrix R. It is widely used in least squares problems."
        ),
    }

