"""Streamlit app for the Matrix Decomposition Visualizer.

Run with:

    streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st

from decomposition.cholesky import compute_cholesky
from decomposition.eigen import compute_eigen
from decomposition.lu import compute_lu
from decomposition.qr import compute_qr
from decomposition.svd import compute_svd
from utils.helpers import (
    dataframe_to_matrix,
    is_reconstruction_close,
    make_positive_definite_matrix,
    make_random_matrix,
    matrix_to_csv_bytes,
    matrix_to_dataframe,
    reconstruction_error,
)
from utils.validators import validate_numeric_matrix
from utils.visualizations import plot_heatmap


DECOMPOSITION_FUNCTIONS = {
    "LU Decomposition": compute_lu,
    "QR Decomposition": compute_qr,
    "Eigenvalue Decomposition": compute_eigen,
    "Singular Value Decomposition (SVD)": compute_svd,
    "Cholesky Decomposition": compute_cholesky,
}


def initialize_session_state() -> None:
    """Create default Streamlit session values.

    Streamlit reruns the script whenever a widget changes. Session state lets
    us keep the current matrix and latest result visible across reruns.
    """
    if "current_matrix" not in st.session_state:
        st.session_state.current_matrix = np.eye(3)

    if "latest_result" not in st.session_state:
        st.session_state.latest_result = None


def render_matrix_input(rows: int, columns: int) -> np.ndarray:
    """Render manual matrix input and return it as a NumPy array."""
    st.subheader("Manual Matrix Input")
    st.caption("Edit the cells below. Every value must be numeric.")

    default_data = pd.DataFrame(
        np.eye(rows, columns),
        columns=[f"Column {index + 1}" for index in range(columns)],
    )

    edited_dataframe = st.data_editor(
        default_data,
        use_container_width=True,
        num_rows="fixed",
        key=f"manual_{rows}_{columns}",
    )

    matrix = dataframe_to_matrix(edited_dataframe)
    st.session_state.current_matrix = matrix
    return matrix


def render_uploaded_matrix() -> np.ndarray | None:
    """Render CSV upload and return the uploaded matrix if available."""
    st.subheader("CSV Upload")
    uploaded_file = st.file_uploader(
        "Upload a CSV file without text labels",
        type=["csv"],
    )

    if uploaded_file is None:
        return None

    dataframe = pd.read_csv(uploaded_file, header=None)
    st.write("Uploaded CSV preview")
    st.dataframe(dataframe, use_container_width=True)
    matrix = dataframe_to_matrix(dataframe)
    st.session_state.current_matrix = matrix
    return matrix


def render_results(original_matrix: np.ndarray, result: dict) -> None:
    """Display decomposition output, heatmaps, downloads, and verification."""
    st.header("Results")
    st.success(f"{result['name']} computed successfully.")

    with st.expander("Step-by-step explanation", expanded=True):
        st.write(result["explanation"])

    st.subheader("Original Matrix A")
    st.dataframe(matrix_to_dataframe(original_matrix), use_container_width=True)
    st.pyplot(plot_heatmap(original_matrix, "Original Matrix A"))

    st.subheader("Decomposed Matrices")
    for matrix_name, matrix_value in result["matrices"].items():
        st.markdown(f"**{matrix_name}**")
        st.dataframe(matrix_to_dataframe(matrix_value), use_container_width=True)

        if matrix_value.ndim == 2 and matrix_value.size <= 100:
            st.pyplot(plot_heatmap(matrix_value, matrix_name))

        st.download_button(
            label=f"Download {matrix_name} as CSV",
            data=matrix_to_csv_bytes(matrix_value),
            file_name=f"{matrix_name.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

    st.subheader("Reconstruction Verification")
    reconstructed = result["reconstruction"]
    error = reconstruction_error(original_matrix, reconstructed)
    is_close = is_reconstruction_close(original_matrix, reconstructed)

    st.metric("Reconstruction error ||A - reconstructed A||", f"{error:.8f}")

    if is_close:
        st.success("Verification passed: reconstructed matrix is close to A.")
    else:
        st.warning(
            "Verification warning: reconstruction is not close to A. "
            "This can happen because of numerical precision or matrix properties."
        )


def main() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="Matrix Decomposition Visualizer",
        page_icon="M",
        layout="wide",
    )
    initialize_session_state()

    st.title("Matrix Decomposition Visualizer")
    st.write(
        "Explore LU, QR, Eigenvalue, SVD, and Cholesky decompositions using "
        "manual input, CSV upload, or random matrices."
    )

    with st.sidebar:
        st.header("Controls")
        rows = st.number_input("Rows", min_value=1, max_value=10, value=3, step=1)
        columns = st.number_input(
            "Columns",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
        )

        method = st.selectbox(
            "Decomposition method",
            options=list(DECOMPOSITION_FUNCTIONS.keys()),
        )

        input_mode = st.radio(
            "Matrix input mode",
            options=["Manual input", "CSV upload", "Random matrix"],
        )

        random_seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=9999,
            value=42,
            step=1,
        )

        use_positive_definite = st.checkbox(
            "Generate positive definite matrix",
            value=False,
            help="Useful for testing Cholesky decomposition.",
        )

    matrix = st.session_state.current_matrix
    input_tab, guidance_tab = st.tabs(["Matrix Input", "Method Guidance"])

    with input_tab:
        try:
            if input_mode == "Manual input":
                matrix = render_matrix_input(int(rows), int(columns))
            elif input_mode == "CSV upload":
                matrix = render_uploaded_matrix()
            else:
                if use_positive_definite:
                    matrix = make_positive_definite_matrix(int(rows), int(random_seed))
                else:
                    matrix = make_random_matrix(
                        int(rows),
                        int(columns),
                        seed=int(random_seed),
                    )
                st.session_state.current_matrix = matrix
                st.subheader("Generated Random Matrix")
                st.dataframe(matrix_to_dataframe(matrix), use_container_width=True)
        except ValueError as exc:
            st.error(str(exc))

    with guidance_tab:
        st.markdown(
            """
            **LU**: square matrices only. Useful for solving linear systems.

            **QR**: square or rectangular matrices. Useful for least squares.

            **Eigenvalue**: square matrices only. Useful for PCA and stability analysis.

            **SVD**: square or rectangular matrices. Useful for PCA and dimensionality reduction.

            **Cholesky**: square, symmetric, positive definite matrices. Useful for covariance matrices.
            """
        )

    if st.button("Compute Decomposition", type="primary"):
        try:
            validate_numeric_matrix(matrix)
            decomposition_function = DECOMPOSITION_FUNCTIONS[method]
            result = decomposition_function(matrix)
            st.session_state.latest_result = result
            render_results(matrix, result)
        except ValueError as exc:
            st.error(str(exc))
        except np.linalg.LinAlgError as exc:
            st.error(f"Numerical linear algebra error: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
    elif st.session_state.latest_result is not None:
        render_results(st.session_state.current_matrix, st.session_state.latest_result)


if __name__ == "__main__":
    main()
