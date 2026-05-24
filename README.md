# Matrix Decomposition Visualizer using Python & Streamlit

An interactive beginner-friendly Streamlit application for exploring matrix
decomposition methods used in quantitative finance, numerical computing, and
data science.

## Features

- Manual matrix input with editable table cells
- CSV upload for matrix data
- Random matrix generator
- Positive definite matrix generator for Cholesky testing
- LU decomposition using `scipy.linalg.lu`
- QR decomposition using `numpy.linalg.qr`
- Eigenvalue decomposition using `numpy.linalg.eig`
- Singular Value Decomposition using `numpy.linalg.svd`
- Cholesky decomposition using `numpy.linalg.cholesky`
- Matrix validation and friendly error messages
- Reconstruction verification
- Heatmap visualizations
- CSV downloads for decomposed matrices
- Beginner-readable modular code

## Tech Stack

- Python: core programming language
- Streamlit: interactive web application framework
- NumPy: matrix operations and linear algebra
- SciPy: LU decomposition
- Pandas: CSV reading and table display
- Matplotlib: plotting foundation
- Seaborn: heatmap visualization

## Folder Structure

```text
matrix-decomposition-app/
|
├── app.py
├── decomposition/
|   ├── __init__.py
|   ├── lu.py
|   ├── qr.py
|   ├── eigen.py
|   ├── svd.py
|   └── cholesky.py
├── utils/
|   ├── __init__.py
|   ├── validators.py
|   ├── helpers.py
|   └── visualizations.py
├── assets/
|   └── screenshots/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Streamlit Community Cloud Deployment

If dependency installation fails on Streamlit Community Cloud with packages like
Pillow, NumPy, SciPy, or Matplotlib building from source, check the Python
version selected for the app.

Recommended deployment settings:

- Main file path: `app.py`
- Python version: `3.12`
- Dependency file: `requirements.txt`

Streamlit Community Cloud sets the Python version from the app's deployment
settings, not from `requirements.txt`. If the app is already deployed with the
wrong Python version, delete and redeploy the app, then choose Python `3.12` in
Advanced settings before deploying.

## Run the App

```bash
streamlit run app.py
```

The app will open in your browser, usually at:

```text
http://localhost:8501
```

## Screenshots

Add final screenshots in `assets/screenshots/`.

Suggested screenshots:

- `home.png`: main app page
- `manual-input.png`: manual matrix input
- `csv-upload.png`: CSV upload preview
- `lu-results.png`: LU decomposition results
- `svd-heatmap.png`: SVD heatmap output
- `error-handling.png`: example validation error

## Decomposition Explanations

### LU Decomposition

LU factorizes a square matrix into lower and upper triangular matrices. SciPy
also returns a permutation matrix:

```text
A = P @ L @ U
```

LU is useful for solving linear systems efficiently.

### QR Decomposition

QR factorizes a matrix into:

```text
A = Q @ R
```

`Q` has orthonormal columns and `R` is upper triangular. QR is useful for
least-squares regression and numerical optimization.

### Eigenvalue Decomposition

Eigenvalue decomposition expresses a square matrix as:

```text
A = V @ D @ inverse(V)
```

It is important in PCA, factor models, stability analysis, and dimensionality
reduction.

### Singular Value Decomposition

SVD factorizes a matrix into:

```text
A = U @ Sigma @ Vt
```

SVD is robust and works for rectangular matrices. It is widely used in PCA,
noise reduction, compression, and risk modeling.

### Cholesky Decomposition

Cholesky factorizes a symmetric positive definite matrix:

```text
A = L @ L.T
```

In finance, covariance matrices are often decomposed with Cholesky for
Monte Carlo simulation.

## Example Matrices

### Square matrix for LU, QR, Eigen, and SVD

```text
4, 2, 1
2, 5, 3
1, 3, 6
```

### Rectangular matrix for QR and SVD

```text
1, 2, 3
4, 5, 6
```

### Positive definite matrix for Cholesky

```text
4, 2
2, 3
```

### Invalid Cholesky example

```text
1, 2
3, 4
```

This matrix is not symmetric, so Cholesky should show a validation error.

## Quant Finance Context

Matrix decomposition appears frequently in quantitative finance:

- Quant trading: factor models and signal dimensionality reduction
- PCA: extracting dominant drivers from asset returns
- Risk models: covariance matrix analysis and factor exposure modeling
- Monte Carlo simulation: Cholesky decomposition creates correlated random shocks
- Portfolio optimization: linear algebra supports covariance estimation and optimization

## Validation Rules

- LU requires a square matrix
- QR supports square and rectangular matrices
- Eigenvalue decomposition requires a square matrix
- SVD supports most square and rectangular matrices
- Cholesky requires a square, symmetric, positive definite matrix
- All methods require numeric, finite values

## Future Improvements

- Add automated unit tests with `pytest`
- Add PCA as a separate page
- Add condition number diagnostics
- Add export of a full report as PDF
- Add larger matrix support with pagination
- Add educational animations for each decomposition
