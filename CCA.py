import numpy as np
from scipy.linalg import pinv, eig

def apply_cca(X):
    """
    Applies BSS-CCA directly using the formulation from Equation (5) of the paper.
    Assumes X is full-rank (e.g., prior to spatial filtering).

    Parameters:
    X : ndarray, shape (Channels, Time)
        The 2D EEG data array.

    Returns:
    Z : ndarray, shape (Channels, Time)
        The CCA source components, sorted by descending autocorrelation.
    W_x : ndarray, shape (Channels, Channels)
        The demixing weight matrix.
    rho_sorted : ndarray, shape (Channels,)
        The canonical correlation coefficients (autocorrelation indices).
    """
    channels, time_points = X.shape

    # 1. Mean-center the data (Crucial for covariance calculations)
    X_centered = X - np.mean(X, axis=1, keepdims=True)

    # 2. Create the current and 1-sample delayed datasets
    X_t = X_centered[:, :-1]
    Y_t = X_centered[:, 1:]

    # 3. Compute auto-covariance and cross-covariance matrices
    Cxx = np.cov(X_t)
    Cyy = np.cov(Y_t)

    # Calculate cross-covariance
    Cxy = np.cov(X_t, Y_t)[0:channels, channels:]
    Cyx = Cxy.T

    # 4. Formulate the single matrix M as described in Equation (5)
    # M = (Cxx^-1) * Cxy * (Cyy^-1) * Cyx
    Cxx_inv = pinv(Cxx)
    Cyy_inv = pinv(Cyy)

    M = Cxx_inv @ Cxy @ Cyy_inv @ Cyx

    # 5. Solve the standard Eigenvalue Problem
    # We use eig instead of eigh because M is not strictly symmetric
    eigenvalues, eigenvectors = eig(M)

    # 6. Clean up numerical artifacts
    # Standard eig can return tiny imaginary parts due to precision limits; discard them
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)

    # Convert eigenvalues (rho^2) to correlation coefficients (rho)
    rho = np.sqrt(np.maximum(eigenvalues, 0))

    # 7. Sort components by autocorrelation (rho) in descending order
    sort_idx = np.argsort(rho)[::-1]
    rho_sorted = rho[sort_idx]
    W_x = eigenvectors[:, sort_idx]

    # 8. Project the original data into the CCA source space
    Z = W_x.T @ X

    return Z, W_x, rho_sorted

def reconstruct_clean_eeg(Z, W_x, components_to_remove):
    """
    Zeros out artifact components and reconstructs the cleaned EEG.
    """
    Z_clean = Z.copy()

    # Set the rows corresponding to artifact components to zero
    for comp in components_to_remove:
        Z_clean[comp, :] = 0

    # The mixing matrix A is the inverse of the demixing matrix transposed
    A_clean = pinv(W_x.T)

    # Reconstruct the signal
    X_clean = A_clean @ Z_clean

    return X_clean

class CCA():
  def __init__(self, n_components_to_remove=2):
    self.n_components_to_remove = n_components_to_remove
    self.components_to_remove = None
    self.Z = None
    self.W_x = None

  def fit(self, X, y=None):
    try:
        # Extract the 3D array [trials, channels, samples]
        # using copy=True to ensure we don't accidentally mutate the original data
        eeg_data = X.get_data().copy()
    except AttributeError:
        print("Error: Input needs to be an instance of an MNE Epochs object.")
        return None

    n_channels, n_samples = eeg_data.shape
    clean_eeg = np.zeros_like(eeg_data)

    # Identify which components to remove.
    # Since CCA sorts them descending, the artifacts are at the very end.
    components_to_remove = list(range(n_channels - self.n_components_to_remove, n_channels))

    # 1. Run BSS-CCA
    Z, W_x, _ = apply_cca(eeg_data)

    self.components_to_remove = components_to_remove
    self.Z = Z
    self.W_x = W_x

    return self

  def transform(self, X, y=None):
    # Reconstruct the trial without the artifact components
    clean_eeg = reconstruct_clean_eeg(self.Z, self.W_x, self.components_to_remove)

    # Return a new MNE object with the cleaned data safely injected
    # X_clean = X.copy()
    # X_clean._data = clean_eeg

    return clean_eeg

  def fit_transform(self, X, y=None):
    self.fit(X)
    return self.transform(X)