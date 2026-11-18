import pywt
import numpy as np
from scipy import stats
from scipy.linalg import svd
from sklearn.base import BaseEstimator, TransformerMixin

# Cross-file imports
from utils import renyi_entropy, closest_power_of_2

def swt_artifact_selection(eeg_data, wavedec_level=5, wavelet='db4', kurtosis_thr=3, renyi_thr=2.5):
    """
    Identifies critical wavelet coefficients (WCs) in EEG signals using kurtosis and Rényi entropy criteria.
    Critical WCs represent signal components with non-Gaussian distributions or high complexity.

    Parameters:
    -----------
    eeg_data : ndarray
        Input EEG signal in time domain (shape: [channels, samples])
    wavedec_level : int, optional (default=5)
        Number of wavelet decomposition levels
    wavelet : str, optional (default='db4')
        Wavelet type (e.g., 'db4' for Daubechies-4)
    kurtosis_thr : float, optional (default=1)
        Threshold for kurtosis-based filtering
    renyi_thr : float, optional (default=1)
        Threshold for Rényi entropy-based filtering

    Returns:
    --------
    wcs : list of ndarrays
        Wavelet coefficients for all frequency bands
    wc_masks : list of ndarrays
        Binary masks indicating critical WCs (True=critical)
    """

    # 1. Wavelet decomposition - transforms EEG signal into time-frequency representation
    wcs = pywt.swt(eeg_data, wavelet, level=wavedec_level, axis=-1, trim_approx=True)
    wc_masks = []
    selected_wcs = []

    # 2. Process each frequency band's coefficients
    for wc in wcs:
        # Kurtosis test: detects non-Gaussian components (peaks/heavy tails)
        kurtosis_test = np.abs(stats.kurtosis(wc, axis=-1)) > kurtosis_thr

        # Rényi entropy test: measures signal complexity
        renyi_test = np.apply_along_axis(renyi_entropy, -1, wc) > renyi_thr

        # Combine tests (OR operation) to identify artifactual components
        artifacts = np.logical_or(kurtosis_test, renyi_test)

        # Apply mask to extract artifactual WCs (multiply by 1 to convert boolean to 0/1)
        artifacts_wc = wc * (np.expand_dims(artifacts, -1) * 1)

        # Create binary mask (True where coefficients are artifactual)
        wc_masks.append((artifacts_wc != 0).all(axis=-1))

        # Store filtered WCs
        selected_wcs.append(artifacts_wc)

    return wcs, wc_masks

def cobec(X, C=1, max_iter=100, tol=1e-6):
    """
    Common Orthogonal Basis Extraction (COBEC) algorithm, optimized for AWCCR.

    Parameters:
    -----------
    eeg_data : ndarray
        Input EEG signal in time domain (shape: [samples, channels])
    C : int, optional (default=1)
        Number of common basis vectors to extract. For AWCCR, this is fixed to 1.
    max_iter : int, optional (default=100)
        Maximum number of iterations for the alternating least squares optimization.
    tol : float, optional (default=1e-6)
        Convergence tolerance based on the change in the basis vector.

    Returns:
    --------
    S_bar : ndarray, shape (L, C)
        The extracted common basis vector(s) representing the artifact.
    """
    L, N = X.shape

    # Step 1: QR Decomposition.
    # Since each group is a single channel vector, this is equivalent to L2 normalization.
    norms = np.linalg.norm(X, axis=0, keepdims=True)
    norms[norms == 0] = 1e-12 # Prevent division by zero
    Q = X / norms

    # Step 2: Initialize Z randomly.
    # For N channels and C common components, Z has shape (N, C).
    Z = np.random.randn(N, C)

    S_bar_old = np.zeros((L, C))

    # Step 3: Iterate until converged
    for _ in range(max_iter):

        # Step 4: Calculate G = sum(Q_n * Z_n)
        # Vectorized as a matrix multiplication: (L, N) @ (N, C) -> (L, C)
        G = Q @ Z

        # Step 5: Truncated SVD of G to find S_bar
        U, _, Vt = svd(G, full_matrices=False)

        # Keep only the top C components (tSVD)
        U_c = U[:, :C]
        Vt_c = Vt[:C, :]

        S_bar = U_c @ Vt_c

        # Convergence check
        if np.linalg.norm(S_bar - S_bar_old) < tol:
            break

        S_bar_old = S_bar.copy()

        # Step 6: Update Z_n = Q_n^T * S_bar
        # Vectorized as a matrix multiplication: (N, L) @ (L, C) -> (N, C)
        Z = Q.T @ S_bar

    return S_bar

def apply_ccr(data):
    """
    Applies the Common Component Rejection (CCR) to a multi-channel signal.

    Parameters:
    -----------
    data : ndarray, shape (N, L)
        Input data array (Channels x Samples).

    Returns:
    --------
    cleaned_data : ndarray, shape (N, L)
        The individual subspace (data with the common artifact component removed).
    """
    # Transpose to (Samples, Channels) to match COBEC mathematical notation
    X = data.T

    # Extract the single common basis vector (the artifact)
    S_bar = cobec(X, C=1)

    S_bar = S_bar / np.linalg.norm(S_bar)

    # Calculate the common subspace: X_bar = S_bar * (X^T * S_bar)^T
    # Note: X^T @ S_bar yields the projection coefficients for each channel
    projection_coeffs = X.T @ S_bar
    X_bar = S_bar @ projection_coeffs.T

    # Subtract common subspace (artifact) from original data to get individual subspace
    X_tilde = X - X_bar

    # Transpose back to (Channels, Samples)
    return X_tilde.T

def ccr_application(wcs, wcs_masks, trials_thr=0.2, kurtosis_thr=1.5, renyi_thr=1.5, wavedec_level=4, wavelet='db4', fs=512):
    """
    Processes wavelet coefficients (WCs) to identify and remove artifactual components using ICA and statistical tests.
    Returns reconstructed EEG signal after artifact removal.

    Parameters:
    -----------
    wcs : list of ndarrays
        Wavelet coefficients from previous decomposition
    wcs_masks : list of ndarrays
        Binary masks indicating critical coefficients (True=critical)
    trials_thr : float, optional (default=0.2)
        Threshold for rejecting components (percentage of windows exceeding thresholds)
    kurtosis_thr : float, optional (default=1.5)
        Threshold for kurtosis-based artifact detection
    renyi_thr : float, optional (default=1.5)
        Threshold for Rényi entropy-based artifact detection
    wavedec_level : int, optional (default=4)
        Number of wavelet decomposition levels
    wavelet : str, optional (default='db4')
        Wavelet type for reconstruction
    fs : int, optional (default=512)
        Sampling frequency (Hz)

    Returns:
    --------
    awica_eeg : ndarray
        Reconstructed EEG signal after artifact removal
    """

    # Calculate effective frequencies for each decomposition level
    effective_frequencies = [int(closest_power_of_2(fs)/(2**x)) for x in range(wavedec_level, 0, -1)]
    effective_frequencies = [effective_frequencies[0]] + effective_frequencies
    selected_wics = []

    # Process each frequency band
    for freq_idx, all_wcs in enumerate(wcs):
        if freq_idx == 0:
            selected_wics.append(all_wcs)
            continue

        # Skip processing if no artifactual WCs in this band
        if not np.any(wcs_masks[freq_idx]):
            selected_wics.append(all_wcs)
            continue

        # Extract only artifactual WCs for CCR processing
        artifactual_wc = all_wcs[wcs_masks[freq_idx]].copy()

        if artifactual_wc.shape[0] == 1:
          selected_wics.append(all_wcs)
          continue

        u = np.mean(all_wcs[wcs_masks[freq_idx]], axis=-1, keepdims=True)
        artifactual_wc -= u

        # Apply CCR algorithm in the artifactual WCs
        clean_wc = apply_ccr(artifactual_wc)

        clean_wc += u

        # Substitute the artifactual WC by the clean WC
        all_wcs[wcs_masks[freq_idx]] = clean_wc
        selected_wics.append(all_wcs)

    # Final EEG reconstruction using inverse stationary wavelet transform
    cleaned_eeg = pywt.iswt(selected_wics, wavelet, axis=-1)
    return cleaned_eeg

def pad_to_level(data, level, axis=-1):
    """
    Pads the data along the specified axis so its length is a multiple of 2**level.
    Uses 'symmetric' padding to prevent high-frequency edge artifacts in DWT/SWT.
    """
    original_length = data.shape[axis]
    multiple = 2 ** level

    # Calculate how much padding is needed
    remainder = original_length % multiple
    if remainder == 0:
        return data, original_length

    pad_width = multiple - remainder

    # Create pad_widths tuples for np.pad (e.g., [(0,0), (0, pad_width)])
    pad_widths = [(0, 0)] * data.ndim
    pad_widths[axis] = (0, pad_width)  # Pad only at the end

    # Pad the array symmetrically
    padded_data = np.pad(data, pad_widths, mode='symmetric')

    return padded_data, original_length

def crop_to_original(data, original_length, axis=-1):
    """
    Crops the data back to its original length along the specified axis.
    """
    # Create a dynamic slice list (equivalent to data[..., :original_length])
    slices = [slice(None)] * data.ndim
    slices[axis] = slice(0, original_length)

    return data[tuple(slices)]

class AWCCR(BaseEstimator, TransformerMixin):
    def __init__(self, wavedec_level=5):
        """
        Parameters:
        wavedec_level : int
            The level of decomposition for the Stationary Wavelet Transform (SWT).
        """
        self.wavedec_level = wavedec_level

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        try:
            # Extract sampling frequency and the 3D array [trials, channels, samples]
            # using copy=True to ensure we don't accidentally mutate the original data
            fs = X.info['sfreq']
            eeg_data = X.get_data().copy()
        except AttributeError:
            print("Error: Input needs to be an instance of an MNE Epochs object.")
            return None

        n_channels, n_samples = eeg_data.shape
        clean_eeg = np.zeros_like(eeg_data)

        # 1. Pad the data to satisfy the SWT mathematical constraint
        padded_signal, orig_len = pad_to_level(eeg_data, self.wavedec_level)

        # 2. Compute the wavelet coefficients and artifact masks strictly for this trial
        wcs, wc_masks = swt_artifact_selection(
            padded_signal,
            wavedec_level=self.wavedec_level
        )

        # 3. Apply Common Component Rejection to reconstruct the cleaned, padded trial
        clean_signal_padded = ccr_application(
            wcs,
            wc_masks,
            fs=fs,
            wavedec_level=self.wavedec_level
        )

        # 4. Crop the padding off to return to the original time series length
        clean_eeg = crop_to_original(clean_signal_padded, orig_len)

        # Return a new MNE Epochs object with the cleaned data safely injected
        # X_clean = X.copy()
        # X_clean._data = clean_eeg

        return clean_eeg

    def fit_transform(self, X, y=None):
        self.fit(X)
        return self.transform(X)