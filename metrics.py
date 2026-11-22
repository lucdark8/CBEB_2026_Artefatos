import numpy as np
from scipy.signal import welch
from sklearn.metrics import accuracy_score, recall_score, precision_score

def temporal_rrmse(clean_signal, recon_signal):
    """
    Calculates the Temporal Relative Root Mean Square Error (RRMSE).

    Parameters:
    clean_signal (numpy.ndarray): The ground-truth clean EEG array (1D).
    recon_signal (numpy.ndarray): The EEG array after artifact removal (1D).

    Returns:
    float: The temporal RRMSE value.
    """
    # Calculate the error between the clean and reconstructed signal
    error_signal = clean_signal - recon_signal

    # Calculate the RMS of the error
    rms_error = np.sqrt(np.mean(error_signal**2))

    # Calculate the RMS of the ground-truth clean signal
    rms_clean = np.sqrt(np.mean(clean_signal**2))

    # Protect against division by zero in case of absolute silence
    if rms_clean == 0:
        return np.inf

    return rms_error / rms_clean

def spectral_rrmse(clean_signal, recon_signal, fs=250, f_band=[0.5, 100]):
    """
    Calculates the Spectral RRMSE focusing strictly on a specific frequency band.

    Parameters:
    clean_signal (numpy.ndarray): The ground-truth clean EEG array (1D).
    recon_signal (numpy.ndarray): The EEG array after artifact removal (1D).
    fs (int/float): The sampling frequency (e.g., 250 Hz).
    f_band (list): The frequency band of interest [min_freq, max_freq].

    Returns:
    float: The spectral RRMSE value for the specified band.
    """
    # 1. Calculate the Power Spectral Density (PSD) using Welch's method
    # nperseg is set to fs for a frequency resolution of 1 Hz per bin
    freqs, psd_clean = welch(clean_signal, fs=fs, nperseg=int(fs),axis=-1)
    _, psd_recon = welch(recon_signal, fs=fs, nperseg=int(fs),axis=-1)

    asd_clean = np.sqrt(psd_clean)
    asd_recon = np.sqrt(psd_recon)

    # 2. Find the indices of the frequency bins that fall within our target band
    band_indices = np.where((freqs >= f_band[0]) & (freqs <= f_band[1]))[0]

    # 3. Extract only the spectral power within the target band
    asd_clean_band = asd_clean[:,band_indices]
    asd_recon_band = asd_recon[:,band_indices]

    # 4. Calculate RRMSE on these spectral arrays
    error_asd = asd_clean_band - asd_recon_band

    rms_error_asd = np.sqrt(np.mean(error_asd**2))
    rms_clean_asd = np.sqrt(np.mean(asd_clean_band**2))

    if rms_clean_asd == 0:
        return np.inf

    return rms_error_asd / rms_clean_asd

def classifier_metrics(classifier, X_test, y_test):
    y_pred = classifier.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)

    return acc, recall, precision
