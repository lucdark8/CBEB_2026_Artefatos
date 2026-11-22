import numpy as np
from scipy.signal import welch
from metrics import classifier_metrics

def closest_power_of_2(n):
  n = int(n)
  if n <= 0: return 1
  # (n-1).bit_length() gives the power required
  return 1 << (n - 1).bit_length()

def renyi_entropy(data):
  """
  Computes the Rényi entropy (order 2) of a given dataset, which measures the
  uncertainty or complexity of the probability distribution.

  Parameters:
  -----------
  data : ndarray
      Input data array (1D or 2D). For 2D arrays, entropy is calculated per row.

  Returns:
  --------
  renyi : float or ndarray
      Rényi entropy value(s). For 2D input, returns array of entropies per row.

  Notes:
  ------
  - Uses base 2 logarithm (results in bits)
  - Order α=2 (quadratic entropy), which is sensitive to peaked distributions
  - Binned probability distribution with 50 bins
  """

  # Create normalized histogram (empirical probability distribution)
  hist, _ = np.histogram(data, bins=50)
  hist = hist / hist.sum()  # Normalize to probabilities

  # Compute Rényi entropy: -log2(∑p_i²)
  renyi = -np.log2(np.sum(hist**2))

  return renyi

def freq_features(epochs, label):
  sfreq = epochs.info['sfreq']
  epochs_np = epochs.copy().crop(tmin=1.25).get_data()

  freqs, psd = welch(epochs_np, fs=sfreq)
  freqs_band = np.where((freqs <= 30) & (freqs >= 8))
  freqs_alpha = np.where((freqs <= 12) & (freqs >= 8))
  freqs_beta = np.where((freqs <= 30) & (freqs >= 13))

  # Power from alpha and beta bands
  pow_band = psd[:, :, freqs_band].mean(-1)[:, :, -1]
  pow_alpha = psd[:, :, freqs_alpha].mean(-1)[:, :, -1]
  pow_beta = psd[:, :, freqs_beta].mean(-1)[:, :, -1]

  # Normalize to the bandwidth power
  pow_alpha /= pow_band
  pow_beta /= pow_band

  if label:
    labels = np.ones((epochs_np.shape[0], 1))
  else:
    labels = np.zeros((epochs_np.shape[0], 1))

  features = np.concatenate([pow_alpha, pow_beta, labels], axis=-1)

  return features

def get_features(epoched):
  left = epoched['left_hand'].copy()
  right = epoched['right_hand'].copy()

  features_left = freq_features(left, 0)
  features_right = freq_features(right, 1)

  features_run = np.concatenate((features_left, features_right), axis=-0)

  return features_run

def classifier_validation(classifier, test_data):
  clf_accuracy = np.zeros(4)
  clf_recall = np.zeros(4)
  clf_precision = np.zeros(4)

  for fold in range(4):
    start = 40 * fold
    end = 40 * (fold + 1)
    X_test = test_data[start:end, :-1]
    y_test = test_data[start:end, -1]

    acc, recall, precision = classifier_metrics(classifier, X_test, y_test)
    clf_accuracy[fold] = acc
    clf_recall[fold] = recall
    clf_precision[fold] = precision

  results = {'Accuracy': clf_accuracy.mean(), 'Recall': clf_recall.mean(), 'Precision': clf_precision.mean()}

  return results