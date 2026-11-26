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