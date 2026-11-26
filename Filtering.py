import mne

class Temporal():
  def __init__(self):
      return

  def fit(self, X, y=None):
    try:
        # Extract the 3D array [trials, channels, samples]
        # using copy=True to ensure we don't accidentally mutate the original data
        eeg_data = X.get_data().copy()
    except AttributeError:
        print("Error: Input needs to be an instance of an MNE Epochs object.")
        return None

    return eeg_data

  def transform(self, X, y=None):
    # Reconstruct the trial without the artifact components
    clean_eeg = X.get_data().copy()

    return clean_eeg

  def fit_transform(self, X, y=None):
    self.fit(X)
    return self.transform(X)