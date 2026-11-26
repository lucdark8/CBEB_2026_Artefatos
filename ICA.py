from mne.preprocessing import ICA
from mne_icalabel import label_components

class MNE_ICA():
  def __init__(self):
    return


  def fit(self, X,y=None):
    self.ica = ICA(max_iter="auto", method="infomax", random_state=42, fit_params=dict(extended=True), n_components=None)
    eeg_signal = X.copy().load_data().filter(l_freq=1.0, h_freq=100.0, picks='eeg', method='iir', iir_params=dict(order=2, ftype='butter'))
    self.ica.fit(eeg_signal)
    ica_labels = label_components(eeg_signal.set_eeg_reference('average'), self.ica, method="iclabel")

    to_exclude = []
    for j, (label, probas) in enumerate(zip(ica_labels['labels'], ica_labels['y_pred_proba'])):

        if label != 'brain' and probas > 0.70:
            to_exclude.append(j)

    self.ica.exclude = to_exclude
    return self

  def transform(self, X,y=None):
    return self.ica.apply(X).get_data()

  def fit_transform(self, X, y=None):
    return self.fit(X).transform(X)