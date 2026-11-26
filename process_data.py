import mne
import time
import pickle
import numpy as np
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from moabb.datasets import Dreyer2023A

# Cross-file import for the parallel worker function
from processing import process_subject, emg_weights, eog_weights
from AWCCR import AWCCR
from CCA import CCA
from ICA import MNE_ICA
from Filtering import Temporal

if __name__ == '__main__':
    SEED = 42
    np.random.seed(SEED)

    eeg_epochs = np.load('./EEGdenoiseNet/data/EEG_all_epochs.npy')
    emg_epochs = np.load('./EEGdenoiseNet/data/EMG_all_epochs.npy')
    eog_epochs = np.load('./EEGdenoiseNet/data/EOG_all_epochs.npy')

    emg_epochs = resample_poly(emg_epochs, 256, 256, axis=-1)
    eog_epochs = resample_poly(eog_epochs, 256, 256, axis=-1)

    print(f'EMG epochs shape: {emg_epochs.shape}')
    print(f'EOG epochs shape: {eog_epochs.shape}')

    # Necessary to change the data folder for the one inside the project
    mne.set_config(key='MNE_DATASETS_DREYER2023A_PATH', value='EEG_DATA')

    dataset = Dreyer2023A()
    data = dataset.get_data(subjects=[x + 1 for x in range(10)])
    channels = data[1]['0']['0R1acquisition'].pick('eeg').ch_names

    emg_w = emg_weights(channels)
    eog_w = eog_weights(channels)

    techs = {'CCA':CCA(), 'AWCCR':AWCCR(), 'MNE_ICA':MNE_ICA(), 'None': Temporal()}

    start_time = time.time()

    try:
        with open(f'resultados_{SEED}.pkl', 'rb') as f:
            resultados = pickle.load(f)
        print("Dictionary successfully loaded")
    except FileNotFoundError:
        resultados = {}
        print("Initializing a new dictionary")

    # Filter out subjects that have already been processed
    subjects_to_process = [subj for subj in data.keys() if subj not in resultados.keys()]

    # Execute in parallel
    results_list = Parallel(n_jobs=-1, backend='loky')(
        delayed(process_subject)(subj, data[subj], emg_epochs, eog_epochs, emg_w, eog_w, techs)
        for subj in subjects_to_process
    )

    # Merge results
    for subj, subj_results in results_list:
        resultados[subj] = subj_results

    try:
        with open(f'resultados_{SEED}.pkl', 'wb') as f:
            pickle.dump(resultados, f)
    except Exception as e:
        print(f"Error saving the results: {e}")

    delta = time.time() - start_time
    print(f'Time elapsed: {delta//3600:.0f}h {(delta%3600)//60:.0f}min {delta%60:.0f}s')