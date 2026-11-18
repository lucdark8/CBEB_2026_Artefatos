import time
import pickle
import numpy as np
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from moabb.datasets import BNCI2014_001

# Cross-file import for the parallel worker function
from processing import process_subject, emg_weights, eog_weights

if __name__ == '__main__':
    SEED = 1
    np.random.seed(SEED)

    eeg_epochs = np.load('./EEGdenoiseNet/data/EEG_all_epochs.npy')
    emg_epochs = np.load('./EEGdenoiseNet/data/EMG_all_epochs.npy')
    eog_epochs = np.load('./EEGdenoiseNet/data/EOG_all_epochs.npy')

    emg_epochs = resample_poly(emg_epochs, 256, 256, axis=-1)
    eog_epochs = resample_poly(eog_epochs, 256, 256, axis=-1)

    print(f'EMG epochs shape: {emg_epochs.shape}')
    print(f'EOG epochs shape: {eog_epochs.shape}')

    dataset = BNCI2014_001()  # 2014_001 = IV-2a; 2014_004 = IV-2b
    data = dataset.get_data()
    channels = data[1]['0train']['0'].pick('eeg').ch_names

    emg_w = emg_weights(channels)
    eog_w = eog_weights(channels)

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
        delayed(process_subject)(subj, data[subj], emg_epochs, eog_epochs, emg_w, eog_w)
        for subj in subjects_to_process
    )

    # Merge results
    for subj, subj_results in results_list:
        resultados[subj] = subj_results

    try:
        # 1-(3,3), 2-(2.5, 3), 3-(2, 3), 4-(3, 2.5), 5-(3, 2), 6-(2.5,2.5), 7-(2.5,2), 8-(2, 2.5), 9-(2.5, 2.5)
        with open(f'resultados_{SEED}_4.pkl', 'wb') as f:
            pickle.dump(resultados, f)
    except Exception as e:
        print(f"Error saving the results: {e}")

    delta = time.time() - start_time
    print(f'Time elapsed: {delta//3600:.0f}h {(delta%3600)//60:.0f}min {delta%60:.0f}s')