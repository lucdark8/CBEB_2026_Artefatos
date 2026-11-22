import time
import numpy as np
import mne

from metrics import temporal_rrmse, spectral_rrmse
from utils import get_features, classifier_validation
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

def emg_weights(channels):
    # 1. Define the initial relative spatial decay weights
    weight_map = {
        # Frontal row (Closest to Fp area)
        'Fz': 0.4729,
        'F3': 0.3837, 'F4': 0.3837,

        # Fronto-central row
        'FC5': 0.3152, 'FC6': 0.3152,
        'FC3': 0.3330, 'FC4': 0.3330,
        'FC1': 0.3358, 'FC2': 0.3358,
        'FCz': 0.3252,

        # Central motor-strip row
        'C5': 0.1912, 'C3': 0.2078, 'C1': 0.2194, 'Cz': 0.2236, 'C2': 0.2194, 'C4': 0.2078, 'C6': 0.1912,

        # Centro-parietal row
        'CP5': 0.1205, 'CP3': 0.1369, 'CP1': 0.1450, 'CPz': 0.1538, 'CP2': 0.1450, 'CP4': 0.1369, 'CP6': 0.1205,

        # Parietal row (Lowest influence zone)
        'P3': 0.1128, 'Pz': 0.1057, 'P4': 0.1128
    }

    # 2. Construct the raw weight vector (w)
    w_raw = np.array([weight_map[ch] for ch in channels])

    # 3. Normalize the weights so their sum equals 1
    w_normalized = w_raw / np.sum(w_raw)

    # Reshape to a column vector (22, 1) for broadcasting
    emg_w = w_normalized.reshape(-1, 1)

    return emg_w

def eog_weights(channels):
    # 1. Define the initial relative spatial decay weights
    weight_map = {
        # Frontal row (Directly adjacent to the ocular dipole)
        'Fz': 0.6223,
        'F3': 0.5452, 'F4': 0.5452,

        # Fronto-central row (High residual EOG contamination)
        'FC1': 0.5010, 'FC2': 0.5010,
        'FC3': 0.4984, 'FC4': 0.4984,
        'FCz': 0.4909,
        'FC5': 0.4813, 'FC6': 0.4813,

        # Central motor-strip row (Still heavily influenced by volume conduction)
        'Cz': 0.3873,
        'C1': 0.3827, 'C2': 0.3827,
        'C3': 0.3697, 'C4': 0.3697,
        'C5': 0.3507, 'C6': 0.3507,

        # Centro-parietal row
        'CPz': 0.3055,
        'CP1': 0.2944, 'CP2': 0.2944,
        'CP3': 0.2838, 'CP4': 0.2838,
        'CP5': 0.2618, 'CP6': 0.2618,

        # Parietal row (Significantly higher baseline than EMG)
        'P3': 0.2511, 'P4': 0.2511,
        'Pz': 0.2410
    }

    # 2. Construct the raw weight vector (w)
    w_raw = np.array([weight_map[ch] for ch in channels])

    # 3. Normalize the weights so their sum equals 1
    w_normalized = w_raw / np.sum(w_raw)

    # Reshape to a column vector (22, 1) for broadcasting
    eog_w = w_normalized.reshape(-1, 1)

    return eog_w

def add_noise(noise_signal,artifact_noise, artifact_weights, onset, noise_len, target_SNR):
    # Apply spatial topography weights
    w_noise = artifact_noise.reshape(-1,1) @ artifact_weights.T

    # Define the 2-second target window in the raw signal
    idx_range = slice(onset, onset + noise_len)
    target_interval = noise_signal[:, idx_range]

    # Local Zero-Mean enforcement to prevent DC inflation
    target_ac = target_interval - np.mean(target_interval, axis=-1, keepdims=True)
    noise_ac = w_noise - np.mean(w_noise, axis=-1, keepdims=True)

    # True AC RMS Calculation
    rms_signal = np.sqrt(np.mean(target_ac**2))
    rms_noise = np.sqrt(np.mean(noise_ac**2))

    # Protect against division by zero (e.g., pure silence array)
    if rms_noise == 0:
        k = 0
    else:
        # SNR Scaling (Base 20 for amplitude)
        k = (rms_signal / rms_noise) * 10**(-target_SNR / 20.0)

    # Inject the scaled noise
    w_noise *= k
    noise_signal[:, idx_range] += w_noise.T
    return noise_signal

def contamination(raw_signal, emg_segments, emg_weights, eog_segments, eog_weights, n_noises, target_SNR=-7, fs=250, min_spacing_sec=1.0):
    """
    Contaminates a continuous EEG signal with a fixed number of weighted EMG/EOG noise bursts.

    Parameters:
        n_noises (int): The exact number of noise instances to inject.
    """
    noisy_signal = raw_signal.copy()
    n_channels, n_samples = raw_signal.shape

    # Noise parameters
    noise_len = int(2.0 * fs) # 2 seconds = 500 samples at 250Hz
    min_spacing_samples = int(min_spacing_sec * fs) # 1 second = 250 samples

    # L is the total footprint of a single artifact (noise + mandatory gap)
    L = noise_len + min_spacing_samples

    # 1. Timeline Validation
    # Calculate M: the total remaining "free" samples if we packed all noises tightly together
    M = n_samples - (n_noises * L)

    if M < 0:
        raise ValueError(f"Cannot fit {n_noises} noises with {min_spacing_sec}s spacing into a signal of {n_samples} samples.")

    # 2. Generate exactly `n_noises` non-overlapping onsets
    # We pick random positions within the "free space", sort them, and add the footprint offsets
    random_free_spaces = np.sort(np.random.randint(0, M + 1, n_noises))
    onsets_emg = random_free_spaces + np.arange(n_noises) * L

    random_free_spaces = np.sort(np.random.randint(0, M + 1, n_noises))
    onsets_eog = random_free_spaces + np.arange(n_noises) * L

    # 3. Inject noise at each onset using spatial weights
    artifact_mask = np.zeros(n_samples, dtype=int)

    for onset_idx in np.arange(n_noises):
        emg_noise = emg_segments[np.random.randint(0, len(emg_segments))]
        eog_noise = eog_segments[np.random.randint(0, len(eog_segments))]

        noisy_signal = add_noise(noisy_signal, emg_noise, emg_weights, onsets_emg[onset_idx], noise_len, target_SNR)
        noisy_signal = add_noise(noisy_signal, eog_noise, eog_weights, onsets_eog[onset_idx], noise_len, target_SNR)

        # Mark ground truth (1 = contaminated)
        onset = onsets_emg[onset_idx]
        idx_range = slice(onset, onset + noise_len)
        artifact_mask[idx_range] = 1

        onset = onsets_eog[onset_idx]
        idx_range = slice(onset, onset + noise_len)
        artifact_mask[idx_range] = 1

    return noisy_signal, artifact_mask

def process_subject(subj, subj_data, emg_epochs, eog_epochs, emg_w, eog_w, tech_dict):
    mne.set_log_level(verbose='WARNING')
    print(f'Processing subject {subj} data')
    subj_results = {}
    options = np.arange(eog_epochs.shape[0])

    for tech_name, tech in tech_dict.items():
        subj_results[tech_name] = {}
        for snr in range(-7, 3):
            train_data = np.zeros((1, 55))
            test_data = np.zeros((1, 55))
            subj_results[tech_name][f'{snr}dB'] = {'Time':{},'Temporal':{},'Spectral':{}}
            for run in subj_data['0'].keys():
                choice = np.random.choice(options, 24, replace=False)
                session = 'Session '+run[2]

                orig_mne = subj_data['0'][run].pick('eeg').resample(256)
                orig_sig = orig_mne.get_data()
                f_sample = orig_mne.info['sfreq']
                events, event_id = mne.events_from_annotations(orig_mne)

                emg_noise = emg_epochs[choice]
                eog_noise = eog_epochs[choice]

                noise_sig, _ = contamination(orig_sig, emg_noise, emg_w, eog_noise, eog_w, n_noises=24, target_SNR=snr,
                                             fs=f_sample)
                noise_mne = mne.io.RawArray(noise_sig, orig_mne.info).resample(256)

                start = time.time()
                tech_sig = tech.fit_transform(noise_mne)
                subj_results[tech_name][f'{snr}dB']['Time'][session] = time.time() - start
                subj_results[tech_name][f'{snr}dB']['Temporal'][session] = temporal_rrmse(orig_sig, tech_sig)
                subj_results[tech_name][f'{snr}dB']['Spectral'][session] = spectral_rrmse(orig_sig, tech_sig,
                                                                                             fs=f_sample)

                # Filtering
                tech_mne = mne.io.RawArray(tech_sig, orig_mne.info)
                tech_mne.filter(l_freq=4, h_freq=40) # Temporal filter
                tech_mne.set_eeg_reference() # Spatial filter

                # Segmentation
                tech_epoched = mne.Epochs(tech_mne,
                                          events=events,
                                          event_id=event_id,
                                          tmin=-0.5,      # 500 ms antes do evento
                                          tmax=5,       # 5 s após o evento
                                          baseline=(-0.5, 0.0),  # correção de linha de base
                                          preload=True,
                                        )

                # tech_epoched = tech_epoched.get_data() # Conversion to Numpy

                # Feature extraction
                features_run = get_features(tech_epoched)

                if 'acquisition' in run.lower():
                    train_data = np.concatenate([train_data, features_run], axis=0)
                else:
                    test_data = np.concatenate([test_data, features_run], axis=0)

            # Splitting data and label
            X = train_data[:, :-1]
            y = train_data[:, -1]

            # Classifier
            svm = SVC()
            lda = LinearDiscriminantAnalysis()

            svm.fit(X, y)
            lda.fit(X, y)

            subj_results[tech_name][f'{snr}dB']['SVM'] = classifier_validation(svm, test_data)
            subj_results[tech_name][f'{snr}dB']['LDA'] = classifier_validation(lda, test_data)

    return subj, subj_results