import time
import tracemalloc
import numpy as np
import mne

from AWCCR import AWCCR
from CCA import CCA
from ICA import MNE_ICA
from metrics import temporal_rrmse, spectral_rrmse

def emg_weights(channels):
    # 1. Define the initial relative spatial decay weights
    weight_map = {
        'Fz': 1.0,
        'FC3': 0.75, 'FC4': 0.75,
        'FC1': 0.60, 'FC2': 0.60,
        'FCz': 0.50,
        'C5': 0.25, 'C3': 0.25, 'C1': 0.25, 'Cz': 0.25, 'C2': 0.25, 'C4': 0.25, 'C6': 0.25,
        'CP3': 0.10, 'CP1': 0.10, 'CPz': 0.10, 'CP2': 0.10, 'CP4': 0.10,
        'P1': 0.05,  'Pz': 0.05,  'P2': 0.05,  'POz': 0.05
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
        # Anterior-most channel in IV-2a (Scaled down from 1.0)
        'Fz': 0.70,

        # Fronto-central row
        'FC3': 0.53, 'FC4': 0.53,
        'FC1': 0.42, 'FC2': 0.42,
        'FCz': 0.35,

        # Central motor-strip row
        'C5': 0.18, 'C3': 0.18, 'C1': 0.18, 'Cz': 0.18, 'C2': 0.18, 'C4': 0.18, 'C6': 0.18,

        # Centro-parietal row
        'CP3': 0.07, 'CP1': 0.07, 'CPz': 0.07, 'CP2': 0.07, 'CP4': 0.07,

        # Parietal / Parieto-occipital row (Minimal EOG influence)
        'P1': 0.04,  'Pz': 0.04,  'P2': 0.04,  'POz': 0.04
    }

    # 2. Construct the raw weight vector (w)
    w_raw = np.array([weight_map[ch] for ch in channels])

    # 3. Normalize the weights so their sum equals 1
    w_normalized = w_raw / np.sum(w_raw)

    # Reshape to a column vector (22, 1) for broadcasting
    eog_w = w_normalized.reshape(-1, 1)

    return eog_w

def add_noise(raw_signal, emg_segments, emg_weights, eog_segments, eog_weights, n_noises, target_SNR=-7, fs=250, min_spacing_sec=1.0):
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
    onsets = random_free_spaces + np.arange(n_noises) * L

    # print(f"Injecting exactly {n_noises} noise bursts into the continuous signal...")

    # 3. Inject noise at each onset using spatial weights
    artifact_mask = np.zeros(n_samples, dtype=int)

    for onset in onsets:
        # Randomly select a 2-second noise segment
        emg_noise = emg_segments[np.random.randint(0, len(emg_segments))]
        eog_noise = eog_segments[np.random.randint(0, len(eog_segments))]

        # Apply spatial topography weights
        noise_emg = emg_weights @ emg_noise.reshape(1, -1)
        noise_eog = eog_weights @ eog_noise.reshape(1, -1)

        w_noise = noise_emg + noise_eog

        # Define the 2-second target window in the raw signal
        idx_range = slice(onset, onset + noise_len)
        target_interval = noisy_signal[:, idx_range]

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

        # # RMS Calculation (Amplitude scaling)
        # rms_signal = np.sqrt(np.mean(target_interval**2))
        # rms_noise = np.sqrt(np.mean(w_noise**2))
        #
        # # SNR Scaling (Base 20 for amplitude)
        # k = (rms_signal / rms_noise) * 10**(-target_SNR / 20.0)


        # Inject the scaled noise
        w_noise *= k
        noisy_signal[:, idx_range] += w_noise

        # Mark ground truth (1 = contaminated)
        artifact_mask[idx_range] = 1

    return noisy_signal, artifact_mask



def process_subject(subj, subj_data, emg_epochs, eog_epochs, emg_w, eog_w):
    mne.set_log_level(verbose='WARNING')
    print(f'Processing subject {subj} data')
    subj_results = {}
    options = np.arange(eog_epochs.shape[0])

    for dataset in subj_data.keys():
        for session in subj_data[dataset].keys():
            choice = np.random.choice(options, 24, replace=False)
            real_session = int(session) if 'train' in dataset else int(session) + 6

            subj_results[real_session] = {
                algo: {'Time': {}, 'RAM': {}, 'Temporal': {}, 'Spectral': {}, 'Spectral_mu': {}, 'Spectral_beta': {}}
                for algo in ['AWCCR', 'CCA', 'ICA']
            }

            orig_mne = subj_data[dataset][session].pick('eeg').resample(256)
            orig_sig = orig_mne.get_data()
            f_sample = orig_mne.info['sfreq']

            emg_noise = emg_epochs[choice]
            eog_noise = eog_epochs[choice]

            for snr in range(-7, 3):
                noise_sig, _ = add_noise(orig_sig, emg_noise, emg_w, eog_noise, eog_w, n_noises=24, target_SNR=snr, fs=f_sample)
                noise_mne = mne.io.RawArray(noise_sig, orig_mne.info).resample(256)

                # --- AWCCR ---
                tracemalloc.start()
                start = time.time()
                # Ensure AWCCR() is available in this file's scope
                awccr_sig = AWCCR().fit_transform(noise_mne)
                subj_results[real_session]['AWCCR']['Time'][f'{snr}dB'] = time.time() - start
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                subj_results[real_session]['AWCCR']['RAM'][f'{snr}dB'] = peak / (1024 ** 2)
                subj_results[real_session]['AWCCR']['Temporal'][f'{snr}dB'] = temporal_rrmse(orig_sig, awccr_sig)
                subj_results[real_session]['AWCCR']['Spectral'][f'{snr}dB'] = spectral_rrmse(orig_sig, awccr_sig, fs=f_sample)
                subj_results[real_session]['AWCCR']['Spectral_mu'][f'{snr}dB'] = spectral_rrmse(orig_sig, awccr_sig,
                                                                                             fs=f_sample, f_band=[8,12])
                subj_results[real_session]['AWCCR']['Spectral_beta'][f'{snr}dB'] = spectral_rrmse(orig_sig, awccr_sig,
                                                                                                fs=f_sample,
                                                                                                f_band=[13, 30])

                # --- CCA ---
                tracemalloc.start()
                start = time.time()
                cca = CCA()
                cca_sig = cca.fit_transform(noise_mne)
                subj_results[real_session]['CCA']['Time'][f'{snr}dB'] = time.time() - start
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                subj_results[real_session]['CCA']['RAM'][f'{snr}dB'] = peak / (1024 ** 2)
                subj_results[real_session]['CCA']['Temporal'][f'{snr}dB'] = temporal_rrmse(orig_sig, cca_sig)
                subj_results[real_session]['CCA']['Spectral'][f'{snr}dB'] = spectral_rrmse(orig_sig, cca_sig, fs=f_sample)
                subj_results[real_session]['CCA']['Spectral_mu'][f'{snr}dB'] = spectral_rrmse(orig_sig, cca_sig,
                                                                                                fs=f_sample,
                                                                                                f_band=[8, 12])
                subj_results[real_session]['CCA']['Spectral_beta'][f'{snr}dB'] = spectral_rrmse(orig_sig, cca_sig,
                                                                                                  fs=f_sample,
                                                                                                  f_band=[13, 30])

                # --- ICA ---
                tracemalloc.start()
                start = time.time()
                mne_ica = MNE_ICA()
                ica_sig = mne_ica.fit_transform(noise_mne)
                subj_results[real_session]['ICA']['Time'][f'{snr}dB'] = time.time() - start
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                subj_results[real_session]['ICA']['RAM'][f'{snr}dB'] = peak / (1024 ** 2)
                subj_results[real_session]['ICA']['Temporal'][f'{snr}dB'] = temporal_rrmse(orig_sig, ica_sig)
                subj_results[real_session]['ICA']['Spectral'][f'{snr}dB'] = spectral_rrmse(orig_sig, ica_sig, fs=f_sample)
                subj_results[real_session]['ICA']['Spectral_mu'][f'{snr}dB'] = spectral_rrmse(orig_sig, ica_sig,
                                                                                                fs=f_sample,
                                                                                                f_band=[8, 12])
                subj_results[real_session]['ICA']['Spectral_beta'][f'{snr}dB'] = spectral_rrmse(orig_sig, ica_sig,
                                                                                                  fs=f_sample,
                                                                                                  f_band=[13, 30])

    return subj, subj_results