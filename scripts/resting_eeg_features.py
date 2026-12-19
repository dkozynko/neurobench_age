"""C2 v1: convert one aligned, 30-second resting segment in µV to one SPD matrix."""

import numpy as np
from scipy.linalg import helmert
from scipy.signal import butter, resample_poly, sosfiltfilt


CHANNELS = ("F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2")


def covariance(microvolts, sfreq):
    """Return a 7×7 average of clean epoch covariances and the accepted epoch count."""
    data = np.asarray(microvolts, dtype=np.float64)
    if sfreq not in (500, 1000, 2500) or data.shape != (8, int(30 * sfreq)):
        raise ValueError("unexpected_sampling_or_shape")
    if not np.isfinite(data).all():
        raise ValueError("nonfinite_signal")
    # A constant electrode offset must not turn into a transient at the padded edges.
    data = data - data.mean(axis=1, keepdims=True)
    sampled = resample_poly(data, 200, int(sfreq), axis=1)
    sos = butter(4, [1, 40], btype="bandpass", fs=200, output="sos")
    filtered = sosfiltfilt(sos, sampled, axis=1)
    contrasts = helmert(len(CHANNELS))
    epochs = []
    for epoch in np.split(filtered, 3, axis=1):
        referenced = epoch - epoch.mean(axis=0)
        if np.ptp(epoch, axis=1).min() < 0.5 or np.ptp(referenced, axis=1).max() > 250:
            continue
        epochs.append(np.cov(contrasts @ referenced))
    if len(epochs) < 2:
        raise ValueError("fewer_than_two_clean_epochs")
    mean = np.mean(epochs, axis=0)
    scale = np.trace(mean) / len(mean)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("zero_or_invalid_spatial_variance")
    return 0.95 * mean + 0.05 * scale * np.eye(len(mean)), len(epochs)
