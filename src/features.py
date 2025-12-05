import numpy as np
import librosa
from src.config import SR

def mfcc_features(y, sr=SR, n_mfcc=13):
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mf_mean = mf.mean(axis=1)
    mf_var = mf.var(axis=1)
    delta = librosa.feature.delta(mf).mean(axis=1)
    return np.concatenate([mf_mean, mf_var, delta])

def rms_and_energy(y):
    return np.array([
        y.mean(),
        y.std(),
        librosa.feature.rms(y=y).mean()
    ])

def extract_feature_vector(wav_path):
    y, sr = librosa.load(wav_path, sr=SR)
    feats = []
    feats.append(mfcc_features(y, sr))
    feats.append(rms_and_energy(y))
    return np.hstack(feats)

def extract_and_stack(paths):
    rows = []
    for p in paths:
        rows.append(extract_feature_vector(p))
    return np.vstack(rows)
