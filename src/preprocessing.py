import librosa, soundfile as sf, numpy as np
from scipy.signal import butter, lfilter
from src.config import SR, DURATION
import os

def load_and_fix(path, sr=SR, duration=DURATION):
    x, _ = librosa.load(path, sr=sr, mono=True)
    target_len = int(sr * duration)
    if len(x) > target_len:
        x = x[:target_len]
    else:
        x = np.pad(x, (0, max(0, target_len - len(x))), 'constant')
    return x

def simple_highpass(x, sr=SR, cutoff=50):
    b, a = butter(2, cutoff/(sr/2), btype='high')
    return lfilter(b, a, x)

def trim_silence(x):
    x_trim, _ = librosa.effects.trim(x, top_db=30)
    return x_trim

def preprocess_file(in_path, out_path=None):
    x = load_and_fix(in_path)
    x = simple_highpass(x)
    x = trim_silence(x)
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        sf.write(out_path, x, SR)
    return x
