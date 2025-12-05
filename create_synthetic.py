import numpy as np
import soundfile as sf
import os
import pandas as pd

os.makedirs('data/raw', exist_ok=True)

rows = []
sr = 22050

# Healthy samples
for i in range(10):
    x = 0.02 * np.random.randn(sr*5) + 0.4 * np.sin(2*np.pi*120*np.linspace(0, 5, sr*5))
    fn = f"data/raw/healthy_{i}.wav"
    sf.write(fn, x, sr)
    rows.append({'file': f"healthy_{i}.wav", 'label': 0, 'subject_id': f"H{i}"})

# Parkinson-like samples
for i in range(10):
    x = 0.02 * np.random.randn(sr*5) + 0.3 * np.sin(2*np.pi*120*np.linspace(0, 5, sr*5))
    x += 0.02 * np.random.randn(sr*5) * (np.random.rand(sr*5) > 0.97)
    fn = f"data/raw/pd_{i}.wav"
    sf.write(fn, x, sr)
    rows.append({'file': f"pd_{i}.wav", 'label': 1, 'subject_id': f"P{i}"})

pd.DataFrame(rows).to_csv("data/raw/metadata.csv", index=False)

print("Synthetic data generated.")
