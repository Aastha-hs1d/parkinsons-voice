import pandas as pd
import os
import numpy as np
from src.features import extract_feature_vector

def load_metadata(meta_csv='data/raw/metadata.csv', wav_dir='data/raw'):
    df = pd.read_csv(meta_csv)
    df['path'] = df['file'].apply(lambda f: os.path.join(wav_dir, f))
    return df

def build_feature_matrix(df):
    X = []
    for path in df['path']:
        X.append(extract_feature_vector(path))
    X = np.vstack(X)
    y = df['label'].values
    return X, y
