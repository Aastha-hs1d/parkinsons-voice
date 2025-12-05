import os

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_RAW = os.path.join(ROOT, 'data', 'raw')
DATA_PROCESSED = os.path.join(ROOT, 'data', 'processed')

SR = 22050
DURATION = 5.0  # target audio length in seconds
