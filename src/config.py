import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DIR = os.path.join(BASE_DIR, "f1_cache")

# Model Config
DEFAULT_RANDOM_STATE = 37
DEFAULT_TEST_SIZE = 0.3

# Feature Flags
ENABLE_ROLLING_AVERAGES = True
ENABLE_WEATHER_ADJUSTMENT = True
