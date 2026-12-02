# Mengimpor Path untuk mengelola lokasi file dan folder
from pathlib import Path

# Menentukan lokasi folder utama proyek
BASE_DIR = Path(__file__).resolve().parent

# Menentukan lokasi folder dataset citra wajah
DATASET_DIR = BASE_DIR / 'dataset-orl'

# Menentukan lokasi folder penyimpanan hasil pengujian
RESULT_DIR = BASE_DIR / 'results'

# Menentukan skenario pembagian data training dan testing
SCENARIOS = {'A': 0.4, 'B': 0.5, 'C': 0.6}

# Menentukan jumlah komponen utama yang digunakan 2D PCA
N_COMPONENTS = 20

# Menentukan seed agar pengacakan data dapat diulang
SEED = 42