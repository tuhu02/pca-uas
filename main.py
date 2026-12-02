import numpy as np
import pandas as pd

from config import DATASET_DIR, RESULT_DIR, SCENARIOS, N_COMPONENTS, SEED
from utils.load_data import load_dataset
from utils.split_data import split_dataset
from utils.pca_2d import fit_pca_2d, transform_pca_2d
from utils.classifier import classify_nn
from utils.export_excel import export_excel
from utils.evaluation import evaluate

def main():
    # 1. Membaca dataset
    images, labels, names = load_dataset(DATASET_DIR)

    print("Jumlah citra:", len(images))
    print("Jumlah kelas:", len(np.unique(labels)))
    print("Ukuran citra:", images.shape[1:])

    # Membuat folder hasil
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    sheets = {}
    summaries = []

    # 2. Menjalankan setiap skenario
    for scenario, ratio in SCENARIOS.items():

        # Pembagian data training dan testing
        train, test = split_dataset(labels, ratio, SEED)

        # 3. Menghitung parameter 2D-PCA
        average, projection = fit_pca_2d(
            images[train], N_COMPONENTS
        )

        # 4. Ekstraksi fitur training dan testing
        train_features = transform_pca_2d(
            images[train], average, projection
        )

        # Ekstraksi fitur data uji
        test_features = transform_pca_2d(
            images[test], average, projection
        )

        # 5. Klasifikasi Nearest Neighbor
        predictions, distances, matches = classify_nn(
            train_features, labels[train], test_features
        )

        # 6. Menghitung hasil pengenalan
        correct, benar, salah, accuracy = evaluate(
            labels[test], predictions
        )

        # Menyimpan akurasi untuk grafik
        summaries.append({
            'Skenario': scenario,
            'Akurasi (%)': accuracy
        })

        # 7. Menyiapkan detail hasil pengenalan
        sheets[f'Detail_{scenario}'] = pd.DataFrame({
            'File testing': names[test],
            'Label aktual': labels[test],
            'Label prediksi': predictions,
            'Training terdekat': names[train[matches]],
            'Jarak': distances,
            'Status': np.where(correct, 'Benar', 'Salah')
        })

        # Menampilkan hasil pengujian
        print(f'\nSkenario {scenario}')
        print('Training:', len(train))
        print('Testing :', len(test))
        print('Benar   :', benar)
        print('Salah   :', salah)
        print(f'Akurasi : {accuracy:.2f}%')

    # 8. Menyimpan hasil ke Excel
    export_excel(
        RESULT_DIR / 'hasil_pengenalan.xlsx',
        sheets
    )

    print('\nHasil tersimpan di:', RESULT_DIR)

main()
