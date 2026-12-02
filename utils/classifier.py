import numpy as np


def classify_nn(train_features, train_labels, test_features):

    predictions = []
    distances = []
    matches = []

    for feature in test_features:

        # Menghitung jarak Manhattan
        jarak = np.sum(np.abs(train_features - feature),
                    axis=(1, 2))

        # Mencari indeks jarak terkecil
        nearest = np.argmin(jarak)

        # Menyimpan hasil pengenalan
        predictions.append(train_labels[nearest])
        distances.append(jarak[nearest])
        matches.append(nearest)

    return np.array(predictions), np.array(distances), np.array(matches)