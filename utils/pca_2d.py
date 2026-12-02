import numpy as np


def fit_pca_2d(images, n_components=20):

    # 1. Menghitung rata-rata citra
    average = np.mean(images, axis=0)

    # 2. Menghitung matriks kovarians
    n_cols = images.shape[2] # untuk mengambil jumlah kolom
    covariance = np.zeros((n_cols, n_cols))

    for image in images:
        zero_mean = image - average
        covariance += zero_mean.T @ zero_mean

    covariance = covariance / len(images)

    # 3. Menghitung eigenvector menggunakan SVD
    eigenvectors, _, _ = np.linalg.svd(covariance)

    # 4. Membentuk matriks proyeksi
    projection = eigenvectors[:, :n_components]

    return average, projection


def transform_pca_2d(images, average, projection):

    return (images - average) @ projection