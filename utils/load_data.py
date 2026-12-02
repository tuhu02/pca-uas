import numpy as np
from PIL import Image


def load_dataset(folder):

    images = []
    labels = []
    names = []

    # Mengambil seluruh file JPG
    files = list(folder.glob('*.jpg'))

    # Mengurutkan berdasarkan label dan nomor citra
    files.sort(key=lambda path: (
        int(path.stem.split('_')[1]),
        int(path.stem.split('_')[0])
    ))

    for path in files:

        # Mengambil label dari nama file
        label = int(path.stem.split('_')[1])

        # Membaca citra grayscale
        with Image.open(path) as img:
            image = np.array(img.convert('L'), dtype=np.float64)

        # Menyimpan data
        images.append(image)
        labels.append(label)
        names.append(path.name)

    return np.array(images), np.array(labels), np.array(names)