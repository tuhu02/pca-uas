import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from config import DATASET_DIR, RESULT_DIR

# Membaca hasil klasifikasi
data = pd.read_excel(
    RESULT_DIR / "hasil_pengenalan.xlsx",
    sheet_name="Detail_A"
)

# Memilih hasil klasifikasi pertama
hasil = data.iloc[0]

# Membuka gambar
test_image = Image.open(
    DATASET_DIR / hasil["File testing"]
)

train_image = Image.open(
    DATASET_DIR / hasil["Training terdekat"]
)

# Menampilkan gambar testing
plt.subplot(1, 2, 1)
plt.imshow(test_image, cmap="gray")
plt.title(f"Aktual: {hasil['Label aktual']}")
plt.axis("off")

# Menampilkan gambar training terdekat
plt.subplot(1, 2, 2)
plt.imshow(train_image, cmap="gray")
plt.title(f"Prediksi: {hasil['Label prediksi']}")
plt.axis("off")

# Menampilkan status dan jarak
plt.suptitle(
    f"Status: {hasil['Status']}\n"
    f"Jarak: {hasil['Jarak']:.2f}"
)

plt.tight_layout()
plt.show()
