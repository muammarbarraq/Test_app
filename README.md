# Sistem & Aplikasi Pendeteksi serta Prediksi Risiko Kedaluwarsa Produk Pangan
**(Expiration Detection & Shelf-Life Risk System)**

Aplikasi web **Streamlit Mobile-First** untuk mendeteksi tanggal kedaluwarsa dan barcode kemasan (kamera langsung / unggah foto), mencocokkan produk ke katalog **Open Food Facts**, lalu memprediksi risiko waste dengan **LightGBM + PyTorch Tabular MLP** serta rekomendasi aksi FEFO.

Katalog produk, merek, kategori, kemasan, Nutri-Score, Eco-Score, dan jumlah aditif berasal dari dataset asli Open Food Facts. Database aplikasi yang disertakan (`data/off_expiry_app.duckdb`, ±15 MB) adalah subset ringkas siap pakai.

> **Catatan Transparansi Data:** Kolom operasional inventori/gudang — tanggal produksi dan kedaluwarsa, suhu, kelembapan, stok, kecepatan penjualan, harga pokok, dan nilai kerugian — adalah **DATA SIMULASI** deterministik berbasis aturan domain per kategori pangan. Kolom tersebut **bukan** data operasional ritel sungguhan.

## Menjalankan secara lokal

Disarankan **Python 3.11 atau 3.12**.

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-ind libzbar0 libgl1

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py --server.port 8501
```

Buka `http://localhost:8501`. Pemindaian kamera di browser membutuhkan izin kamera; di Streamlit Community Cloud kamera berfungsi karena URL memakai **HTTPS**.

Pengujian end-to-end OCR, barcode, model, dan rekomendasi aksi:

```bash
python tests/test_app_and_ocr.py
```

## Deploy ke Streamlit Community Cloud

1. Buka [https://share.streamlit.io](https://share.streamlit.io) dan masuk dengan akun GitHub.
2. Klik **Create app**.
3. Isi pengaturan berikut:
   - **Repository:** `muammarbarraq/Test_app`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Buka **Advanced settings**, pilih **Python 3.12** (default Cloud; 3.11 juga kompatibel dengan pin di `requirements.txt`).
5. Klik **Deploy**. Instalasi pertama membutuhkan beberapa menit karena PyTorch CPU, LightGBM, dan paket OCR.

Catatan deploy:

- `requirements.txt` memakai `opencv-python-headless` dan PyTorch CPU (`torch==2.8.0+cpu` dari indeks `https://download.pytorch.org/whl/cpu`) agar muat di tier gratis.
- `packages.txt` memasang Tesseract (Inggris + Indonesia), `libzbar0` untuk barcode, dan `libgl1`.
- Model dimuat secara lazy dan di-cache (`st.cache_resource`). DuckDB dibuka **read-only**.
- Kamera `st.camera_input` bekerja di Cloud karena aplikasi disajikan melalui HTTPS.

## Membangun ulang database penuh (opsional, 4,88 juta baris)

Langkah ini **tidak** diperlukan untuk menjalankan atau men-deploy aplikasi. File parquet mentah berukuran besar dan tidak disertakan di repo.

```bash
curl -L -o data/food.parquet "https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet"
python src/stage1_etl.py
python src/stage2_analytics_and_ml.py
```
