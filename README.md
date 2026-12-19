# Prediksi Harga Laptop — Streamlit

## Isi proyek
- `app.py`: aplikasi Streamlit yang mengadaptasi rekayasa fitur, tiga algoritma, validasi silang, pemilihan model, dan antarmuka prediksi dari notebook.
- `requirements.txt`: library Python yang diperlukan.
- `dataset.csv`: **perlu ditambahkan oleh pemilik proyek**. File ini tidak disertakan karena notebook yang diunggah hanya memuat kode dan meminta dataset CSV diunggah saat dijalankan.

## Cara menjalankan secara lokal
1. Letakkan dataset asli dengan nama `dataset.csv` sejajar dengan `app.py`.
2. Pastikan dataset memiliki 15 kolom yang disebutkan pada aplikasi.
3. Instal dependensi: `pip install -r requirements.txt`
4. Jalankan: `streamlit run app.py`

## Deploy ke Streamlit Community Cloud
1. Upload `app.py`, `requirements.txt`, dan `dataset.csv` ke repository GitHub.
2. Di Streamlit Community Cloud pilih repository tersebut.
3. Branch: `main`.
4. Main file path: `app.py`.
5. Klik Deploy.

## Catatan
- Aplikasi melatih ulang Linear Regression, Random Forest, dan Gradient Boosting ketika pertama kali dijalankan, lalu memilih model berdasarkan CV RMSE terendah.
- Kurs Rp19.650/EUR dipertahankan sesuai notebook sebagai asumsi tetap, bukan kurs berjalan.
- Hasil evaluasi dapat berbeda dari laporan kemajuan karena notebook menyatakan implementasi ini mandiri dan dapat menghasilkan metrik berbeda.
- Jangan mengunggah dataset jika berisi data yang tidak boleh dipublikasikan. Repository Public membuat file dapat diakses publik; gunakan repository private bila sesuai dengan pengaturan akses Streamlit akun Anda.
