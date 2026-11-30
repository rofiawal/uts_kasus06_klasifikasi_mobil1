# UTS Klasifikasi Machine Learning - Kasus 6: Prediksi Negara Asal Mobil

**Nama:** Muhammad Rofi' Awaluddin | **NIM:** 23552011025
**Mata kuliah:** Intelegensi Buatan | **Program Studi:** Teknik Informatika, Universitas Teknologi Bandung

Klasifikasi multikelas **Origin** (USA / Europe / Japan) dari spesifikasi teknis mobil, dengan pipeline scikit-learn yang menjaga disiplin anti data leakage.

- **Dataset:** `dataset/kasus06_cars.csv` (406 baris, 9 kolom)
- **Model terpilih:** Random Forest (dibandingkan dengan Logistic Regression dan KNN)
- **Hasil data test:** Accuracy **0,878** | Macro-F1 **0,839** | Balanced Accuracy **0,860**
- **Aplikasi:** Streamlit (`app.py`) | **Notebook Colab:** `notebook/kasus06_colab.ipynb`

## Struktur Repositori

```
.
├── dataset/kasus06_cars.csv
├── fitur.py            # audit, ekstraksi fitur, preprocessing
├── latih.py            # split, CV, training, evaluasi test 1x, simpan model
├── app.py              # aplikasi Streamlit
├── models/model_kasus06.joblib   # dibuat ulang saat latih.py dijalankan
├── reports/            # confusion_matrix.png, ringkasan.json (dibuat latih.py)
├── notebook/kasus06_colab.ipynb
└── requirements.txt
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
python latih.py            # melatih dan membuat models/model_kasus06.joblib
streamlit run app.py       # membuka aplikasi
```

Di Google Colab: buka `notebook/kasus06_colab.ipynb`, isi `REPO_URL`, lalu jalankan semua sel.

## 1. Audit Data

| Pemeriksaan | Temuan |
|---|---|
| Bentuk | 406 baris x 9 kolom |
| Tipe data | `Year` terbaca string (YYYY-MM-DD), perlu diekstrak menjadi angka tahun; kolom lain sesuai |
| Duplikat | 0 baris duplikat penuh. 95 `Name` berulang, tetapi spesifikasi/tahun berbeda sehingga bukan duplikat data |
| Missing value | `Miles_per_Gallon` 8 baris (2,0%), `Horsepower` 6 baris (1,5%); kolom lain lengkap |
| Nilai tidak wajar | Tidak ada nilai <= 0 pada kolom numerik; tahun valid semua (1970-1982, **tahun 1981 tidak ada**) |
| Kualitas teks `Name` | Salah ketik: `chevroelt`, `toyouta`, `maxda`, `vokswagen`; singkatan `vw`, `chevy`; korup `honda Accelerationord` (3 baris) |
| Distribusi kelas | USA 254 (62,6%), Japan 79 (19,5%), Europe 73 (18,0%) -> **tidak seimbang** |

## 2. Train-Test Split (di awal)

Split dilakukan **sebelum** imputasi, scaling, atau pemilihan fitur: 80:20, `stratify=Origin`, `random_state=42` -> **324 train / 82 test** dengan proporsi kelas terjaga. Imputasi median dan `StandardScaler` berada di dalam `Pipeline`, sehingga statistiknya hanya dihitung dari data train (saat CV, hanya dari lipatan latih).

## 3. Feature Engineering dan Seleksi Kolom

**Analisis merek (kata pertama `Name`).** Setelah koreksi salah ketik terdapat 31 merek. **Seluruh 31 merek hanya muncul pada satu Origin** (mis. Ford, Chevrolet, Plymouth selalu USA; Toyota, Datsun selalu Japan; Peugeot, Fiat selalu Europe), sehingga aturan "tebak kelas mayoritas per merek" menghasilkan akurasi 100%. Pembuktian empiris pada CV 5-fold (data train saja, Logistic Regression):

| Fitur | Accuracy CV | Macro-F1 CV |
|---|---|---|
| Tanpa merek | 0,719 | 0,636 |
| Dengan merek (one-hot) | 0,997 | 0,997 |

Lonjakan hampir sempurna ini bukan tanda model lebih pintar, melainkan merek **membocorkan label** (merek adalah proxy langsung dari negara asal). Model hanya menghafal tabel merek -> negara, tidak belajar karakteristik teknis, dan gagal pada merek yang tak dikenal. **Keputusan: merek dibuang.**

**Keputusan kolom:**

| Kolom | Keputusan | Alasan |
|---|---|---|
| `Name` | **Dibuang** | Teks identitas; merek di dalamnya adalah proxy langsung target (leakage), sisanya nama model yang unik/berisik |
| `Year` | **Diubah** -> `Model_Year` (int) | Ekstraksi tahun dari YYYY-MM-DD; bulan/hari selalu 01-01 sehingga tidak informatif |
| `Miles_per_Gallon`, `Cylinders`, `Displacement`, `Horsepower`, `Weight_in_lbs`, `Acceleration` | **Dipakai** | Fitur numerik spesifikasi teknis |
| `Origin` | Target | - |

**Missing value:** `Horsepower` (6) dan `Miles_per_Gallon` (8) diimputasi **median dari data train** (HP = 93, MPG = 23) di dalam pipeline. Median dipilih karena tahan terhadap outlier. **Fitur akhir (7):** 6 kolom numerik + `Model_Year`.

## 4. Perbandingan Model (Pipeline + Stratified 5-Fold CV, data train)

| Model | Accuracy | Balanced Acc | Macro-F1 (+/- std) |
|---|---|---|---|
| **Random Forest** | **0,818** | **0,798** | **0,765 (+/- 0,046)** |
| Logistic Regression | 0,719 | 0,672 | 0,636 (+/- 0,050) |
| KNN (k=7) | 0,722 | 0,609 | 0,605 (+/- 0,061) |

Model dipilih berdasarkan **Macro-F1** karena kelas tidak seimbang dan Accuracy dapat menyembunyikan kinerja buruk pada kelas minoritas. Logistic Regression dan Random Forest memakai `class_weight="balanced"`. Random Forest unggul jelas (selisih ~0,13 Macro-F1, jauh di atas standar deviasi antar-lipatan), kemungkinan karena batas keputusan antar-negara bersifat non-linear. Model terbaik dilatih ulang pada seluruh data train.

## 5. Evaluasi pada Data Test (satu kali)

| Metrik | Nilai |
|---|---|
| Accuracy | 0,878 |
| Balanced Accuracy | 0,860 |
| Macro-Precision / Macro-Recall | 0,825 / 0,860 |
| **Macro-F1** | **0,839** |
| Weighted-F1 | 0,882 |

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Europe | 0,684 | 0,867 | 0,765 | 15 |
| Japan | 0,812 | 0,812 | 0,812 | 16 |
| USA | 0,979 | 0,902 | 0,939 | 51 |

Confusion matrix (baris = aktual, kolom = prediksi; gambar: `reports/confusion_matrix.png`):

| | Pred Europe | Pred Japan | Pred USA |
|---|---|---|---|
| **Aktual Europe** | 13 | 2 | 0 |
| **Aktual Japan** | 2 | 13 | 1 |
| **Aktual USA** | 4 | 1 | 46 |

## 6. Interpretasi

- **Macro-F1 0,839** adalah rata-rata F1 ketiga kelas dengan bobot sama, sehingga menunjukkan model tidak hanya bagus pada USA yang mayoritas. **Weighted-F1 (0,882)** lebih tinggi karena terdongkrak kelas USA.
- **USA paling mudah dikenali** (F1 0,939): mobil USA cenderung bermesin besar (median displacement 250 vs 97-105 cu in untuk Japan/Europe) dan boros (median MPG 18,5 vs 26,5-31,6). Fitur terpenting model: `Displacement` (0,26), `Weight_in_lbs` (0,16), `Miles_per_Gallon` (0,16).
- **Kesalahan utama:** 4 mobil USA diprediksi Europe sehingga **precision Europe turun ke 0,684**. Ini wajar karena mobil kompak USA era 1970-an (mis. Pinto, Vega) secara teknis mirip mobil kompak Europe/Japan. Europe vs Japan juga saling tertukar (2 vs 2) karena sama-sama didominasi mobil 4-silinder ringan.
- Macro-F1 test (0,839) lebih tinggi dari CV (0,765 +/- 0,046). Selisih ini masih dalam kisaran variasi yang wajar mengingat test hanya 82 baris (Europe 15, Japan 16): satu prediksi berbeda saja mengubah recall Europe sekitar 6,7 poin. Angka test sebaiknya dibaca sebagai estimasi kasar, bukan nilai pasti.

## 7. Keterbatasan

- Data hanya mencakup mobil tahun **1970-1982**, sehingga model tidak layak dipakai untuk mobil modern.
- Mobil dengan nama model sama pada tahun berbeda memiliki spesifikasi nyaris identik (mis. `datsun pl510` 1970 dan 1971). Split acak bisa menaruh "kembaran" di train dan test sehingga skor test sedikit optimistis.
- Prediksi tanpa merek memang dibatasi tumpang-tindih spesifikasi antar negara; ini harga yang sengaja diterima demi menghindari leakage.

## 8. Reproduksibilitas dan Penyimpanan Model

`random_state=42` di semua tahap. `models/model_kasus06.joblib` berisi dictionary: pipeline lengkap (ekstraksi tahun -> imputasi -> scaling -> Random Forest) beserta metadata (kelas, fitur, rentang input, hasil CV, metrik test, versi scikit-learn). Tidak ada path absolut maupun kredensial; file dibuat ulang setiap `python latih.py` dijalankan. Aplikasi Streamlit menerima input **mentah** (termasuk tahun dan nilai kosong), menampilkan kelas prediksi, probabilitas tiap kelas, serta metrik evaluasi.
