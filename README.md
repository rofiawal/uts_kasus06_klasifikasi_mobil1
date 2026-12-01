<div align="center">

# 🚗 Prediksi Negara Asal Mobil

### UTS Klasifikasi Machine Learning - Kasus 6

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Anti Leakage](https://img.shields.io/badge/Pipeline-Anti%20Data%20Leakage-2EA44F)

**Muhammad Rofi' Awaluddin** &nbsp;|&nbsp; NIM **23552011025**
Intelegensi Buatan &nbsp;|&nbsp; Teknik Informatika &nbsp;|&nbsp; Universitas Teknologi Bandung

[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rofiawal/uts_kasus06_klasifikasi_mobil1/blob/main/notebook/kasus06_colab.ipynb)

</div>

Klasifikasi multikelas **Origin** (USA / Europe / Japan) dari spesifikasi teknis mobil (`dataset/kasus06_cars.csv`, 406 baris) menggunakan pipeline scikit-learn yang menjaga disiplin anti data leakage.

## 📌 Ringkasan Hasil

| Model terpilih | Accuracy (test) | Macro-F1 (test) | Balanced Acc. (test) | Macro-F1 (CV, train) |
|:---:|:---:|:---:|:---:|:---:|
| **Random Forest** | **0,878** | **0,843** | **0,875** | 0,805 ± 0,041 |

```mermaid
flowchart LR
    A["Dataset<br/>406 baris"] --> B["Split 80:20<br/>stratified"]
    B --> C["Train 324"]
    B --> D["Test 82<br/>disimpan sampai akhir"]
    C --> E["Rekayasa fitur<br/>Model_Year + 2 rasio"]
    E --> F["Imputasi median<br/>+ StandardScaler"]
    F --> G["CV 5-fold<br/>LR, KNN, RF"]
    G --> H["Random Forest<br/>terbaik"]
    H --> I["Evaluasi test<br/>satu kali"]
    D --> I
    H --> J[("model_kasus06<br/>.joblib")]
    J --> K["Aplikasi<br/>Streamlit"]
```

## 🗂️ Struktur dan Cara Menjalankan

| Berkas | Fungsi |
|---|---|
| `fitur.py` | Audit data, rekayasa fitur, preprocessing |
| `latih.py` | Split, CV, training, evaluasi test 1x, simpan model |
| `app.py` | Aplikasi Streamlit (input mentah, prediksi, probabilitas, metrik) |
| `models/model_kasus06.joblib` | Pipeline lengkap + metadata (dibuat ulang oleh `latih.py`) |
| `notebook/kasus06_colab.ipynb` | Training dan aplikasi Streamlit di Google Colab |
| `reports/` | Confusion matrix, ringkasan JSON, tangkapan layar aplikasi |

```bash
pip install -r requirements.txt
python latih.py            # melatih dan membuat models/model_kasus06.joblib
streamlit run app.py       # membuka aplikasi
```

## 🔍 1. Audit Data

| Pemeriksaan | Temuan |
|---|---|
| Tipe data | `Year` terbaca string (YYYY-MM-DD) -> diubah menjadi angka tahun; kolom lain sesuai |
| Duplikat | 0 baris duplikat penuh; 95 `Name` berulang tetapi spesifikasi/tahun berbeda (bukan duplikat) |
| Missing value | `Miles_per_Gallon` 8 baris, `Horsepower` 6 baris; kolom lain lengkap |
| Nilai tidak wajar | Tidak ada nilai <= 0; tahun valid (1970-1982, tahun 1981 tidak ada) |
| Kualitas `Name` | Salah ketik (`chevroelt`, `toyouta`, `maxda`, `vokswagen`), alias (`vw`, `chevy`), dan korup (`honda Accelerationord`) |
| Distribusi kelas | USA 254 (62,6%), Japan 79 (19,5%), Europe 73 (18,0%) -> **tidak seimbang** |

**Split di awal:** 80:20, stratified, `random_state=42` -> 324 train / 82 test, dilakukan **sebelum** imputasi/scaling apa pun. Imputasi median dan `StandardScaler` berada di dalam `Pipeline` sehingga hanya dihitung dari data train (median train: HP = 93, MPG = 23).

## 🛠️ 2. Feature Engineering dan Keputusan Kolom

**a. Merek dari `Name` -> dibuang.** Dari 31 merek, seluruhnya hanya muncul pada satu Origin (tebakan "mayoritas per merek" = akurasi 100%). CV pada data train (Logistic Regression):

| Fitur | Macro-F1 CV |
|---|:---:|
| Tanpa merek | 0,636 |
| Dengan merek (one-hot) | 0,997 |

> [!WARNING]
> Lonjakan ke 0,997 adalah **kebocoran label**, bukan kecerdasan model: merek adalah proxy langsung dari negara asal, sehingga model hanya menghafal merek -> negara.

**b. Fitur dari `Year`:** `Model_Year` (angka tahun). Bulan/hari selalu 01-01 sehingga tidak informatif.

**c. Fitur baru (rasio):** `HP_per_Weight` = Horsepower/Weight x 1000 (tenaga per berat) dan `Disp_per_Cyl` = Displacement/Cylinders (volume per silinder). Dihitung per baris tanpa statistik data, jadi aman dari leakage.

**d. Redundansi fitur.** Pada data train, banyak fitur asli berkorelasi sangat tinggi: Cylinders-Displacement r = 0,95, Displacement-Weight 0,94, Displacement-Horsepower 0,91, Cylinders-Weight 0,90, Horsepower-Weight 0,87, MPG-Weight -0,83. Keputusan diambil lewat CV di data train (Macro-F1):

| Set fitur | n | Logistic Reg. | Random Forest | Rata-rata |
|---|:---:|:---:|:---:|:---:|
| A. Dasar (6 numerik + Model_Year) | 7 | 0,637 | 0,765 | 0,701 |
| **B. A + dua rasio (terpilih)** | 9 | **0,694** | **0,805** | **0,750** |
| C. B tanpa `Miles_per_Gallon` | 8 | 0,692 | 0,792 | 0,742 |
| D. B tanpa `Displacement` & `Cylinders` | 7 | 0,670 | 0,762 | 0,716 |

- **Fitur redundan tetap dipertahankan:** membuangnya (set D) justru menurunkan skor, dan Random Forest tidak terganggu korelasi antar fitur. Fitur baru (set B) menaikkan skor pada kedua model (+0,06 LR, +0,04 RF); kenaikan RF masih sebesar satu simpangan baku CV (0,04), jadi dibaca sebagai peningkatan moderat.
- **`Miles_per_Gallon` dipertahankan.** Ia berpotensi dianggap "diketahui setelah kejadian" karena hasil pengukuran, tetapi bukan hasil/target dan tersedia sebagai spesifikasi mobil; membuangnya menurunkan skor (set C), dan aplikasi tetap menerima nilai kosong.
- **Kolom dibuang:** `Name` (teks identitas + proxy target). **Missing value:** `Horsepower` dan `Miles_per_Gallon` diimputasi median train; rasio yang bergantung pada nilai kosong ikut diimputasi.

**Fitur akhir (9):** 6 kolom numerik asli, `Model_Year`, `HP_per_Weight`, `Disp_per_Cyl`.

## ⚖️ 3. Perbandingan Model (Pipeline + Stratified 5-Fold CV, data train)

| Model | Accuracy | Balanced Acc | Macro-F1 (± std) |
|---|:---:|:---:|:---:|
| 🥇 **Random Forest** | **0,852** | **0,829** | **0,805 (± 0,041)** |
| KNN (k=7) | 0,784 | 0,709 | 0,695 (± 0,061) |
| Logistic Regression | 0,771 | 0,721 | 0,694 (± 0,049) |

Model dipilih berdasarkan **Macro-F1** karena kelas tidak seimbang. Random Forest unggul ~0,11 Macro-F1, kemungkinan karena batas antar-negara bersifat non-linear. Logistic Regression dan Random Forest memakai `class_weight="balanced"`.

## 📊 4. Evaluasi Data Test (satu kali) dan Interpretasi

| Kelas | Precision | Recall | F1 | Support |
|---|:---:|:---:|:---:|:---:|
| Europe | 0,650 | 0,867 | 0,743 | 15 |
| Japan | 0,824 | 0,875 | 0,848 | 16 |
| USA | 1,000 | 0,882 | 0,938 | 51 |

Macro-Precision 0,825 | Macro-Recall 0,875 | **Macro-F1 0,843** | Weighted-F1 0,885 | Accuracy 0,878. Confusion matrix (baris = aktual; urutan Europe, Japan, USA): `[[13,2,0],[2,14,0],[5,1,45]]`.

<p align="center">
  <img src="reports/confusion_matrix.png" alt="Confusion Matrix" width="380">
</p>

- **Macro-F1** (rata-rata F1 tiga kelas) menunjukkan model tidak hanya baik pada USA yang mayoritas; Weighted-F1 lebih tinggi karena terdongkrak USA.
- **USA paling mudah dikenali** (precision 1,000: tidak ada mobil non-USA yang salah diprediksi USA). Fitur terpenting: `Displacement` (0,20), `Disp_per_Cyl` (0,18), `Miles_per_Gallon` (0,12); mobil USA bermesin besar dan boros.
- **Kelemahan utama:** 5 mobil USA diprediksi Europe, sehingga precision Europe hanya 0,650. Mobil kompak USA era 1970-an mirip mobil kompak Europe/Japan secara teknis.

> [!NOTE]
> Macro-F1 test (0,843) lebih tinggi dari CV (0,805 ± 0,041). Dengan hanya 82 data test (Europe 15, Japan 16), satu prediksi berbeda mengubah recall ~6,7 poin, sehingga angka test adalah estimasi kasar.

## 🖥️ 5. Demo Aplikasi Streamlit

Aplikasi menerima **input mentah** (nilai kosong diperbolehkan), menampilkan kelas prediksi, probabilitas tiap kelas, dan metrik evaluasi.

<p align="center">
  <img src="reports/app_prediksi.png" alt="Tab Prediksi" width="600">
</p>

<p align="center">
  <img src="reports/app_metrik.png" alt="Tab Metrik Evaluasi" width="600">
</p>

## ⚠️ 6. Keterbatasan

Data hanya mobil 1970-1982, tidak layak untuk mobil modern. Mobil dengan nama sama pada tahun berbeda nyaris identik, sehingga split acak dapat menaruh "kembaran" di train dan test (skor test sedikit optimistis). Tanpa merek, prediksi dibatasi tumpang-tindih spesifikasi antar negara; ini harga yang sengaja diterima demi menghindari leakage.

## ♻️ 7. Reproduksibilitas

`random_state=42` di semua tahap. `models/model_kasus06.joblib` berisi pipeline lengkap (rekayasa fitur -> imputasi -> scaling -> Random Forest) beserta metadata (kelas, fitur, rentang input, hasil CV, metrik test, versi scikit-learn), tanpa path absolut maupun kredensial.

`requirements.txt` mengunci `scikit-learn==1.9.1`: pada scikit-learn 1.6-1.7, Random Forest menghasilkan angka sedikit berbeda (Macro-F1 test 0,835 vs 0,843) meskipun `random_state` sama.
