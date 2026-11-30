"""fitur.py - Audit data, rekayasa fitur, dan preprocessing (Kasus 6: Negara Asal Mobil).

Semua transformasi yang "belajar" dari data (imputasi median, scaling) berada di dalam
sklearn Pipeline sehingga statistiknya hanya dihitung dari data train (anti data leakage).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# ---------------------------------------------------------------- konfigurasi
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "kasus06_cars.csv"
MODEL_PATH = BASE_DIR / "models" / "model_kasus06.joblib"

TARGET = "Origin"
KOLOM_NUMERIK = [
    "Miles_per_Gallon", "Cylinders", "Displacement",
    "Horsepower", "Weight_in_lbs", "Acceleration",
]
KOLOM_MENTAH = KOLOM_NUMERIK + ["Year"]            # input mentah ke pipeline (tanpa Name)
FITUR_DASAR = KOLOM_NUMERIK + ["Model_Year"]       # 6 numerik asli + tahun hasil ekstraksi
KOLOM_BARU = ["HP_per_Weight", "Disp_per_Cyl"]     # fitur turunan (rasio)
FITUR_AKHIR = FITUR_DASAR + KOLOM_BARU             # default; yang terpakai ditentukan di latih.py

# Pemetaan salah ketik / alias merek yang ditemukan saat audit (hanya untuk analisis merek)
KOREKSI_MEREK = {
    "chevroelt": "chevrolet", "chevy": "chevrolet",
    "toyouta": "toyota", "maxda": "mazda",
    "vokswagen": "volkswagen", "vw": "volkswagen",
    "mercedes": "mercedes-benz",
}


# ---------------------------------------------------------------- pemuatan data
def muat_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Baca CSV apa adanya (belum ada pembersihan apa pun)."""
    return pd.read_csv(path)


# ---------------------------------------------------------------- audit data
def audit_data(df: pd.DataFrame) -> dict:
    """Audit deskriptif: duplikat, missing, nilai tidak wajar, tipe data, distribusi kelas.
    Hanya MELAPORKAN masalah; tidak ada statistik dari audit ini yang dipakai untuk preprocessing."""
    hasil = {
        "bentuk": df.shape,
        "tipe_data": df.dtypes.astype(str).to_dict(),
        "duplikat_baris_penuh": int(df.duplicated().sum()),
        "duplikat_nama": int(df["Name"].duplicated().sum()),
        "missing": df.isna().sum()[lambda s: s > 0].to_dict(),
        "distribusi_kelas": df[TARGET].value_counts().to_dict(),
    }
    nilai_tak_wajar = {}
    for kol in KOLOM_NUMERIK:
        n_nonpositif = int((df[kol] <= 0).sum())
        if n_nonpositif:
            nilai_tak_wajar[kol] = n_nonpositif
    tahun = pd.to_datetime(df["Year"], errors="coerce")
    hasil["tahun_tidak_valid"] = int(tahun.isna().sum())
    hasil["rentang_tahun"] = (int(tahun.dt.year.min()), int(tahun.dt.year.max()))
    hasil["tahun_tidak_ada"] = sorted(
        set(range(hasil["rentang_tahun"][0], hasil["rentang_tahun"][1] + 1)) - set(tahun.dt.year)
    )
    hasil["nilai_tak_wajar_nonpositif"] = nilai_tak_wajar
    hasil["nama_mencurigakan"] = sorted(
        df.loc[df["Name"].str.contains("Acceleration", case=False), "Name"].unique().tolist()
    )
    return hasil


def pasangan_berkorelasi(X: pd.DataFrame, kolom: list[str], ambang: float = 0.8) -> tuple[pd.DataFrame, list]:
    """Korelasi Pearson antar kolom numerik + daftar pasangan |r| >= ambang.
    Dipanggil HANYA dengan data train."""
    korelasi = X[kolom].corr()
    pasangan = []
    for i, a in enumerate(kolom):
        for b in kolom[i + 1:]:
            r = korelasi.loc[a, b]
            if abs(r) >= ambang:
                pasangan.append((a, b, float(round(r, 3))))
    pasangan.sort(key=lambda t: -abs(t[2]))
    return korelasi, pasangan


# ---------------------------------------------------------------- analisis merek
def ekstrak_merek(nama: pd.Series) -> pd.Series:
    """Kata pertama dari Name, dinormalkan (huruf kecil + koreksi salah ketik)."""
    merek = nama.astype(str).str.strip().str.lower().str.split().str[0]
    merek = merek.map(lambda m: re.sub(r"[^a-z0-9\-]", "", m))
    return merek.replace(KOREKSI_MEREK)


def analisis_merek(df: pd.DataFrame) -> dict:
    """Ukur seberapa kuat merek 'menebak' Origin (kemurnian = porsi kelas mayoritas per merek)."""
    d = df.assign(Merek=ekstrak_merek(df["Name"]))
    tabel = pd.crosstab(d["Merek"], d[TARGET])
    murni = (tabel.max(axis=1) == tabel.sum(axis=1))
    akurasi_lookup = float(tabel.max(axis=1).sum() / tabel.sum().sum())
    return {
        "n_merek": int(tabel.shape[0]),
        "n_merek_murni": int(murni.sum()),
        "akurasi_lookup_merek": akurasi_lookup,
        "tabel": tabel,
        "merek_campuran": tabel[~murni],
    }


# ---------------------------------------------------------------- rekayasa fitur
def ekstrak_tahun(X: pd.DataFrame) -> pd.DataFrame:
    """Ubah kolom 'Year' (YYYY-MM-DD / tahun) menjadi 'Model_Year' (float).
    Fungsi tingkat-modul agar bisa di-pickle oleh joblib."""
    X = X.copy()
    tahun = pd.to_datetime(X["Year"], errors="coerce").dt.year
    angka = pd.to_numeric(X["Year"], errors="coerce")   # fallback: input berupa angka tahun
    tahun = tahun.where(~(angka.between(1900, 2100)), angka)
    X["Model_Year"] = tahun.astype(float)
    return X.drop(columns=["Year"])


def rekayasa_fitur(X: pd.DataFrame) -> pd.DataFrame:
    """Ekstraksi tahun + dua fitur rasio. Murni per-baris (tanpa statistik dari data),
    jadi aman dari leakage. NaN pada input tetap NaN pada rasio; imputer di pipeline
    yang mengisinya (median train)."""
    X = ekstrak_tahun(X)
    X["HP_per_Weight"] = X["Horsepower"] / X["Weight_in_lbs"] * 1000.0   # tenaga per berat
    X["Disp_per_Cyl"] = X["Displacement"] / X["Cylinders"]               # volume per silinder
    return X


def buat_preprocessor(fitur: list[str] | None = None) -> Pipeline:
    """Rekayasa fitur -> pilih kolom -> imputasi median -> StandardScaler.
    Semua tahap yang belajar (imputer, scaler) hanya di-fit pada data train."""
    fitur = list(fitur) if fitur is not None else list(FITUR_AKHIR)
    angka = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    ct = ColumnTransformer(
        [("num", angka, fitur)],
        remainder="drop",          # Name & kolom lain otomatis dibuang
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("rekayasa", FunctionTransformer(rekayasa_fitur, validate=False)),
        ("kolom", ct),
    ])


def siapkan_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Pisahkan fitur mentah (tanpa Name & Origin) dan target."""
    return df[KOLOM_MENTAH].copy(), df[TARGET].copy()
