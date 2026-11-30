"""latih.py - Training end-to-end Kasus 6 (Negara Asal Mobil: USA / Europe / Japan).

Urutan (anti data leakage):
  1. Muat data + audit (deskriptif saja)
  2. Train-test split BERLAPIS (stratified) di awal
  3. Eksperimen merek (hanya di data train, via CV) -> keputusan membuang merek
  4. Redundansi (korelasi di train) + eksperimen set fitur via CV di train
  5. Bandingkan >= 2 model dengan Pipeline + StratifiedKFold CV di data train
  6. Latih ulang model terbaik di seluruh data train
  7. Evaluasi di data test SATU KALI
  8. Simpan pipeline + metadata ke models/model_kasus06.joblib

Jalankan:  python latih.py
"""
from __future__ import annotations

import json
import platform
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import fitur as F

warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_FOLD = 5
AMBANG_KORELASI = 0.8
SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
}
REPORT_DIR = F.BASE_DIR / "reports"

# Kandidat set fitur; dipilih lewat CV di data TRAIN saja
SET_FITUR = {
    "A. Dasar (6 numerik + Model_Year)": F.FITUR_DASAR,
    "B. Dasar + rasio (HP_per_Weight, Disp_per_Cyl)": F.FITUR_DASAR + F.KOLOM_BARU,
    "C. B tanpa Miles_per_Gallon": [k for k in F.FITUR_DASAR + F.KOLOM_BARU if k != "Miles_per_Gallon"],
    "D. B tanpa Displacement & Cylinders (redundan)": [
        k for k in F.FITUR_DASAR + F.KOLOM_BARU if k not in ("Displacement", "Cylinders")],
}


def kandidat_model() -> dict[str, object]:
    """Model kandidat; class_weight='balanced' karena kelas tidak seimbang (USA mayoritas)."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    }


def buat_pipeline(model, fitur: list[str]) -> Pipeline:
    return Pipeline([("prep", F.buat_preprocessor(fitur)), ("clf", model)])


def pipeline_dengan_merek(model) -> Pipeline:
    """HANYA untuk eksperimen pembuktian: menambahkan merek (one-hot) sebagai fitur."""
    angka = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    ct = ColumnTransformer([
        ("num", angka, F.FITUR_DASAR),
        ("merek", OneHotEncoder(handle_unknown="ignore"), ["Merek"]),
    ], remainder="drop")

    def siap(X):
        X = F.ekstrak_tahun(X)
        X["Merek"] = F.ekstrak_merek(X["Name"])
        return X

    return Pipeline([("fe", FunctionTransformer(siap, validate=False)), ("ct", ct), ("clf", model)])


def cetak_audit(df: pd.DataFrame) -> dict:
    a = F.audit_data(df)
    print("=" * 70, "\n1. AUDIT DATA (data mentah, deskriptif saja)\n", "=" * 70, sep="")
    print(f"Bentuk                : {a['bentuk']}")
    print(f"Tipe data             : {a['tipe_data']}")
    print(f"Duplikat baris penuh  : {a['duplikat_baris_penuh']}")
    print(f"Duplikat Name         : {a['duplikat_nama']} (bukan duplikat data; tiap baris punya spesifikasi/tahun berbeda)")
    print(f"Missing value         : {a['missing']}")
    print(f"Nilai tak wajar (<=0) : {a['nilai_tak_wajar_nonpositif'] or 'tidak ada'}")
    print(f"Tahun tidak valid     : {a['tahun_tidak_valid']}; rentang {a['rentang_tahun']}; tahun tak ada {a['tahun_tidak_ada']}")
    print(f"Nama mencurigakan     : {a['nama_mencurigakan']}")
    print(f"Distribusi kelas      : {a['distribusi_kelas']}")
    return a


def main() -> None:
    # ------------------------------------------------------------ 1. data + audit
    df = F.muat_data()
    audit = cetak_audit(df)

    # ------------------------------------------------------------ 2. SPLIT DI AWAL
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[F.TARGET], random_state=RANDOM_STATE)
    X_train, y_train = F.siapkan_xy(train_df)
    X_test, y_test = F.siapkan_xy(test_df)
    print("\n" + "=" * 70, "\n2. TRAIN-TEST SPLIT (stratified, sebelum preprocessing apa pun)\n", "=" * 70, sep="")
    print(f"Train: {len(train_df)} baris | Test: {len(test_df)} baris")
    print("Proporsi train:", y_train.value_counts(normalize=True).round(3).to_dict())
    print("Proporsi test :", y_test.value_counts(normalize=True).round(3).to_dict())

    cv = StratifiedKFold(n_splits=N_FOLD, shuffle=True, random_state=RANDOM_STATE)

    # ------------------------------------------------------------ 3. analisis merek
    print("\n" + "=" * 70, "\n3. ANALISIS MEREK dari Name\n", "=" * 70, sep="")
    am = F.analisis_merek(df)
    print(f"Jumlah merek unik (setelah koreksi salah ketik): {am['n_merek']}")
    print(f"Merek yang SELALU satu Origin                  : {am['n_merek_murni']} dari {am['n_merek']}")
    print(f"Akurasi 'tebak mayoritas per merek'            : {am['akurasi_lookup_merek']:.3f}")

    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    skor_tanpa = cross_validate(buat_pipeline(lr, F.FITUR_DASAR), X_train, y_train, cv=cv, scoring=SCORING)
    skor_dengan = cross_validate(
        pipeline_dengan_merek(lr),
        train_df[F.KOLOM_MENTAH + ["Name"]], y_train, cv=cv, scoring=SCORING)
    eksperimen_merek = {
        "tanpa_merek_f1_macro": float(skor_tanpa["test_f1_macro"].mean()),
        "dengan_merek_f1_macro": float(skor_dengan["test_f1_macro"].mean()),
        "tanpa_merek_accuracy": float(skor_tanpa["test_accuracy"].mean()),
        "dengan_merek_accuracy": float(skor_dengan["test_accuracy"].mean()),
    }
    print("Eksperimen CV (Logistic Regression, data train saja):")
    print(f"  Tanpa merek : F1-macro={eksperimen_merek['tanpa_merek_f1_macro']:.4f} | Acc={eksperimen_merek['tanpa_merek_accuracy']:.4f}")
    print(f"  Dengan merek: F1-macro={eksperimen_merek['dengan_merek_f1_macro']:.4f} | Acc={eksperimen_merek['dengan_merek_accuracy']:.4f}")
    print("KEPUTUSAN: merek DIBUANG dari fitur (proxy langsung target / data leakage).")

    # ------------------------------------------------------------ 4. redundansi + set fitur
    print("\n" + "=" * 70, "\n4. REDUNDANSI FITUR & PEMILIHAN SET FITUR (data train saja)\n", "=" * 70, sep="")
    X_eng = F.rekayasa_fitur(X_train)           # rasio per-baris, tanpa statistik data
    kor, pasangan = F.pasangan_berkorelasi(X_eng, F.KOLOM_NUMERIK + ["Model_Year"], AMBANG_KORELASI)
    print(f"Pasangan fitur asli dengan |r| >= {AMBANG_KORELASI} (Pearson, data train):")
    for a, b, r in pasangan:
        print(f"  {a:18s} - {b:18s} r = {r:+.3f}")
    print("Korelasi tiap fitur dengan Model_Year & MPG (rujukan):")
    print(kor[["Miles_per_Gallon"]].round(2).T.to_string())

    baris_set = []
    for nama_set, kolom in SET_FITUR.items():
        skor_model = {}
        for nm in ("Logistic Regression", "Random Forest"):
            s = cross_validate(buat_pipeline(kandidat_model()[nm], kolom), X_train, y_train,
                               cv=cv, scoring=SCORING)
            skor_model[nm] = float(s["test_f1_macro"].mean())
        baris_set.append({
            "Set fitur": nama_set, "n_fitur": len(kolom),
            "F1_LR": skor_model["Logistic Regression"],
            "F1_RF": skor_model["Random Forest"],
            "F1_rata2": float(np.mean(list(skor_model.values()))),
        })
    tabel_set = pd.DataFrame(baris_set)
    print("\nCV Macro-F1 per set fitur (data train):")
    print(tabel_set.round(4).to_string(index=False))
    idx_terpilih = int(tabel_set["F1_rata2"].idxmax())
    nama_set_terpilih = tabel_set.loc[idx_terpilih, "Set fitur"]
    fitur_terpilih = SET_FITUR[nama_set_terpilih]
    print(f"\nSet fitur terpilih (F1 rata-rata LR & RF tertinggi): {nama_set_terpilih}")
    print("Fitur akhir:", fitur_terpilih)

    # ------------------------------------------------------------ 5. CV antar model
    print("\n" + "=" * 70, f"\n5. PERBANDINGAN MODEL ({N_FOLD}-fold Stratified CV, data train, set terpilih)\n", "=" * 70, sep="")
    baris_cv = []
    for nama, model in kandidat_model().items():
        s = cross_validate(buat_pipeline(model, fitur_terpilih), X_train, y_train, cv=cv, scoring=SCORING)
        baris_cv.append({
            "Model": nama,
            "Accuracy": s["test_accuracy"].mean(), "Accuracy_std": s["test_accuracy"].std(),
            "Balanced_Acc": s["test_balanced_accuracy"].mean(),
            "F1_macro": s["test_f1_macro"].mean(), "F1_macro_std": s["test_f1_macro"].std(),
        })
    tabel_cv = pd.DataFrame(baris_cv).sort_values("F1_macro", ascending=False).reset_index(drop=True)
    print(tabel_cv.round(4).to_string(index=False))
    nama_terbaik = tabel_cv.loc[0, "Model"]
    print(f"\nModel terbaik (F1-macro CV tertinggi): {nama_terbaik}")

    # ------------------------------------------------------------ 6. latih ulang
    pipe = buat_pipeline(kandidat_model()[nama_terbaik], fitur_terpilih)
    pipe.fit(X_train, y_train)

    # ------------------------------------------------------------ 7. TEST - SATU KALI
    print("\n" + "=" * 70, "\n7. EVALUASI DATA TEST (satu kali)\n", "=" * 70, sep="")
    y_pred = pipe.predict(X_test)
    kelas = list(pipe.classes_)
    metrik_test = {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }
    metrik_test = {k: float(v) for k, v in metrik_test.items()}
    laporan = classification_report(y_test, y_pred, labels=kelas, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=kelas)
    print(classification_report(y_test, y_pred, labels=kelas, digits=3, zero_division=0))
    print("Confusion matrix (baris=aktual, kolom=prediksi), urutan:", kelas)
    print(cm)

    REPORT_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=kelas).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix Test - {nama_terbaik}")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ 8. simpan
    clf = pipe.named_steps["clf"]
    pentingnya = (dict(zip(fitur_terpilih, [round(float(v), 4) for v in clf.feature_importances_]))
                  if hasattr(clf, "feature_importances_") else None)
    median_imputasi = dict(zip(
        fitur_terpilih, pipe.named_steps["prep"].named_steps["kolom"].named_transformers_["num"]
        .named_steps["imputer"].statistics_.round(3).tolist()))
    meta = {
        "pipeline": pipe,
        "model_name": nama_terbaik,
        "classes": kelas,
        "raw_input_columns": F.KOLOM_MENTAH,
        "final_features": fitur_terpilih,
        "feature_set_name": nama_set_terpilih,
        "feature_set_cv": tabel_set.to_dict(orient="records"),
        "high_corr_pairs": pasangan,
        "feature_importance": pentingnya,
        "dropped_columns": {
            "Name": "teks identitas; merek = proxy langsung Origin (leakage)",
        },
        "train_ranges": {  # untuk batas slider & nilai default aplikasi (dari data train)
            k: {"min": float(X_train[k].min()), "max": float(X_train[k].max()),
                "median": float(X_train[k].median())} for k in F.KOLOM_NUMERIK},
        "year_range": [int(pd.to_datetime(X_train["Year"]).dt.year.min()),
                       int(pd.to_datetime(X_train["Year"]).dt.year.max())],
        "imputer_medians_train": median_imputasi,
        "cv_results": tabel_cv.to_dict(orient="records"),
        "test_metrics": metrik_test,
        "test_report": laporan,
        "confusion_matrix": cm.tolist(),
        "brand_experiment": eksperimen_merek,
        "n_train": int(len(train_df)), "n_test": int(len(test_df)),
        "random_state": RANDOM_STATE, "test_size": TEST_SIZE, "cv_folds": N_FOLD,
        "sklearn_version": sklearn.__version__, "python_version": platform.python_version(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    F.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(meta, F.MODEL_PATH, compress=3)

    ringkas = {k: v for k, v in meta.items() if k not in ("pipeline", "test_report")}
    (REPORT_DIR / "ringkasan.json").write_text(
        json.dumps({**ringkas, "audit": {k: (list(v) if isinstance(v, tuple) else v)
                                         for k, v in audit.items()}}, indent=2, default=str),
        encoding="utf-8")
    print(f"\nModel + metadata disimpan: {F.MODEL_PATH.relative_to(F.BASE_DIR)}")
    print(f"Laporan tambahan         : {REPORT_DIR.relative_to(F.BASE_DIR)}/")
    if pentingnya:
        print("Feature importance:", dict(sorted(pentingnya.items(), key=lambda t: -t[1])))


if __name__ == "__main__":
    main()
