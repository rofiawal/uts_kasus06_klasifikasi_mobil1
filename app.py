"""app.py - Aplikasi Streamlit: prediksi negara asal mobil (USA / Europe / Japan).

Jalankan:  streamlit run app.py
Model dibuat oleh `python latih.py` (models/model_kasus06.joblib).
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import fitur as F  # wajib di-import agar joblib dapat memuat fungsi ekstrak_tahun

st.set_page_config(page_title="Prediksi Negara Asal Mobil", page_icon="🚗", layout="wide")


@st.cache_resource
def muat_model():
    if not F.MODEL_PATH.exists():
        return None
    return joblib.load(F.MODEL_PATH)


meta = muat_model()
st.title("🚗 Prediksi Negara Asal Mobil")
st.caption("Kasus 6 - Klasifikasi multikelas (USA / Europe / Japan) dengan scikit-learn Pipeline")

if meta is None:
    st.error("File `models/model_kasus06.joblib` belum ada. Jalankan `python latih.py` terlebih dahulu.")
    st.stop()

pipe = meta["pipeline"]
rng = meta["train_ranges"]
y0, y1 = meta["year_range"]

tab_prediksi, tab_evaluasi = st.tabs(["🔮 Prediksi", "📊 Metrik Evaluasi"])

# ------------------------------------------------------------------ tab prediksi
with tab_prediksi:
    st.subheader("Masukkan spesifikasi mobil (input mentah)")
    st.info(
        "Merek/nama mobil **tidak** diminta: kolom `Name` dibuang dari model karena merek "
        "adalah proxy langsung dari negara asal (risiko data leakage)."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        cyl = st.selectbox("Cylinders", [3, 4, 5, 6, 8], index=1)
        disp = st.number_input("Displacement (cu in)", 50.0, 600.0, float(round(rng["Displacement"]["median"])), 1.0)
    with c2:
        hp_tahu = st.checkbox("Horsepower diketahui", value=True)
        hp = st.number_input("Horsepower", 30.0, 400.0, float(round(rng["Horsepower"]["median"])), 1.0, disabled=not hp_tahu)
        mpg_tahu = st.checkbox("Miles per Gallon diketahui", value=True)
        mpg = st.number_input("Miles per Gallon", 5.0, 60.0, float(round(rng["Miles_per_Gallon"]["median"], 1)), 0.5, disabled=not mpg_tahu)
    with c3:
        berat = st.number_input("Weight (lbs)", 1000, 6000, int(rng["Weight_in_lbs"]["median"]), 10)
        akselerasi = st.number_input("Acceleration (detik 0-60 mph)", 5.0, 30.0, float(round(rng["Acceleration"]["median"], 1)), 0.1)
        tahun = st.slider("Tahun model", y0, y1, int(round((y0 + y1) / 2)))

    if not hp_tahu or not mpg_tahu:
        st.caption("Nilai kosong akan diimputasi dengan median data train (di dalam pipeline).")

    if st.button("Prediksi", type="primary"):
        baris = pd.DataFrame([{
            "Miles_per_Gallon": mpg if mpg_tahu else np.nan,
            "Cylinders": cyl,
            "Displacement": disp,
            "Horsepower": hp if hp_tahu else np.nan,
            "Weight_in_lbs": berat,
            "Acceleration": akselerasi,
            "Year": f"{tahun}-01-01",
        }])[meta["raw_input_columns"]]

        proba = pipe.predict_proba(baris)[0]
        kelas = list(pipe.classes_)
        prediksi = kelas[int(np.argmax(proba))]

        st.success(f"Prediksi negara asal: **{prediksi}** (probabilitas {proba.max():.1%})")
        df_p = pd.DataFrame({"Kelas": kelas, "Probabilitas": proba}).set_index("Kelas")
        col_a, col_b = st.columns([1, 2])
        col_a.dataframe(df_p.style.format("{:.2%}"))
        col_b.bar_chart(df_p)
        if proba.max() < 0.6:
            st.warning("Keyakinan model rendah (<60%): spesifikasi ini mirip lebih dari satu kelas.")

# ------------------------------------------------------------------ tab evaluasi
with tab_evaluasi:
    tm = meta["test_metrics"]
    st.subheader(f"Model terpilih: {meta['model_name']}")
    st.caption(
        f"Train {meta['n_train']} baris | Test {meta['n_test']} baris (dievaluasi satu kali) | "
        f"CV {meta['cv_folds']}-fold | random_state={meta['random_state']}"
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{tm['accuracy']:.3f}")
    m2.metric("Balanced Accuracy", f"{tm['balanced_accuracy']:.3f}")
    m3.metric("F1-macro", f"{tm['f1_macro']:.3f}")
    m4.metric("F1-weighted", f"{tm['f1_weighted']:.3f}")

    st.markdown("**Perbandingan model (Cross-Validation pada data train)**")
    cv_df = pd.DataFrame(meta["cv_results"]).set_index("Model")
    st.dataframe(cv_df.style.format("{:.4f}"))

    st.markdown("**Laporan klasifikasi per kelas (data test)**")
    lap = pd.DataFrame(meta["test_report"]).T.loc[meta["classes"] + ["macro avg", "weighted avg"]]
    st.dataframe(lap.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}))

    st.markdown("**Confusion matrix (baris = aktual, kolom = prediksi)**")
    cm = pd.DataFrame(meta["confusion_matrix"],
                      index=[f"Aktual {k}" for k in meta["classes"]],
                      columns=[f"Prediksi {k}" for k in meta["classes"]])
    st.dataframe(cm)

    with st.expander("Keputusan fitur & eksperimen merek"):
        st.write("**Fitur akhir:**", ", ".join(meta["final_features"]))
        st.write("**Kolom dibuang:**", meta["dropped_columns"])
        be = meta["brand_experiment"]
        st.write(
            f"CV F1-macro (Logistic Regression, data train): tanpa merek = {be['tanpa_merek_f1_macro']:.3f}, "
            f"dengan merek = {be['dengan_merek_f1_macro']:.3f} -> lonjakan tidak wajar menandakan kebocoran label."
        )
        st.write("**Median imputasi (dari data train):**", meta["imputer_medians_train"])
