import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Semua berkas dicari relatif terhadap app.py, bukan folder kerja. Di Streamlit
# Community Cloud folder kerja adalah akar repo, sehingga 'model_terpilih.joblib'
# tanpa awalan folder tidak akan ditemukan.
FOLDER = Path(__file__).parent

# Angka tolok ukur (model yang selalu menjawab "bukan perokok"), dari README.
TOLOK_MACRO_F1 = 0.4429
TOLOK_AKURASI = 0.7948

LABEL_SEX = {"female": "Perempuan", "male": "Laki-laki"}
LABEL_REGION = {
    "northeast": "Northeast (timur laut)",
    "northwest": "Northwest (barat laut)",
    "southeast": "Southeast (tenggara)",
    "southwest": "Southwest (barat daya)",
}

st.set_page_config(page_title="Prediksi Status Perokok", page_icon="🩺", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;700;800&display=swap');
.block-container { padding-top: 2rem; max-width: 1100px; }
footer { visibility: hidden; }
.hero {
  background: linear-gradient(135deg, #0f766e 0%, #155e75 60%, #1e3a5f 100%);
  border-radius: 20px; padding: 2rem 2.2rem; margin-bottom: 1.4rem; color: #ffffff;
}
.hero h1 {
  font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800;
  font-size: 2.1rem; margin: 0 0 .4rem 0; color: #ffffff; padding: 0;
}
.hero p { margin: 0 0 1rem 0; font-size: 1.02rem; color: #d5f0ee; max-width: 46rem; }
.chip {
  display: inline-block; background: rgba(255,255,255,.16); color: #ffffff;
  border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
  padding: .18rem .75rem; margin: 0 .4rem .3rem 0; font-size: .82rem;
}
.badge {
  border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: .8rem;
  font-family: 'Plus Jakarta Sans', sans-serif;
}
.badge .judul { font-size: .78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
.badge .nilai { font-size: 1.7rem; font-weight: 800; line-height: 1.25; }
.badge.ya { background: #fff1e6; color: #9a3412; border: 1px solid #fdba74; }
.badge.tidak { background: #e6f6f3; color: #0f5f57; border: 1px solid #7ccfc2; }
.kosong { text-align: center; padding: 2.5rem 1rem; color: #5b7580; }
.kosong .ikon { font-size: 2.4rem; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def muat_artefak():
    """Dimuat satu kali saja selama aplikasi hidup, bukan setiap interaksi."""
    model = joblib.load(FOLDER / "model_terpilih.joblib")
    with open(FOLDER / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def angka(x, desimal=4):
    return f"{x:.{desimal}f}".replace(".", ",")


def kategori_bmi(bmi):
    if bmi < 18.5:
        return "berat badan kurang"
    if bmi < 25:
        return "normal"
    if bmi < 30:
        return "berat badan berlebih"
    return "obesitas"


model, meta = muat_artefak()
POS = meta["kelas_positif"]  # 'yes' = perokok
rentang = meta["rentang_numerik"]

# ------------------------------------------------------------------ header
st.markdown(
    f"""
<div class="hero">
  <h1>Prediksi Status Perokok</h1>
  <p>Masukkan lima data peserta asuransi kesehatan, lalu model memperkirakan
  apakah peserta tersebut perokok atau bukan.</p>
  <span class="chip">{meta['nama_model']}</span>
  <span class="chip">scikit-learn {meta['versi_sklearn']}</span>
  <span class="chip">Data simulasi</span>
  <span class="chip">Bukan untuk keputusan nyata</span>
</div>
""",
    unsafe_allow_html=True,
)

tab_prediksi, tab_model, tab_batch = st.tabs(
    ["🩺 Prediksi", "📊 Tentang model", "📁 Uji banyak baris"]
)

# ----------------------------------------------------------------- prediksi
with tab_prediksi:
    kiri, kanan = st.columns([5, 6], gap="large")

    with kiri:
        with st.form("form_prediksi"):
            st.markdown("#### Data peserta")
            umur = st.slider(
                "Umur (tahun)",
                min_value=int(rentang["age"][0]),
                max_value=int(rentang["age"][1]),
                value=35,
            )
            bmi = st.slider(
                "BMI (kg/m²)",
                min_value=math.floor(rentang["bmi"][0] * 10) / 10,
                max_value=math.ceil(rentang["bmi"][1] * 10) / 10,
                value=30.0,
                step=0.1,
            )
            anak = st.slider(
                "Jumlah anak / tanggungan",
                min_value=int(rentang["children"][0]),
                max_value=int(rentang["children"][1]),
                value=0,
            )
            sex = st.radio(
                "Jenis kelamin",
                meta["nilai_kategorik"]["sex"],
                format_func=lambda x: LABEL_SEX.get(x, x),
                horizontal=True,
            )
            region = st.selectbox(
                "Wilayah tempat tinggal (AS)",
                meta["nilai_kategorik"]["region"],
                format_func=lambda x: LABEL_REGION.get(x, x),
            )
            kirim = st.form_submit_button("Prediksi status merokok", type="primary")

        if kirim:
            isian = {
                "age": umur, "sex": sex, "bmi": bmi,
                "children": anak, "region": region,
            }
            # Urutan kolom disamakan dengan urutan saat model dilatih.
            baris = pd.DataFrame([isian])[meta["kolom_input"]]
            st.session_state["hasil"] = {
                "isian": isian,
                "kelas": str(model.predict(baris)[0]),
                "peluang": (
                    [float(p) for p in model.predict_proba(baris)[0]]
                    if hasattr(model, "predict_proba") else None
                ),
                "kelas_model": [str(k) for k in model.classes_],
            }

    with kanan:
        with st.container(border=True):
            hasil = st.session_state.get("hasil")
            if hasil is None:
                st.markdown(
                    '<div class="kosong"><div class="ikon">🩺</div>'
                    "<p>Isi data di sebelah kiri, lalu tekan <b>Prediksi status merokok</b>."
                    "</p></div>",
                    unsafe_allow_html=True,
                )
            else:
                perokok = hasil["kelas"] == POS
                st.markdown(
                    '<div class="badge {}"><div class="judul">Hasil prediksi</div>'
                    '<div class="nilai">{}</div></div>'.format(
                        "ya" if perokok else "tidak",
                        "Diperkirakan perokok" if perokok else "Diperkirakan bukan perokok",
                    ),
                    unsafe_allow_html=True,
                )

                i = hasil["isian"]
                st.markdown(
                    f"**{i['age']} tahun** · **{LABEL_SEX.get(i['sex'], i['sex'])}** · "
                    f"BMI **{i['bmi']:.1f}** ({kategori_bmi(i['bmi'])}) · "
                    f"**{i['children']}** anak · **{LABEL_REGION.get(i['region'], i['region'])}**"
                )

                peluang = hasil["peluang"]
                if peluang is not None:
                    hanya_nol_satu = all(p in (0.0, 1.0) for p in peluang)
                    if hanya_nol_satu:
                        st.info(
                            "Model ini memakai k=1, sehingga hanya menghasilkan 0 atau 1. "
                            "Itu bukan tingkat keyakinan."
                        )
                    else:
                        st.markdown("**Peluang tiap kelas**")
                        for kelas, p in zip(hasil["kelas_model"], peluang):
                            nama = "Perokok" if kelas == POS else "Bukan perokok"
                            st.progress(p, text=f"{nama}: {p:.0%}")

                st.caption(
                    "Ini dugaan statistik, bukan kepastian. Kelima fitur lemah untuk "
                    "membedakan perokok, jadi jangan dipakai untuk menentukan premi "
                    "atau menilai individu."
                )

# ------------------------------------------------------------------- model
with tab_model:
    st.markdown("#### Seberapa baik model ini?")
    st.write(
        "Angka di bawah dihitung pada data uji (268 baris, 55 perokok) dan "
        "dibandingkan dengan tolok ukur, yaitu model yang selalu menjawab "
        "\"bukan perokok\"."
    )
    uji = meta.get("metrik_uji", {})
    m1, m2, m3 = st.columns(3)
    if "macro_f1" in uji:
        m1.metric(
            "Macro-F1", angka(uji["macro_f1"]),
            delta=f"+{angka(uji['macro_f1'] - TOLOK_MACRO_F1)} dari tolok ukur",
        )
    if "f1_perokok" in uji:
        m2.metric("F1 kelas perokok", angka(uji["f1_perokok"]),
                  delta="tolok ukur: 0,0000")
    if "accuracy" in uji:
        m3.metric(
            "Akurasi", angka(uji["accuracy"]),
            delta=f"-{angka(TOLOK_AKURASI - uji['accuracy'])} dari tolok ukur",
        )

    st.markdown("#### Cara membaca angka ini")
    st.markdown(
        "- **Macro-F1** sedikit di atas tolok ukur, tetapi selisihnya kecil.\n"
        "- **Akurasi justru di bawah tolok ukur.** Kelas perokok hanya 20% data, "
        "jadi menjawab \"bukan perokok\" terus-menerus sudah akurat sekitar 79%.\n"
        "- **Sinyal pada fitur lemah.** Umur, BMI, jumlah anak, jenis kelamin, dan "
        "wilayah hampir tidak berkorelasi dengan status merokok."
    )

    with st.expander("Tentang data dan keterbatasan"):
        st.write(
            "Model dilatih pada Medical Cost Personal Datasets (Choi, Kaggle), "
            "data simulasi yang tidak mewakili peserta asuransi nyata. Kolom "
            "`charges` sengaja tidak dipakai karena baru diketahui setelah klaim "
            "terjadi dan menyebabkan kebocoran data."
        )
        if "catatan_peluang" in meta:
            st.write(meta["catatan_peluang"])
        st.warning(
            "Hasil tidak boleh dipakai untuk keputusan nyata, misalnya penentuan "
            "premi atau penilaian individu."
        )

# ------------------------------------------------------------------- batch
with tab_batch:
    st.markdown("#### Uji banyak baris sekaligus")
    st.write(
        "Unggah CSV berisi kolom "
        + ", ".join(f"`{k}`" for k in meta["kolom_input"])
        + ". Jika ada kolom `y_prediksi_colab`, aplikasi akan memeriksa apakah "
        "prediksinya sama dengan prediksi di Colab."
    )

    contoh = FOLDER / "lima_baris_uji.csv"
    if contoh.exists():
        st.download_button(
            "Unduh contoh berkas (lima_baris_uji.csv)",
            data=contoh.read_bytes(),
            file_name="lima_baris_uji.csv",
            mime="text/csv",
        )

    berkas = st.file_uploader("Berkas CSV", type="csv")
    if berkas is not None:
        data = pd.read_csv(berkas)
        kurang = [k for k in meta["kolom_input"] if k not in data.columns]
        if kurang:
            st.error(f"Kolom berikut tidak ada di berkas: {kurang}")
        else:
            data["y_prediksi_aplikasi"] = model.predict(data[meta["kolom_input"]])
            st.dataframe(data)

            if "y_prediksi_colab" in data.columns:
                cocok = (data["y_prediksi_colab"] == data["y_prediksi_aplikasi"]).all()
                if cocok:
                    st.success("Seluruh prediksi aplikasi sama dengan prediksi Colab.")
                else:
                    st.error(
                        "Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, "
                        "dan apakah berkas model yang diunggah sudah versi terbaru."
                    )

st.caption(
    "Proyek Akhir Pembelajaran Mesin (INF62325) · UIN Siber Syekh Nurjati Cirebon"
)