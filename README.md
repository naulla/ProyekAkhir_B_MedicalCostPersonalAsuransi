# Prediksi Status Merokok Peserta Asuransi Kesehatan dengan k-NN dan Naïve Bayes

Proyek Akhir **Pembelajaran Mesin (INF62325)** · S1 Informatika, Fakultas Ilmu Tarbiyah dan Keguruan
Universitas Islam Negeri Siber Syekh Nurjati Cirebon · Kelas 5B · Kelompok 1 · Semester V 2026/2027

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smoker-predictor.streamlit.app/)

🔗 **Aplikasi web (demo langsung): <https://smoker-predictor.streamlit.app/>**

Repository ini membandingkan dua algoritma klasifikasi, **k-Nearest Neighbors (k-NN)** dan **Gaussian Naïve Bayes**, untuk memprediksi apakah seorang peserta asuransi kesehatan **perokok atau bukan** dari umur, jenis kelamin, BMI, jumlah anak, dan wilayah tempat tinggal. Model terpilih dikemas menjadi aplikasi web Streamlit.

> **Ringkasan hasil:** tanpa kolom `charges` (biaya medis), kelima fitur hampir tidak membawa informasi tentang status merokok. Model terbaik (k-NN hasil penyetelan) hanya sedikit di atas model yang selalu menjawab "bukan perokok", dan belum dapat disebut andal. Temuan ini dilaporkan apa adanya, lengkap dengan buktinya (lihat [Hasil](#hasil)).

---

## Daftar Isi

1. [Tim](#tim)
2. [Pertanyaan Analitik](#pertanyaan-analitik)
3. [Dataset](#dataset)
4. [Temuan Eksplorasi Data](#temuan-eksplorasi-data)
5. [Struktur Repository](#struktur-repository)
6. [Alur Kerja dan Metodologi](#alur-kerja-dan-metodologi)
7. [Hasil](#hasil)
8. [Kesimpulan](#kesimpulan)
9. [Aplikasi Web](#aplikasi-web)
10. [Keterbatasan](#keterbatasan)
11. [Cara Menjalankan](#cara-menjalankan)
12. [Status Pengerjaan](#status-pengerjaan)
13. [Sumber Data](#sumber-data)

---

## Tim

| Anggota | NIM | Peran |
| --- | --- | --- |
| Alfiah Lutfi Sabilah | 2488010032 | Varian 1: k-NN dasar |
| Naula Alfiyatul Fauziyyah | 2488010063 | Varian 2: penyetelan parameter k-NN |
| Hanifa Eka Fauziah | 2488010060 | Varian 3: Naïve Bayes |

Praproses bersama (Pertemuan 12A), tabel perbandingan dan eksperimen pemilihan fitur (Pertemuan 13), serta pengemasan model dan aplikasi web (Pertemuan 14) dikerjakan bersama satu kelompok.

## Pertanyaan Analitik

> Apakah k-NN atau Naïve Bayes dapat memprediksi status merokok peserta asuransi dari umur, jenis kelamin, BMI, jumlah anak, dan wilayah dengan macro-F1 di atas model yang selalu menjawab "tidak merokok" (macro-F1 ≈ 0,443; akurasi 79,51%; F1 kelas perokok 0)? Jika ya, manakah yang lebih unggul pada F1 kelas perokok?

## Dataset

**Medical Cost Personal Datasets** (Kaggle, `mirichoi0218/insurance`). Data bersifat simulasi sehingga tidak mewakili peserta asuransi nyata.

- Data mentah: 1.338 baris × 7 kolom, tanpa nilai kosong (`data/raw/insurance.csv`).
- Setelah 1 baris duplikat dibuang (indeks 195 dan 581): **1.337 baris** (1.063 bukan perokok, 274 perokok), disimpan di `data/processed/data_bersih.csv`.

| Kolom | Arti | Satuan / Nilai | Peran |
| --- | --- | --- | --- |
| `age` | Umur penerima manfaat utama | 18–64 tahun | Fitur |
| `sex` | Jenis kelamin pemegang asuransi | female / male | Fitur |
| `bmi` | Indeks massa tubuh | 15,96–53,13 kg/m² | Fitur |
| `children` | Jumlah anak/tanggungan yang dicakup | 0–5 orang | Fitur |
| `region` | Wilayah tinggal di AS | northeast, northwest, southeast, southwest | Fitur |
| `smoker` | Status merokok | yes / no | **Target** |
| `charges` | Biaya medis yang ditagihkan (asumsi tahunan) | USD | **Dibuang dari fitur utama** (bocor), hanya untuk skenario pembanding |

Kamus data lengkap ada di [`data/kamus_data.csv`](data/kamus_data.csv).

## Temuan Eksplorasi Data

Eksplorasi lengkap (beserta grafiknya) ada di [`01_eksplorasi.ipynb`](01_eksplorasi.ipynb). Tiga temuan yang menentukan seluruh keputusan berikutnya:

1. **Kelas target tidak seimbang.** Perokok hanya 20,49%. Model yang selalu menjawab "bukan perokok" sudah akurat 79,51%, jadi akurasi menyesatkan. Metrik utama proyek ini adalah **macro-F1** dan **F1 kelas perokok**, dengan pembagian data berstrata.
2. **`charges` adalah fitur bocor.** Biaya klaim baru diketahui setelah klaim terjadi dan merupakan akibat dari merokok (median 34.456 USD pada perokok vs 7.346 USD pada bukan perokok). Satu pohon keputusan satu tingkat yang hanya memakai `charges` sudah mencapai akurasi 0,927. Kolom ini **tidak masuk fitur utama**.
3. **Fitur lain hampir tidak berkorelasi dengan target.** Korelasi `age`, `bmi`, `children` dengan `smoker` masing-masing sekitar −0,026; 0,004; 0,007. Rata-rata umur 39,40 (bukan perokok) vs 38,51 (perokok), BMI 30,65 vs 30,71. Perokok 23,6% pada laki-laki dan 17,4% pada perempuan. Ini sudah memberi peringatan sejak awal bahwa model akan sulit mengungguli garis dasar.

Keputusan data lainnya: 1 duplikat dibuang sebelum pembagian data; pencilan `bmi` (9 baris) dan `charges` (139 baris) dipertahankan karena masih wajar; tidak ada imputasi karena tidak ada nilai kosong.

## Struktur Repository

```
.
├── README.md
├── 00_proposal.pdf                         
├── 01_eksplorasi.ipynb                      
├── Medical_Cost_Personal_Kelompok1.ipynb    
├── data/
│   ├── raw/insurance.csv                    
│   ├── processed/data_bersih.csv            
│   └── kamus_data.csv                       
├── Pertemuan_12_Praproses_dan_Pembagian/
│   ├── P12A_Bersama_Praproses_dan_Pembagian.ipynb
│   ├── P12B_Varian1_kNN_Dasar.ipynb
│   ├── P12C_Varian2_Penyetelan_kNN.ipynb
│   ├── P12D_Varian3_Naive_Bayes.ipynb
│   └── models/
│       ├── dasar_bersama.joblib             
│       ├── varian1_knn_dasar.joblib
│       ├── varian2_knn_setel.joblib
│       └── varian3_naive_bayes.joblib
├── Pertemuan_13_Eksperimen_Varian/
│   ├── P13_Perbandingan_Tiga_Varian.ipynb   
│   └── artefak_p13.joblib                   
├── Pertemuan_14_Aplikasi/
│   └── Pertemuan_14_Artefak_dan_Aplikasi.ipynb   
├── proyek_akhir_ml/                         
│   ├── app.py                               
│   ├── model_terpilih.joblib                
│   ├── metadata.json                       
│   ├── requirements.txt                     
│   ├── config.toml                          
│   └── lima_baris_uji.csv                   
└── .devcontainer/devcontainer.json          
```

## Alur Kerja dan Metodologi

```
01_eksplorasi ─► P12A (praproses) ─► P12B Varian 1 ┐
   (P11)                             P12C Varian 2 ├─► P13 perbandingan ─► P14 artefak ─► aplikasi web
                  │                  P12D Varian 3 ┘                                      (Streamlit)
                  └─ dasar_bersama.joblib dibaca oleh ketiga varian
```

**Prinsip yang dijaga di seluruh notebook:**

- **Satu pembagian data untuk tiga varian.** Data dibagi sekali di P12A (80% latih = 1.069 baris, 20% uji = 268 baris, `stratify`, `random_state=42`). Ketiga varian memuat pembagian itu, tidak membuat ulang. Sidik ringkas pembagian (**kunci data** `a87824690e22`) diperiksa di P13, dan perbandingan ditolak bila kuncinya berbeda.
- **Praproses di dalam `Pipeline`.** `ColumnTransformer` (imputasi median, `StandardScaler` untuk k-NN, `OneHotEncoder` untuk `sex` dan `region`) dipasang hanya pada data latih di setiap lipatan, sehingga tidak ada kebocoran dari lipatan validasi. Hasil encoding: 9 kolom (3 numerik + 6 one-hot).
- **`charges` tidak pernah masuk model utama.** Daftar fitur ditulis eksplisit dan dijaga `assert`. Kolom ini hanya dipakai pada skenario pembanding untuk mengukur besarnya kebocoran.
- **Data uji dibuka satu kali.** Seluruh pemilihan model memakai validasi silang berstrata 5 lipatan pada data latih. Model dipilih dulu, baru data uji dibuka di Pertemuan 13 hanya untuk melaporkan hasil.
- **Tolok ukur.** `DummyClassifier(strategy='most_frequent')`: f1_macro 0,4429, akurasi 0,7951, F1 perokok 0. Model yang tidak melampaui angka ini dianggap belum belajar apa pun.

**Tiga varian:**

| Varian | Pengerja | Isi |
| --- | --- | --- |
| 1 | Alfiah | k-NN dasar (k=5, `uniform`, `euclidean`) + uji dengan/tanpa penskalaan + skenario pembanding dengan `charges` |
| 2 | Naula | `GridSearchCV` atas seluruh Pipeline: k = 1, 3, …, 31 × `weights` × `metric` (64 kombinasi × 5 lipatan) |
| 3 | Hanifa | `GaussianNB` dengan `var_smoothing` disetel (10 nilai, 1e-9 sampai 1); perbandingan dengan `MultinomialNB` dan `BernoulliNB`; uji penskalaan |

## Hasil

### Tabel 1: validasi silang 5 lipatan (data latih)

| Varian | f1_macro | Simp. baku | F1 perokok | Parameter |
| --- | --- | --- | --- | --- |
| Tolok ukur (selalu "no") | 0,4429 | – | 0,0000 | – |
| 1. k-NN dasar | 0,5124 | 0,0176 | 0,1607 | k=5, uniform, euclidean |
| **2. k-NN disetel** | **0,5473** | 0,0328 | **0,2747** | k=1, uniform, euclidean |
| 3. Naïve Bayes | 0,4429 | 0,0005 | 0,0000 | var_smoothing=0,001 |

Selisih Varian 2 terhadap Varian 1 dihitung per lipatan: rata-rata +0,0349, simpangan baku selisih 0,0237, **rasio 1,48** (Varian 2 menang di 4 dari 5 lipatan). Rasio di antara 1 dan 2 berarti **kecenderungan, belum bukti kuat**. Varian 3 sama persis dengan tolok ukur di semua lipatan.

### Tabel 2: data uji (268 baris, 55 perokok), dibuka satu kali

| Varian | Akurasi | macro-F1 | Recall perokok | Precision perokok | F1 perokok | Ditandai perokok |
| --- | --- | --- | --- | --- | --- | --- |
| Tolok ukur | 0,7948 | 0,4429 | 0 | – | 0 | 0 |
| 1. k-NN dasar | 0,7500 | 0,4687 | 0,0545 | 0,1667 | 0,0822 | 18 |
| **2. k-NN disetel** (terpilih) | 0,6604 | **0,4898** | **0,2000** | 0,1897 | **0,1947** | 58 |
| 3. Naïve Bayes | 0,7948 | 0,4428 | 0 | 0 | 0 | 0 |

Varian 2 menemukan 11 dari 55 perokok, tetapi menandai 58 orang sebagai perokok sehingga 47 di antaranya salah. Precision-nya (0,190) bahkan di bawah proporsi perokok di data uji (0,205), jadi daya tebaknya hampir setara tebakan acak. Skornya juga turun dari validasi silang (0,5473 → 0,4898), sesuai dugaan bahwa k=1 menghafal derau data latih.

### Tabel 3: eksperimen pemilihan fitur (model Varian 2, validasi silang)

| Himpunan fitur | Jumlah fitur | f1_macro | Selisih dari A |
| --- | --- | --- | --- |
| A. Seluruh fitur | 5 | 0,5473 (± 0,0328) | 0 |
| B. Tanpa `age` (paling redundan) | 4 | 0,5100 | −0,0373 |
| C. Tanpa `bmi` (paling berkait target) | 4 | 0,5294 | −0,0179 |
| D. Tanpa `children` | 4 | 0,4962 | −0,0511 |
| E. A + `charges` (pembanding, bocor) | 6 | 0,8949 | +0,3476 |

Hanya baris C yang selisihnya lebih kecil dari simpangan baku A, tetapi kelompok **tidak menyimpulkan bahwa ada fitur yang terbukti boleh dibuang**: tidak ada kolom yang benar-benar redundan (korelasi antar fitur numerik maksimum 0,099), semua korelasi dengan target di bawah 0,04, dan naik-turun skor lebih mungkin berasal dari ketidakstabilan k=1. Baris E menunjukkan kebocoran `charges` dengan jelas (f1_macro naik ±0,35).

### Pengaruh penskalaan (Varian 1)

| Skenario | f1_macro | F1 perokok |
| --- | --- | --- |
| Fitur utama, dengan skala | 0,5124 | 0,1607 |
| Fitur utama, tanpa skala | 0,4853 | 0,1141 |
| + `charges`, dengan skala | 0,8886 | 0,8216 |
| + `charges`, tanpa skala | 0,8764 | 0,8042 |

Penskalaan membantu k-NN secara kecil sampai sedang (+0,027), karena `age` (rentang 46), `bmi` (37,2), dan `children` (5) berskala tidak terlalu jauh. Pada Naïve Bayes penskalaan hampir tidak berpengaruh (0,4429 vs 0,4426).

### Biaya komputasi

| Varian | Ukuran berkas model | Waktu prediksi 1.069 baris* |
| --- | --- | --- |
| 1. k-NN dasar | 182,9 KB | 16,1 ms |
| 2. k-NN disetel | 182,9 KB | 10,8 ms |
| 3. Naïve Bayes | 4,0 KB | 6,0 ms |

\*median 30 ulangan setelah pemanasan pada satu komputer; yang dibaca adalah urutannya. k-NN menyimpan seluruh data latih di dalam model, sedangkan Naïve Bayes hanya menyimpan rata-rata, varians, dan peluang awal per kelas.

## Kesimpulan

1. **Varian 2 (k-NN disetel, k=1) dipilih** karena unggul pada f1_macro dan F1/recall kelas perokok. Keunggulannya atas Varian 1 masih berupa kecenderungan (rasio 1,48), dan tidak merata: kelas bukan perokok dikorbankan (akurasi data uji 0,66, di bawah tolok ukur 0,79).
2. **Naïve Bayes tidak mengalahkan tolok ukur.** Peluang perokok tertingginya hanya 0,425, tidak pernah mencapai ambang 0,5, sehingga selalu menjawab "bukan perokok" (ROC-AUC 0,533, hampir tebakan acak). Penyebab utamanya bukan pelanggaran asumsi (`sex_female` dan `sex_male` berkorelasi −1,0, empat kolom `region` selalu berjumlah 1), melainkan **sinyal yang terlalu lemah pada fitur**.
3. **Yang kurang adalah sinyal, bukan algoritma.** Saat `charges` ditambahkan, f1_macro k-NN melonjak dari 0,51 menjadi 0,89. Namun `charges` tidak boleh dipakai karena baru diketahui setelah klaim terjadi.
4. **Formulir aplikasi tetap lima isian** (umur, jenis kelamin, BMI, jumlah anak, wilayah), karena tidak ada fitur yang terbukti aman dibuang.

## Aplikasi Web

🔗 **<https://smoker-predictor.streamlit.app/>** (di-deploy di Streamlit Community Cloud dari folder [`proyek_akhir_ml/`](proyek_akhir_ml/), berkas utama `app.py`)

Aplikasi memuat model terpilih (Varian 2, k-NN disetel) dan tidak melatih ulang apa pun. Tiga halaman:

| Halaman | Fungsi |
| --- | --- |
| **Prediksi** | Isi lima masukan (umur, jenis kelamin, BMI, jumlah anak, wilayah), lalu lihat kelas prediksi **Smoker / Non-Smoker** beserta ringkasan isian dan catatan keterbatasan. |
| **Tentang Model** | Metrik pada data uji (macro-F1, F1 kelas perokok, akurasi) dibandingkan dengan tolok ukur, panduan membaca hasil, serta keterangan data dan keterbatasan. |
| **Uji Banyak Baris** | Unggah berkas CSV atau ketik data manual untuk memprediksi banyak peserta sekaligus, lalu unduh hasilnya sebagai CSV. Tersedia berkas contoh (`lima_baris_uji.csv`). |

Aplikasi juga menyediakan dua mode tampilan (Full Color dan Clean).

> **Catatan probabilitas.** Model terpilih memakai k=1, sehingga peluang hanya bernilai 0 atau 1. Aplikasi mendeteksi hal ini dan menampilkan peringatan bahwa angka tersebut **bukan tingkat keyakinan**, alih-alih memajang "confidence score" yang menyesatkan.

Berkas masukan CSV untuk Uji Banyak Baris memakai kolom `age, sex, bmi, children, region` (kolom `charges` tidak diperlukan).

## Keterbatasan

- Data bersifat simulasi, bukan peserta asuransi nyata.
- Hanya 274 perokok (55 di data uji), sehingga angka data uji sangat sensitif terhadap beberapa baris saja.
- Hanya 5 lipatan validasi silang; selisih antarvarian yang kecil belum dapat dibedakan dari kebetulan.
- Model terpilih (k=1) hanya menghasilkan probabilitas 0 atau 1, sehingga aplikasi tidak dapat menampilkan skor keyakinan yang bermakna.
- Hasil **tidak boleh dipakai untuk keputusan nyata** (misalnya penentuan premi, diagnosis, atau penilaian individu).

## Cara Menjalankan

### Opsi 1: buka aplikasi yang sudah di-deploy

Cukup buka **<https://smoker-predictor.streamlit.app/>**. Bila aplikasi sedang tidur (Streamlit Community Cloud menidurkan aplikasi yang lama tidak dikunjungi), klik tombol untuk membangunkannya dan tunggu beberapa saat.

### Opsi 2: jalankan aplikasi di komputer sendiri

```bash
git clone https://github.com/naulla/ProyekAkhir_B_MedicalCostPersonalAsuransi.git
cd ProyekAkhir_B_MedicalCostPersonalAsuransi

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r proyek_akhir_ml/requirements.txt
pip install streamlit            # tidak ada di requirements.txt karena sudah dipasang Streamlit Cloud

streamlit run proyek_akhir_ml/app.py
```

Aplikasi terbuka di <http://localhost:8501>. Repository ini juga menyertakan konfigurasi **GitHub Codespaces** (`.devcontainer/`) yang langsung menjalankan aplikasi.

### Opsi 3: jalankan notebook

Notebook ditulis untuk **Google Colab** (berkas dibaca dari `MyDrive/proyek_akhir_ml/`). Di luar Colab, notebook memakai folder kerja atau folder `models/` sebagai gantinya.

**Versi pustaka.** Berkas `.joblib` menyimpan rujukan ke kelas internal scikit-learn, sehingga versi harus sama dengan saat model disimpan:

| Pustaka | Versi |
| --- | --- |
| scikit-learn | **1.9.1** (diperiksa dengan `assert` di tiap notebook, dan disematkan di `requirements.txt`) |
| pandas, numpy, joblib | bebas, mengikuti Python di server |

```bash
pip install scikit-learn==1.9.1 pandas numpy scipy matplotlib seaborn joblib jupyter
jupyter notebook
```

**Urutan menjalankan notebook:**

1. `01_eksplorasi.ipynb`: menghasilkan `data/processed/data_bersih.csv` dan `data/kamus_data.csv`.
2. `Pertemuan_12_.../P12A_Bersama_Praproses_dan_Pembagian.ipynb`: **dijalankan satu orang saja**, lalu `dasar_bersama.joblib` dibagikan. Bila tiap anggota menjalankannya sendiri, pembagian data berbeda dan ketiga varian tidak lagi dapat dibandingkan.
3. `P12B`, `P12C`, `P12D` (tiga varian): boleh dijalankan paralel, masing-masing memuat `dasar_bersama.joblib` dan menyimpan berkas `.joblib` variannya.
4. `Pertemuan_13_.../P13_Perbandingan_Tiga_Varian.ipynb`: membaca ketiga varian, memeriksa kunci data, membuka data uji satu kali, dan menyimpan `artefak_p13.joblib`.
5. `Pertemuan_14_.../Pertemuan_14_Artefak_dan_Aplikasi.ipynb`: mengemas model terpilih menjadi lima berkas aplikasi (`app.py`, `model_terpilih.joblib`, `metadata.json`, `requirements.txt`, `lima_baris_uji.csv`).

**Memuat model hasil akhir:**

```python
import joblib
import pandas as pd

model = joblib.load("proyek_akhir_ml/model_terpilih.joblib")   # Pipeline: praproses + k-NN (Varian 2)

contoh = pd.DataFrame([{"age": 35, "sex": "male", "bmi": 28.5,
                        "children": 2, "region": "northwest"}])
print(model.predict(contoh))                                    # ['no'] atau ['yes']
```

> `charges` tidak diperlukan sebagai masukan; `ColumnTransformer` hanya memproses kolom yang terdaftar.

## Status Pengerjaan

- [☑] Proposal disetujui (`00_proposal.pdf`)
- [☑] Pertemuan 11: eksplorasi data
- [☑] Pertemuan 12: praproses bersama dan tiga varian
- [☑] Pertemuan 13: perbandingan tiga varian dan eksperimen pemilihan fitur
- [☑] Pertemuan 14: pengemasan model dan aplikasi web
- [☑] Deploy aplikasi: <https://smoker-predictor.streamlit.app>

## Sumber Data

Choi, M. *Medical Cost Personal Datasets*. Kaggle. <https://www.kaggle.com/datasets/mirichoi0218/insurance>