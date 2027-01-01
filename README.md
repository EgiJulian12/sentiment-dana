<div align="center">

<!-- Header Banner via capsule-render (GitHub-safe) -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:072440,50:118EEA,100:0ea5e9&height=210&section=header&text=Sentimen%20DANA%20NLP&fontSize=46&fontColor=ffffff&fontAlignY=38&desc=End-to-End%20Sentiment%20Intelligence%20%E2%80%A2%20SVM%20(TF-IDF)%20vs%20IndoBERT&descSize=17&descAlignY=60&descColor=dbeafe" width="100%" alt="Sentimen DANA NLP Banner"/>

<p>
  <a href="https://sentiment-dana-4h8m.vercel.app/"><img src="https://img.shields.io/badge/Live_Demo-Vercel-118EEA?style=for-the-badge&logo=vercel&logoColor=white" alt="Live Demo"/></a>
  <img src="https://img.shields.io/badge/Accuracy-93.18%25-10B981?style=for-the-badge" alt="Accuracy 93.18%"/>
  <img src="https://img.shields.io/badge/Macro--F1-0.8134-0ea5e9?style=for-the-badge" alt="Macro-F1 0.8134"/>
  <img src="https://img.shields.io/badge/FastAPI-Serverless-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11"/>
</p>

<p>
  <strong>Baca nada ulasan aplikasi dompet digital DANA di Google Play Store dalam satu tarikan napas.</strong><br/>
  Dari <code>23.336</code> ulasan mentah penuh bahasa gaul &amp; negasi, hingga model produksi <code>1,05 MB</code> dengan paritas inferensi <code>100%</code>.
</p>

<p>
  <a href="#-sorotan-utama">Sorotan</a> •
  <a href="#-arsitektur-pipeline">Arsitektur</a> •
  <a href="#-arena-komparasi-model">Komparasi Model</a> •
  <a href="#-galeri-visual--audit">Galeri Audit</a> •
  <a href="#-api--deployment">API &amp; Web</a> •
  <a href="#-menjalankan-secara-lokal">Quickstart</a> •
  <a href="#-tim-pengembang">Tim</a>
</p>

</div>

---

## 📊 Snapshot Proyek

<table>
  <tr>
    <td align="center" width="25%">
      <h3>23.336</h3>
      <sub><b>Ulasan Mentah</b><br/>Google Play <code>id.dana</code><br/>14 Nov – 14 Des 2026</sub>
    </td>
    <td align="center" width="25%">
      <h3>14.731</h3>
      <sub><b>Data Final Bersih</b><br/><code>11.784</code> train · <code>2.947</code> test<br/><i>Zero data leakage</i></sub>
    </td>
    <td align="center" width="25%">
      <h3>93,18%</h3>
      <sub><b>Akurasi Model Final</b><br/><code>SVM_TFIDF_Tuned</code><br/>Macro-F1 <code>0,8134</code></sub>
    </td>
    <td align="center" width="25%">
      <h3>1,05 MB</h3>
      <sub><b>Bobot Artefak Produksi</b><br/>45× lebih ringan dari IndoBERT<br/><i>100% Parity API vs Notebook</i></sub>
    </td>
  </tr>
</table>

<div align="center">
  <a href="https://sentiment-dana-4h8m.vercel.app/">
    <img src="outputs/figures/screenshot_dashboard.png" alt="Dashboard Web Sentimen DANA" width="92%"/>
  </a>
  <br/>
  <sub><b>Dashboard Interaktif FastAPI + Vercel</b> — Uji tunggal &amp; batch, highlight kata leksikon, deteksi aspek, metrik evaluasi, dan ringkasan EDA.</sub>
</div>

---

## 💡 Sorotan Utama

Ulasan aplikasi dompet digital di Indonesia sangat singkat (**median 4 kata**), sarat bahasa gaul (`gk`, `lemot`, `apk`), campuran Inggris–Indonesia, dan sering kali **rating bintangnya tidak selaras dengan isi teks** (`9,41%` ulasan bintang 4–5 ternyata memuat keluhan). Proyek ini memecahkan tantangan tersebut lewat empat pilar:

| Pilar | Inovasi yang Diterapkan | Dampak Terukur |
| :--- | :--- | :--- |
| **Smart Labeling Sadar-Negasi** | Kamus EN→ID (`642` kata, `188` frasa), leksikon (`71+` / `234-` / `41~`), jendela negasi 3-token, dan normalisasi reduplikasi | Mengoreksi `1.277` kasus (`8,13%`) *mismatch* antara rating bintang dan teks ulasan |
| **Suntikan Marker Leksikon (`zx_*`)** | Menambahkan token penanda polaritas & struktur kalimat (`zx_pos_k`, `zx_dom_neg`, `zx_ada_negasi`, dll.) ke ruang TF-IDF | Studi ablasi membuktikan `zx_*` mendongkrak **Macro-F1 +0,1087** (`0,6971 → 0,8058`) |
| **Anti-Leakage & Reproduksi Ketat** | Deduplikasi berlapis sebelum split, satu sumber kamus (`preprocessing_config.json`), serta *freeze* SHA-256 artefak | **0 overlap** train–test, **0,0** selisih IDF refit, dan **100%** paritas prediksi teks mentah API vs notebook |
| **Guard Anti-Halusinasi & Threshold** | Ambang keyakinan `0,50` + penyaring input kosong, simbol, & luar domain (`tidak_diketahui` / `ragu_perlu_review`) | Pada *coverage* efektif `90,36%`, akurasi prediksi lolos melonjak menjadi **96,09%** |

---

## 🧭 Arsitektur Pipeline

```mermaid
flowchart LR
    A["1. Scraping<br/>google-play-scraper<br/>23.336 ulasan"] --> B["2. Deduplikasi & EN→ID<br/>15.713 unik<br/>642 kata · 188 frasa"]
    B --> C["3. Smart Labeling<br/>Leksikon + Negasi 3-token<br/>8.664 Neg · 6.510 Pos · 539 Neu"]
    C --> D["4. Preprocessing & Split<br/>Cleaning · Slang · Proteksi 14 Kata<br/>11.784 Train / 2.947 Test"]
    D --> E["5a. SVM + TF-IDF<br/>16.266 vocab + zx_*<br/>LinearSVC C=1.0 + Bias OOF"]
    D --> F["5b. IndoBERT Lite<br/>indobert-lite-base-p1<br/>4 Epoch CPU + Weighted CE"]
    E --> G["6. Evaluasi & Freeze<br/>Macro-F1 0,8134 vs 0,8020<br/>SHA-256 Verified"]
    F --> G
    G --> H["7. Deployment<br/>FastAPI + Vercel<br/>Guard & Threshold 0,50"]

    style A fill:#072440,stroke:#118EEA,color:#fff
    style E fill:#118EEA,stroke:#072440,color:#fff
    style F fill:#334155,stroke:#64748B,color:#fff
    style G fill:#10B981,stroke:#065F46,color:#fff
    style H fill:#0F172A,stroke:#118EEA,color:#fff
```

> **Dua Representasi Teks:**
> - `text_svm` — melewati pembersihan penuh (*cleaning*, normalisasi `59` slang, *stopword removal* dengan proteksi `14` kata negasi/penguat/pertentangan, serta *stemming* Sastrawi ber-cache).
> - `text_indobert` — melewati terjemahan EN→ID dan pembersihan ringan agar konteks urutan kata tetap utuh untuk *transformer*.

---

## 🏆 Arena Komparasi Model

Evaluasi dilakukan secara adil pada **2.947 data uji yang identik**, tanpa menyentuh label uji saat pemilihan hiperparameter maupun penyetelan bias kelas.

### Ringkasan Head-to-Head

| Model | Konfigurasi Utama | Accuracy | Precision Macro | Recall Macro | Macro-F1 | Netral-F1 | Ukuran Artefak |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 **SVM + TF-IDF** (`SVM_TFIDF_Tuned`) | `LinearSVC (C=1.0)` · TF-IDF `(1,2)` · `zx_*` · Bias OOF `{0,0; -0,35; 0,0}` | **0,9318** | **0,9448** | 0,7645 | **0,8134** | **0,5616** | **± 1,05 MB** |
| 🥈 **IndoBERT Fine-Tuned** (`IndoBERT_Finetuned_Tuned`) | `indobert-lite-base-p1` · `4 epoch` · Weighted CE (`netral 9,427`) · Bias Val | 0,9196 | 0,8016 | **0,8036** | 0,8020 | 0,5421 | ± 47,45 MB |
| **Selisih (SVM vs IndoBERT)** | *Keunggulan model final terpilih* | **+0,0122** | **+0,1432** | -0,0391 | **+0,0113** | **+0,0196** | **45× lebih ringan** |

### Performa per Kelas Sentimen

| Kelas (`Support`) | SVM Precision | SVM Recall | SVM F1 | IndoBERT Precision | IndoBERT Recall | IndoBERT F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🔴 **Negatif** (`1.696`) | **0,9399** | **0,9593** | **0,9495** | 0,9223 | 0,9587 | 0,9402 |
| 🟡 **Netral** (`104`) | **0,9762** | 0,3942 | **0,5616** | 0,5273 | **0,5577** | 0,5421 |
| 🟢 **Positif** (`1.147`) | 0,9182 | **0,9398** | **0,9289** | **0,9553** | 0,8945 | 0,9239 |

> **Insight Kunci:**
> Kedua model sepakat pada **91,25%** prediksi (`2.610` sama-sama benar). **SVM** sangat presisi dan konservatif saat menebak kelas netral (*Precision* `0,9762`), sedangkan **IndoBERT** lebih berani menangkap kelas minoritas (*Recall* `0,5577`). Karena keunggulan akurasi, Macro-F1, interpretabilitas bobot fitur, serta efisiensi *serverless*, **`SVM_TFIDF_Tuned`** ditetapkan sebagai model produksi.

---

## 🔬 Galeri Visual & Audit

<details>
<summary><b>Klik untuk membuka grafik EDA, Confusion Matrix, Top Fitur, dan Error Analysis</b></summary>
<br/>

| Exploratory Data Analysis | Perbandingan Akhir Model |
| :---: | :---: |
| <img src="outputs/figures/eda/distribusi_rating.png" alt="Distribusi Rating" width="100%"/> | <img src="outputs/figures/final_model_comparison.png" alt="Perbandingan Model" width="100%"/> |
| **Distribusi Rating Ulasan** (Bintang 5 `56,16%`, Bintang 1 `28,20%`) | **Macro-F1 & Netral-F1** (SVM vs IndoBERT) |

| Confusion Matrix — SVM + TF-IDF | Confusion Matrix — IndoBERT Fine-Tuned |
| :---: | :---: |
| <img src="outputs/figures/confusion_matrix_classic_best.png" alt="CM SVM" width="100%"/> | <img src="outputs/figures/confusion_matrix_indobert.png" alt="CM IndoBERT" width="100%"/> |
| `2.746` benar · `201` salah (`93,18%`) | `2.710` benar · `237` salah (`91,96%`) |

| Bobot Fitur Teratas SVM | Distribusi Kategori Error SVM (`201` kasus) |
| :---: | :---: |
| <img src="outputs/figures/top_features_classic.png" alt="Top Features SVM" width="100%"/> | <img src="outputs/figures/error_category_distribution.png" alt="Error Analysis" width="100%"/> |
| Penanda `zx_*` mendominasi pemisah kelas | `54,73%` Ambiguitas · `32,34%` Negasi · `24,38%` Aspek Ganda |

**Ringkasan Audit Penguatan (Notebook 07–09):**
- **5-Fold CV & Bootstrap 95% CI:** Macro-F1 `0,8193 ± 0,0182` · CI `[0,7813 – 0,8474]` · *Learning curve* melandai stabil di `75–100%` data latih.
- **Kalibrasi Probabilitas:** Kalibrasi *sigmoid* menekan `ECE` dari `0,0809 → 0,0120` dan `Brier Score` dari `0,1291 → 0,1132`.
- **Artefak Beku (SHA-256):**
  - `models/classic/best_classic_pipeline.joblib` (`1.049.007` byte · `9adffb3118f2168fb9f232b280f83d7903eaac32cec473c3c1685adff6436f25`)
  - `outputs/config/preprocessing_config.json` (`30.520` byte · `23afb78f85340b45465f43ee205a74e6e6c26e7c19afec1c838dab9f6f27d6ff`)
  - Manifest lengkap: [`outputs/metrics/final_artifact_manifest.json`](outputs/metrics/final_artifact_manifest.json)

</details>

---

## 🌐 API & Deployment

Aplikasi di-*deploy* sebagai *serverless function* **Vercel** melalui [`api/index.py`](api/index.py) + [`vercel.json`](vercel.json) dengan antarmuka web statis di [`public/index.html`](public/index.html).

| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Status model aktif, jumlah kosakata TF-IDF, dan ringkasan verifikasi |
| `POST` | `/api/predict` | Prediksi sentimen satu ulasan, probabilitas kelas, *confidence*, aspek, & token leksikon |
| `POST` | `/api/predict/batch` | Prediksi massal hingga **100 ulasan** sekaligus |
| `GET` | `/api/metrics` | Mengambil tabel metrik dan *classification report* terbaru |
| `GET` | `/api/figures-list` & `/api/figures/{path}` | Daftar dan berkas grafik evaluasi |
| `GET` | `/api/eda-summary` | Ringkasan statistik EDA dataset |
| `POST` | `/api/chat` | Asisten ringkas seputar model, *threshold*, *pipeline*, dan sesi |

### Contoh Request Inferensi

```bash
curl -X POST "https://sentiment-dana-4h8m.vercel.app/api/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Top up saldo cepat banget, tapi pas bayar QRIS sempat gagal"}'
```

---

## 🚀 Menjalankan Secara Lokal

### 1. Menjalankan Web Dashboard & API
```bash
# Aktifkan virtual environment dan instal dependensi ringan API
pip install -r requirements-vercel.txt

# Jalankan server FastAPI lokal
uvicorn api.index:app --reload --port 8000
```
Buka **`http://localhost:8000`** di browser untuk menggunakan dashboard interaktif.

### 2. Reproduksi Pipeline Notebook (`01` → `09`)
```bash
pip install -r requirements.txt
```
Jalankan notebook di folder [`notebooks/`](notebooks) secara berurutan:
1. `01_data_collection.ipynb` — *Scraping* Google Play Store & validasi awal
2. `02_eda.ipynb` — Analisis eksploratif panjang teks, rating, & frekuensi kata
3. `03_preprocessing.ipynb` — Terjemahan EN→ID, *smart labeling*, *cleaning*, & split `80:20`
4. `04_classic_models.ipynb` — Pelatihan `LinearSVC`, *GridSearchCV*, & *tuning* bias OOF
5. `05_indobert.ipynb` — *Fine-tuning* `indobenchmark/indobert-lite-base-p1` (*local cache*)
6. `06_evaluation_error_analysis.ipynb` — Perbandingan model, *error analysis*, & paritas inferensi
7. `07_label_audit.ipynb` — Audit kualitas label, verifikasi *anti-leakage*, & *gold subset*
8. `08_tahap3_evaluasi_robustness.ipynb` — 5-fold CV, *bootstrap CI*, ablasi `zx_*`, kalibrasi, & OOD
9. `09_tahap4_finalisasi.ipynb` — Seleksi model final & *freeze* SHA-256 ke manifest

---

## 📂 Struktur Repositori

<details>
<summary><b>Lihat struktur direktori lengkap proyek</b></summary>

```text
sentiment-dana/
├── api/
│   └── index.py                        # FastAPI serverless entrypoint
├── public/
│   └── index.html                      # Dashboard web interaktif (Prediksi, Batch, Evaluasi, EDA)
├── dataset/
│   ├── raw/dana_reviews_1bulan_full.csv
│   ├── processed/
│   │   ├── dana_reviews_eda.csv
│   │   └── dana_reviews_preprocessed.csv
│   ├── final/
│   │   ├── train.csv                   # 11.784 ulasan latih (bebas leakage)
│   │   └── test.csv                    # 2.947 ulasan uji
│   └── gold/                           # Template 200 sampel gold subset untuk anotasi manual
├── models/
│   ├── classic/best_classic_pipeline.joblib
│   └── indobert/
│       ├── indobert_finetuned/
│       └── indobert_head.joblib
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_classic_models.ipynb
│   ├── 05_indobert.ipynb
│   ├── 06_evaluation_error_analysis.ipynb
│   ├── 07_label_audit.ipynb
│   ├── 08_tahap3_evaluasi_robustness.ipynb
│   └── 09_tahap4_finalisasi.ipynb
├── outputs/
│   ├── config/preprocessing_config.json
│   ├── figures/                        # Grafik EDA, komparasi, CM, top fitur, error analysis
│   ├── logs/                           # Log eksekusi notebook nb03–nb09
│   └── metrics/                        # Metrik CSV/JSON & final_artifact_manifest.json
├── docs/
│   ├── ANALISIS SENTIMEN ULASAN PENGGUNA APLIKASI DANA - KELOMPOK 1 - IFVIIA.pdf
│   └── Presentasi-NLP-Kelompok 1.pptx
├── vercel.json                         # Rewrite /api/* -> api/index.py
├── requirements.txt                    # Dependensi lengkap notebook + API
├── requirements-vercel.txt             # Dependensi ringan deployment Vercel
└── README.md
```

</details>

---

## 👥 Tim Pengembang

Proyek Tugas Besar Mata Kuliah **Pemrosesan Teks dan Suara Bahasa Alami (NLP)** — Program Studi Informatika, **Sekolah Tinggi Teknologi Cipasung** (Kelas Reguler **IFVIIA**, 2026).  
**Dosen Pengampu:** Sinta Siti Nuriah, S.Kom.

| Anggota | NIM | Peran | Fokus Utama |
| :--- | :---: | :--- | :--- |
| **Egi Julian** | `10223025` | *Data & Preprocessing Engineer, Modeling & Experiment Lead* | Scraping, EDA, terjemahan EN→ID, *smart labeling*, *cleaning*, & split bebas *leakage* (`nb 01–03`); pelatihan SVM + TF-IDF, *fine-tuning* IndoBERT, evaluasi, *error analysis*, & finalisasi artefak (`nb 04–09`) |
| **Akmal Nursalim** | `10223102` | *Deployment & Application Developer* | Pengembangan API FastAPI *serverless*, *dashboard* web interaktif, integrasi artefak model & konfigurasi *preprocessing*, serta dokumentasi *deployment* (`api/index.py`, `public/index.html`, `vercel.json`) |
| **Tri Resnawati** | `10222047` | *Documentation & Report Lead* | Penyusunan laporan akhir tugas besar, integrasi tabel metrik, grafik evaluasi & *screenshot* kode notebook, penyuntingan tata bahasa & konsistensi data, serta pembuatan slide presentasi (`docs/`) |

<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:072440,50:118EEA,100:0ea5e9&height=100&section=footer" width="100%" alt="Footer Wave"/>
</div>
