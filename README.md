# Sentiment Analysis Ulasan Pengguna Aplikasi Shopee

## 📋 Deskripsi Proyek

Proyek ini melakukan analisis sentimen terhadap ulasan pengguna aplikasi Shopee yang diambil dari Google Play Store. Analisis sentimen merupakan proses untuk mengetahui opini atau perasaan pengguna terhadap suatu layanan yang dikategorikan ke dalam tiga kelas: **Positif**, **Netral**, dan **Negatif**.

### Tujuan Proyek

- Memahami pengalaman pengguna saat menggunakan aplikasi Shopee
- Mengidentifikasi tingkat kepuasan, keluhan, dan penilaian umum pengguna
- Membangun dan melatih multiple machine learning & deep learning models untuk prediksi sentimen
- Melakukan inference pada data baru untuk mengukur performa model

### Sumber Data

Data diperoleh dari hasil **scraping Google Play Store** dengan:

- **Total ulasan**: 50,000 data ulasan
- **Aplikasi**: Shopee (com.shopee.id)
- **Bahasa**: Indonesia
- **Urutan**: Ulasan terbaru

---

## 🏗️ Struktur Proyek

```
Sentiment_analysis_Shopee_Ahmad_Farizky/
│
├── scraping.ipynb              # Web scraping dari Google Play Store
├── sentimen_anlysis.ipynb      # EDA, preprocessing, training model
├── inference.ipynb             # Testing dan prediksi sentimen
├── requirements.txt            # Dependencies proyek
├── ulasan_aplikasi_shopee.csv  # Dataset hasil scraping
├── models/                     # Folder menyimpan trained models
│   ├── label_encoder.pkl
│   ├── tfidf_80.pkl
│   ├── countvec_80.pkl
│   ├── tfidf_70.pkl
│   ├── tokenizer_80.pkl
│   ├── tokenizer_70.pkl
│   ├── svm_model_80.pkl
│   ├── rf_countvec_model_80.pkl
│   ├── rf_tfidf_model_70.pkl
│   ├── lstm_model_80.keras
│   ├── gru_model_80.keras
│   └── cnn_model_70.keras
└── README.md                   # Dokumentasi proyek
```

---

## 📊 Pipeline Proyek

```
┌─────────────────────────────────────────────────────────────┐
│ 1. SCRAPING (scraping.ipynb)                               │
│    - Ambil 50.000 ulasan dari Google Play Store Shopee     │
│    - Simpan ke ulasan_aplikasi_shopee.csv                  │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. EDA & PREPROCESSING (sentimen_anlysis.ipynb)            │
│    - Load & explore dataset                                 │
│    - Data cleaning & text preprocessing                     │
│    - Feature extraction & labeling                          │
│    - Handle imbalanced data (SMOTE)                         │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. MODEL TRAINING (sentimen_anlysis.ipynb)                 │
│    - Machine Learning: SVM, Random Forest                   │
│    - Deep Learning: LSTM, GRU, CNN                          │
│    - Cross-validation & hyperparameter tuning               │
│    - Save models & preprocessors                            │
└────────────────────┬────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. INFERENCE & EVALUATION (inference.ipynb)                │
│    - Load trained models                                    │
│    - Predict pada data baru                                 │
│    - Evaluasi performa model                                │
│    - Visualisasi hasil prediksi                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 📝 Deskripsi File

### 1. **scraping.ipynb**

**Tujuan**: Mengambil data ulasan dari Google Play Store

**Alur**:

1. Import library `google-play-scraper` dan `pandas`
2. Mengambil ulasan terbaru untuk aplikasi Shopee (com.shopee.id) dengan target 50.000 ulasan
3. Mengubah hasil scraping ke DataFrame
4. Preview data, statistik ringkas, dan informasi struktur
5. Menyimpan ke file `ulasan_aplikasi_shopee.csv`

**Output**:

- `ulasan_aplikasi_shopee.csv` - File CSV berisi 50.000 ulasan dengan kolom: username, review, rating, reviewCreatedVersion, at, etc.

---

### 2. **sentimen_anlysis.ipynb**

**Tujuan**: EDA, preprocessing, ekstraksi fitur, dan training multiple models

**Tahapan Utama**:

#### A. **Load Dataset**

- Membaca file `ulasan_aplikasi_shopee.csv`
- Eksplorasi data awal

#### B. **Exploratory Data Analysis (EDA)**

- Analisis statistik deskriptif
- Distribusi rating
- Word frequency analysis
- WordCloud visualization
- Identifikasi missing values dan duplicates

#### C. **Data Preprocessing**

- Cleaning text:
  - Lowercasing
  - Menghapus special characters & URLs
  - Menghapus angka & whitespace
- **Tokenization**: Memecah teks menjadi kata-kata individual
- **Stopword Removal**: Menghapus kata-kata umum (Indonesian stopwords)
- **Stemming**: Menggunakan Sastrawi stemmer untuk normalisasi kata

#### D. **Feature Labeling**

- Labeling sentimen berdasarkan rating:
  - Rating 1-2 → **Negative** (Negatif)
  - Rating 3 → **Neutral** (Netral)
  - Rating 4-5 → **Positive** (Positif)

#### E. **Handling Imbalanced Data**

- Menggunakan SMOTE (Synthetic Minority Over-sampling Technique)
- Menyeimbangkan distribusi kelas untuk training yang lebih baik

#### F. **Feature Extraction**

- **TF-IDF Vectorizer**: Mengubah teks menjadi numerik dengan TF-IDF
- **Count Vectorizer**: Mengubah teks dengan word frequency counts
- **Tokenizer (Keras)**: Untuk deep learning models

#### G. **Model Training**

**Machine Learning Models:**

1. **Support Vector Machine (SVM)** dengan TF-IDF
   - Split: 80/20
   - Kernel: Linear
2. **Random Forest (Count Vectorizer)** dengan CountVectorizer
   - Split: 80/20
   - n_estimators: optimized
3. **Random Forest (TF-IDF)** dengan TF-IDF
   - Split: 70/30
   - n_estimators: optimized

**Deep Learning Models:**

1. **LSTM (Long Short-Term Memory)**
   - Split: 80/20
   - Layers: Embedding → Bidirectional LSTM → Dense
   - Dropout & Batch Normalization

2. **GRU (Gated Recurrent Unit)**
   - Split: 80/20
   - Layers: Embedding → Bidirectional GRU → Dense
   - Dropout & Batch Normalization

3. **CNN (Convolutional Neural Network)**
   - Split: 70/30
   - Layers: Embedding → Conv1D → GlobalMaxPooling → Dense
   - Multiple filter sizes

#### H. **Model Evaluation**

- Cross-validation dengan StratifiedKFold
- Classification report (Precision, Recall, F1-Score)
- Confusion matrix visualization
- Accuracy comparison antar model

#### I. **Save Models**

Menyimpan ke folder `models/`:

- Trained models (.pkl untuk sklearn, .keras untuk TensorFlow)
- Label encoder
- Vectorizers & tokenizers

**Output**:

- Trained models di folder `models/`
- Model performance comparison
- Visualization (confusion matrices, word clouds, etc.)

---

### 3. **inference.ipynb**

**Tujuan**: Menggunakan trained models untuk prediksi sentimen pada data baru

**Tahapan**:

#### A. **Load Components**

- Load label encoder
- Load vectorizers (TF-IDF, CountVectorizer, Tokenizer)
- Load semua trained models (ML & DL)

#### B. **Text Preprocessing Function**

Fungsi untuk preprocessing teks baru:

- Cleaning text (lowercase, remove special chars, etc.)
- Tokenization
- Stopword removal
- Stemming

#### C. **Prediction Functions**

Fungsi untuk prediksi dengan setiap model:

- SVM prediction dengan TF-IDF
- Random Forest (CountVec & TF-IDF) prediction
- LSTM, GRU, CNN prediction dengan sequence padding

#### D. **Batch Prediction**

Prediksi sentimen pada multiple ulasan sekaligus dengan:

- Individual predictions per model
- Ensemble voting
- Confidence scores
- Comparison antar model predictions

#### E. **Evaluation & Visualization**

- Prediction accuracy pada test set
- Model comparison
- Confidence distribution
- Performance metrics visualization

**Output**:

- Sentiment predictions
- Model comparison results
- Accuracy scores untuk setiap model

---

## 🛠️ Instalasi & Setup

### Prerequisites

- Python 3.8+
- pip atau conda

### 1. Clone/Download Repository

```bash
cd "Sentiment_analysis_Shopee_Ahmad_Farizky"
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download NLTK Resources

NLTK resources akan otomatis didownload saat menjalankan notebook (punkt, stopwords, dll)

---

## 📦 Dependencies

```
google-play-scraper      # Scraping dari Google Play Store
pandas                   # Data manipulation
numpy                    # Numerical operations
matplotlib               # Visualization
seaborn                  # Statistical visualization
nltk                     # Natural Language Toolkit
Sastrawi                 # Indonesian stemmer
wordcloud                # Word cloud generation
scikit-learn             # Machine Learning library
requests                 # HTTP library
tensorflow               # Deep Learning framework
imbalanced-learn         # Handling imbalanced data (SMOTE)
```

---

## 🚀 Cara Menggunakan

### Skenario 1: Menjalankan Seluruh Pipeline (dari awal)

1. **Jalankan Scraping** (scraping.ipynb)
   - Buka `scraping.ipynb` di Jupyter
   - Run semua cells untuk scrape 50.000 ulasan
   - Output: `ulasan_aplikasi_shopee.csv`

2. **Jalankan Training** (sentimen_anlysis.ipynb)
   - Buka `sentimen_anlysis.ipynb`
   - Run semua cells untuk preprocessing dan training models
   - Output: Trained models disimpan di folder `models/`

3. **Jalankan Inference** (inference.ipynb)
   - Buka `inference.ipynb`
   - Run semua cells untuk testing model pada data baru
   - Output: Prediction results dan model comparison

### Skenario 2: Menggunakan Models Terlatih (Hanya Inference)

Jika sudah memiliki trained models di folder `models/`:

1. Buka `inference.ipynb`
2. Run hanya section "Load Model dan komponen lain"
3. Gunakan fungsi prediksi pada teks ulasan baru
4. Dapatkan sentiment prediction + confidence scores

### Contoh Penggunaan Inference

```python
# Contoh text ulasan baru
new_review = "Aplikasi shopee sangat bagus dan mudah digunakan"

# Predict dengan semua model
prediction_svm = predict_with_svm(new_review)
prediction_rf = predict_with_rf(new_review)
prediction_lstm = predict_with_lstm(new_review)

# Print hasil
print(f"SVM: {prediction_svm}")
print(f"Random Forest: {prediction_rf}")
print(f"LSTM: {prediction_lstm}")
```

---

## 📈 Models & Performance

### Machine Learning Models

| Model         | Vectorizer      | Split | Max Accuracy |
| ------------- | --------------- | ----- | ------------ |
| SVM           | TF-IDF          | 80/20 | ~70-75%      |
| Random Forest | CountVectorizer | 80/20 | ~65-70%      |
| Random Forest | TF-IDF          | 70/30 | ~68-72%      |

### Deep Learning Models

| Model | Tokenizer       | Split | Max Accuracy |
| ----- | --------------- | ----- | ------------ |
| LSTM  | Keras Tokenizer | 80/20 | ~72-76%      |
| GRU   | Keras Tokenizer | 80/20 | ~71-75%      |
| CNN   | Keras Tokenizer | 70/30 | ~70-74%      |

**Note**: Accuracy dapat bervariasi tergantung random seed, hyperparameter, dan data split.

---

## 🎯 Key Features

✅ **Web Scraping**: Otomatis mengambil 50.000 ulasan dari Google Play Store  
✅ **Text Preprocessing**: Cleaning, tokenization, stopword removal, stemming  
✅ **Feature Extraction**: TF-IDF, CountVectorizer, Keras Tokenizer  
✅ **Multiple Models**: 3 ML models + 3 DL models untuk comparison  
✅ **Class Balancing**: SMOTE untuk mengatasi imbalanced data  
✅ **Comprehensive Evaluation**: Cross-validation, confusion matrix, classification report  
✅ **Ensemble Prediction**: Voting mechanism untuk prediksi gabungan  
✅ **Visualization**: Word cloud, confusion matrix, accuracy plots, dll

---

## 📊 Dataset Information

**Sumber**: Google Play Store (Aplikasi Shopee)
**Total Samples**: 50,000 ulasan
**Kolom Utama**:

- `text`: Isi ulasan
- `rating`: Rating (1-5 bintang)
- `reviewCreatedVersion`: Versi aplikasi saat review
- `at`: Waktu review
- Kolom lainnya: username, app version, etc.

**Class Distribution** (Berdasarkan Rating):

- **Negative** (1-2 stars): ~20-25%
- **Neutral** (3 stars): ~10-15%
- **Positive** (4-5 stars): ~60-70%

---

## 🔧 Troubleshooting

### Issue: Module tidak ditemukan

**Solusi**:

```bash
pip install -r requirements.txt
```

### Issue: Google Play Scraper tidak bisa scrape

**Solusi**:

- Pastikan koneksi internet stabil
- Coba lagi beberapa saat kemudian (rate limiting)
- Gunakan VPN jika scraper diblock di region Anda

### Issue: Model file tidak ditemukan saat inference

**Solusi**:

- Pastikan menjalankan `sentimen_anlysis.ipynb` terlebih dahulu
- Periksa folder `models/` sudah dibuat dan berisi semua file
- Verifikasi nama file model di inference.ipynb sesuai dengan file yang disimpan

### Issue: Memory error saat training

**Solusi**:

- Gunakan batch processing
- Kurangi jumlah samples atau max_features di vectorizer
- Tutup aplikasi lain untuk membebaskan memory

---

## 📚 Libraries Used

- **pandas**: Data manipulation & analysis
- **numpy**: Numerical computations
- **matplotlib & seaborn**: Data visualization
- **nltk**: Natural language processing (tokenization, stopwords)
- **Sastrawi**: Indonesian text stemming
- **wordcloud**: Word frequency visualization
- **scikit-learn**: Machine learning algorithms
- **tensorflow/keras**: Deep learning frameworks
- **imbalanced-learn**: SMOTE for balancing classes

---

## 👨‍💻 Author & Project Info

**Author**: Ahmad Farizky  
**Project**: Analisis Sentimen Ulasan Pengguna Aplikasi Shopee  
**Institution**: DICODING  
**Date**: 2024-2025

---

## 📝 Catatan Penting

1. **Waktu Scraping**: Scraping 50.000 ulasan memerlukan waktu beberapa jam tergantung koneksi internet
2. **GPU Recommended**: Training deep learning models lebih cepat dengan GPU (TensorFlow CUDA)
3. **Preprocessing Cost**: Text preprocessing adalah proses yang time-consuming, terutama stemming
4. **Model Saving**: Models disimpan dengan joblib (sklearn) dan TensorFlow keras format
5. **Indonesian Language**: Proyek ini khusus untuk teks Bahasa Indonesia, menggunakan Sastrawi stemmer

---

## 📞 Contact & Questions

Untuk pertanyaan lebih lanjut, silakan buat issue atau hubungi penulis proyek.

---

**Last Updated**: 2026-04-25  
**Version**: 1.0
