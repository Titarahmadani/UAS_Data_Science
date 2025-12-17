
# 📘 Judul Proyek
Klasifikasi Radar Returns dari Ionosfer Menggunakan Machine Learning dan Deep Learning

## 👤 Informasi
- **Nama:** Indikasari Tita Rahmadani
- **Repo:** (https://github.com/Titarahmadani/UAS_Data_Science)  
- **Video:** (https://drive.google.com/file/d/1NNeFEIy5V1n0sHI8RFyPl0qjW2HqFp5v/view?usp=sharing)  

---

# 1. 🎯 Ringkasan Proyek
- Menyelesaikan permasalahan klasifikasi sinyal radar ionosfer 
- Melakukan eksplorasi dan persiapan data (EDA & preprocessing) 
- Membangun 3 model: **Baseline (KKN)**, **Advanced (Random Forest)**, **Deep Learning (MLP)**  
- Melakukan evaluasi dan menentukan model terbaik  

---

# 2. 📄 Problem & Goals
**Problem Statements:**  
1. Dataset Ionosphere terdiri dari 34 fitur kompleks hasil fungsi autokorelasi; model harus mampu mempelajari pola non-linear untuk klasifikasi biner yang akurat.
2. Dataset berukuran relatif kecil (351 sampel), sehingga diperlukan teknik pemodelan yang efektif untuk mencegah overfitting.
3. Diperlukan perbandingan antara model baseline, machine learning lanjutan, dan deep learning untuk evaluasi trade-off antara kompleksitas dan performa.

**Goals:**  
1. Membangun model klasifikasi dengan akurasi yang tinggi pada data uji.
2. Menerapkan dan membandingkan performa tiga model: K-Nearest Neighbors (baseline), Random Forest (advanced ML), dan Multilayer Perceptron (Deep Learning).
3. Mengevaluasi model menggunakan metrik klasifikasi biner dan menentukan model terbaik.

---
## 📁 Struktur Folder
```
DATA-SCIENCE/
│
├── data/                               # Dataset asli
│   └── ionosphere.data
│
├── images/                             # Hasil visualisasi
│   ├── accuracy_comparison.png
│   ├── confusion_matrices.png
│   ├── corr_matrix.png
│   ├── feature_dist.png
│   ├── feature_importance.png
│   ├── target_dist.png
│   └── time_comparison.png
│
├── models/                             # Model yang telah disimpan
│   ├── model_knn.pkl
│   ├── model_rf.pkl
│   └── model_mlp.pkl
│
├── notebooks/                          # Notebook eksperimen
│   └── ML_Project.ipynb
│
├── src/                                # Kode sumber modular
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
|   |── train.py
│   └── visualization.py
│
├── .gitignore
├── Checklist Submit.md
├── Laporan Proyek Machine Learning.md
├── README.md
└── requirements.txt
```
---

# 3. 📊 Dataset
- **Sumber:** (https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik) 
- **Jumlah Data:** 351
- **Tipe:** Tabular  

### Fitur Utama
| Nama Fitur        Deskripsi                                                                     |
| ----------------- | --------------------------------------------------------------------------- |
| Fitur 0-33        | Nilai riil dari pemrosesan sinyal radar (hasil fungsi autokorelasi)         |
| Label             | 'g' (good) atau 'b' (bad) - target klasifikasi                              |

---

# 4. 🔧 Data Preparation
Transformasi:
- Encoding label 
- StandardScaler 
- Train-test split

---

# 5. 🤖 Modeling
- **Model 1 – Baseline:** K-Nearest Neighbors (KNN)  
- **Model 2 – Advanced ML:** Random Forest  
- **Model 3 – Deep Learning:** Multilayer Perceptron  

---

# 6. 🧪 Evaluation
**Metrik:**
- Accuracy
- F1-Score 

### Hasil Singkat
| Model | Score (Accuracy) | Catatan |
|-------|------------------|---------|
| K-Nearest Neighbors (KNN) | 0.8873 | Baseline model yang sederhana |
| Random Forest | 0.9577 | Performa terbaik dengan akurasi tinggi |
| MLP | 0.9577 | Performa sama dengan Random Forest |


---

# 7. 🏁 Kesimpulan
- Model terbaik: Random Forest & MLP 
- Alasan:
    - Kedua model memberikan performa tertinggi (95.77% accuracy)
    - Mengungguli baseline model secara signifikan (≈7% peningkatan)
    - Tidak menunjukkan overfitting yang signifikan
- Insight penting: 
    - Model ensemble seperti Random Forest sangat efektif untuk data tabular ukuran kecil
    - Deep learning (MLP) dapat mencapai performa setara tanpa tuning mendalam
    - Feature scaling sangat penting untuk KNN dan MLP

---

# 8. 🔮 Future Work
✅ Feature engineering lebih lanjut

✅ Hyperparameter tuning lebih ekstensif

✅ Ensemble methods (combining models)

✅ Membuat API (Flask/FastAPI)

✅ Membuat web application (Streamlit/Gradio)

✅ Improving inference speed

✅ Reducing model size

---

# 9. 🔁 Reproducibility

**Python Version:** 3.8

**Main Libraries & Versions:**
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
joblib==1.3.2