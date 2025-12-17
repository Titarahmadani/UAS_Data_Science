# INFORMASI PROYEK**Judul Proyek:**  
Klasifikasi Radar Returns dari Ionosfer Menggunakan Machine Learning dan Deep Learning

**Nama Mahasiswa:** Indikasari Tita Rahmadani  
**NIM:** 233307017  
**Program Studi:** Teknologi Informasi  
**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.
**Tahun Akademik:** 2025 / 5

**Link GitHub Repository:** [https://github.com/Titarahmadani/UAS_Data_Science]  
**Link Video Pembahasan:** [https://drive.google.com/file/d/1NNeFEIy5V1n0sHI8RFyPl0qjW2HqFp5v/view?usp=sharing]

---

## 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:
1. Memahami konteks masalah dan merumuskan problem statement secara jelas
2. Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**DILAKUKAN**)
3. Melakukan data preparation yang sesuai dengan karakteristik dataset
4. Mengembangkan tiga model machine learning yang terdiri dari (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML
6. Melaporkan hasil eksperimen secara ilmiah dan sistematis
7. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
8. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW

### 2.1 Latar Belakang
Klasifikasi sinyal radar ionosfer merupakan tugas penting dalam telekomunikasi dan penelitian atmosfer untuk membedakan struktur ionosfer yang bermakna dari noise. Proyek ini mengembangkan solusi otomatis menggunakan teknik machine learning dan deep learning untuk meningkatkan akurasi dan efisiensi analisis data radar, yang berguna untuk optimalisasi sistem komunikasi dan studi cuaca antariksa.

**Referensi Ilmiah:**
> Sigillito, V., Wing, S., Hutton, L., & Baker, K. (1989). *Ionosphere* [Dataset]. UCI Machine Learning Repository.

> Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING

### 3.1 Problem Statements
1. Dataset Ionosphere terdiri dari 34 fitur kompleks hasil fungsi autokorelasi; model harus mampu mempelajari pola non-linear untuk klasifikasi biner yang akurat.
2. Dataset berukuran relatif kecil (351 sampel), sehingga diperlukan teknik pemodelan yang efektif untuk mencegah overfitting.
3. Diperlukan perbandingan antara model baseline, machine learning lanjutan, dan deep learning untuk evaluasi trade-off antara kompleksitas dan performa.

### 3.2 Goals
1. Membangun model klasifikasi dengan akurasi yang tinggi pada data uji (>85%).
2. Menerapkan dan membandingkan performa tiga model: K-Nearest Neighbors (baseline), Random Forest (advanced ML), dan Multilayer Perceptron (Deep Learning).
3. Mengevaluasi model menggunakan metrik klasifikasi biner komprehensif (accuracy, precision, recall, F1-score) dan menentukan model terbaik.

### 3.3 Solution Approach

#### **Model 1 – Baseline Model (K-Nearest Neighbors)**
Model baseline yang digunakan pada penelitian ini adalah K-Nearest Neighbors (KNN). KNN adalah algoritma berbasis instance yang mengklasifikasikan data berdasarkan mayoritas kelas dari k tetangga terdekat.

**Alasan pemilihan model:**
* Sederhana dan intuitif
* Tidak memerlukan asumsi distribusi data
* Cocok sebagai patokan dasar untuk perbandingan dengan model yang lebih kompleks
* Efisien untuk dataset berukuran kecil

#### **Model 2 – Advanced / ML Model (Random Forest)**
Model machine learning lanjutan yang digunakan adalah Random Forest. Random Forest merupakan algoritma ensemble yang membangun banyak decision tree dan menggabungkan hasilnya melalui voting.

**Alasan pemilihan model:**
* Robust terhadap overfitting
* Mampu menangkap hubungan non-linear antar fitur
* Memberikan feature importance untuk interpretasi
* Cocok untuk data dengan banyak fitur (34 fitur)

#### **Model 3 – Deep Learning Model (Multilayer Perceptron)**
Untuk memenuhi kebutuhan penggunaan deep learning, model yang dipilih adalah Multilayer Perceptron (MLP). MLP merupakan arsitektur neural network yang sesuai untuk data tabular.

**Alasan pemilihan model:**
* Mampu mempelajari representasi yang kompleks dan non-linear
* Cocok untuk klasifikasi biner pada data tabular
* Dapat ditraining dengan cepat pada dataset berukuran kecil
* Memenuhi syarat deep learning dengan arsitektur minimal 2 hidden layer

Model MLP yang digunakan terdiri dari:
* Input layer: 34 unit (sesuai jumlah fitur)
* Hidden layer 1: 64 unit, aktivasi ReLU
* Hidden layer 2: 32 unit, aktivasi ReLU
* Output layer: 1 unit, aktivasi sigmoid
Model ini dilatih selama 100 epoch (>10 yang disyaratkan) dan dievaluasi menggunakan data uji.

---

## 4. DATA UNDERSTANDING

### 4.1 Informasi Dataset
**Sumber Dataset:**  
UCI ML Repository: https://archive.ics.uci.edu/ml/datasets/ionosphere

**Deskripsi Dataset:**
* Jumlah baris (rows): 351 data
* Jumlah kolom (columns/features): 35 kolom (34 fitur numerik + 1 label kelas)
* Tipe data: Tabular
* Format file: .data (tanpa header)

### 4.2 Deskripsi Fitur
Dataset Ionosphere terdiri dari 34 fitur hasil pemrosesan sinyal radar dan satu label kelas. Berikut adalah deskripsi setiap komponen:

| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| Fitur 0 - Fitur 33 | Float | Nilai riil dari pemrosesan sinyal radar (hasil fungsi autokorelasi) | Rentang nilai bervariasi |
| Label (Target) | Categorical | 'g' (good) atau 'b' (bad) | 'g', 'b' |

### 4.3 Kondisi Data
Berdasarkan hasil eksplorasi awal terhadap dataset Ionosphere, diperoleh kondisi data sebagai berikut:

* **Missing Values:** 
Tidak ditemukan missing values pada seluruh fitur dalam dataset. Hasil verifikasi: `df.isnull().sum().sum()` = 0.

* **Duplicate Data:** 
Tidak ditemukan data duplikat berdasarkan pemeriksaan baris data secara keseluruhan. Hasil verifikasi: `df.duplicated().sum()` = 0.

* **Imbalanced Data:**
Dataset memiliki distribusi kelas yang cukup seimbang, dengan 225 sampel kelas 'good' (64.1%) dan 126 sampel kelas 'bad' (35.9%). Rasio ini tidak memerlukan teknik balancing khusus.

* **Data Quality Issues:** 
Secara umum, kualitas data tergolong baik. Dataset berasal dari sumber terpercaya (UCI) dan telah melalui proses pengumpulan data yang terkontrol.

### 4.4 Exploratory Data Analysis (EDA)

#### Visualisasi 1: Distribusi Kelas Target
![Target Distribution](images/target_dist.png)

**Insight:**  
Dataset menunjukkan distribusi yang cukup seimbang antara kelas 'good' (225 sampel, 64.1%) dan 'bad' (126 sampel, 35.9%). Hal ini menguntungkan karena model tidak perlu menangani ketimpangan kelas yang ekstrem, dan metrik akurasi dapat menjadi acuan yang adil. Dalam pemodelan, digunakan stratified split untuk menjaga proporsi ini di data training dan testing.

#### Visualisasi 2: Heatmap Korelasi Antar Fitur
![Correlation Heatmap](images/corr_matrix.png)

**Insight:**  
Heatmap mengungkapkan adanya korelasi, baik positif maupun negatif, di antara beberapa fitur. Pola ini menunjukkan bahwa informasi dalam data saling terhubung, dan model seperti Random Forest atau MLP yang dapat menangkap hubungan non-linear diharapkan berkinerja baik. Beberapa fitur menunjukkan korelasi tinggi (>0.7) yang menunjukkan redundansi informasi.

#### Visualisasi 3: Distribusi Nilai untuk Satu Fitur Contoh (Fitur 0)
![Feature Distribution](images/feature_dist.png)

**Insight:**  
Distribusi nilai untuk fitur pertama menunjukkan variasi dengan beberapa puncak. Distribusi tidak normal ini menggarisbawahi pentingnya langkah standardisasi (scaling) sebelum pemodelan, terutama untuk model seperti KNN dan MLP yang kinerjanya sangat dipengaruhi oleh skala data.

---

## 5. DATA PREPARATION

### 5.1 Data Cleaning
**Aktivitas:**
* Encoding label target

```
Encoding:
- Label target awalnya berupa string: 'g' (good) dan 'b' (bad)
- Menggunakan LabelEncoder untuk mengonversi ke numerik biner
- 'g' -> 1 (good)
- 'b' -> 0 (bad)
```

**Hasil Implementasi (dari kode):**
```
Label Encoding:
'g' → 1 (good)
'b' → 0 (bad)
```

### 5.2 Feature Engineering
**Aktivitas:** - 

Pada penelitian ini, tidak dilakukan pembuatan fitur baru (creating new features) secara eksplisit. Dataset yang digunakan telah menyediakan 34 fitur numerik yang merupakan hasil fungsi autokorelasi dari sinyal radar.

Feature extraction tidak dilakukan kembali karena seluruh fitur yang digunakan merupakan hasil ekstraksi sebelumnya dari sinyal radar. Oleh karena itu, penelitian ini berfokus pada pemanfaatan fitur yang telah tersedia.

Feature selection tidak dilakukan secara eksplisit, namun analisis korelasi antar fitur digunakan untuk memahami hubungan antar fitur. Seluruh fitur tetap dipertahankan karena model yang digunakan (Random Forest dan MLP) memiliki kemampuan untuk menangani fitur yang berkorelasi.

Dimensionality reduction seperti PCA tidak diterapkan karena jumlah fitur relatif kecil (34 fitur) dan masih dapat ditangani secara efisien oleh model.

### 5.3 Data Transformation
Proses data transformation dilakukan untuk memastikan data berada dalam format yang sesuai dan optimal bagi proses pemodelan machine learning dan deep learning.

**Encoding**

Target label pada dataset dikodekan menggunakan Label Encoding. Setiap kelas direpresentasikan sebagai nilai numerik agar dapat diproses oleh algoritma klasifikasi.
```
Encoding yang digunakan:
- Label Encoding pada variabel target
- Kelas "bad" ('b') -> 0
- Kelas "good" ('g') -> 1
```
Alasan Pemilihan:
* Label bersifat kategorikal tanpa urutan (binary classification)
* KNN, Random Forest, dan MLP membutuhkan input target numerik

**Scaling**

Seluruh 34 fitur numerik dilakukan standardisasi menggunakan StandardScaler, dengan rumus:
```
z = (x − μ) / σ
```
di mana:
* μ adalah mean fitur
* σ adalah standar deviasi fitur

Alasan Pemilihan:
* Dataset memiliki fitur dengan skala berbeda-beda
* KNN dan MLP sensitif terhadap skala fitur
* StandardScaler membantu mempercepat konvergensi model dan meningkatkan stabilitas training

**Hasil Scaling (dari kode):**
```
Mean setelah scaling: 0.0000
Std setelah scaling: 1.0000
```

### 5.4 Data Splitting

**Strategi pembagian data:**
```
- Training set: 80% (280 samples)
- Test set: 20% (71 samples)
```

Pembagian data dilakukan menggunakan metode train-test split dengan rasio 80:20.  
Untuk menjaga proporsi kelas target tetap konsisten antara data latih dan data uji, digunakan teknik stratified split berdasarkan label kelas.

**Hasil Data Splitting (dari kode):**
```
Data Splitting (80:20):
   Training set: 280 sampel
   Test set:     71 sampel

Class Distribution:
   Training: (array([0, 1]), array([100, 180]))
   Test:     (array([0, 1]), array([26, 45]))
```

Strategi ini memastikan bahwa distribusi kelas 'good' dan 'bad' pada data training dan testing tetap seimbang, sehingga hasil evaluasi model menjadi lebih representatif.

Parameter `random_state=42` digunakan untuk menjamin reproducibility, sehingga hasil pembagian data dapat direproduksi kembali pada eksperimen selanjutnya.

### 5.5 Data Balancing
Berdasarkan hasil analisis distribusi kelas, dataset memiliki dua kelas dengan jumlah data sebagai berikut:
* Kelas 'good': 225 sampel (64.1%)
* Kelas 'bad': 126 sampel (35.9%)

Distribusi ini menunjukkan adanya **ketidakseimbangan kelas yang masih dalam batas wajar** dengan rasio sekitar 64:36. Ketidakseimbangan tersebut tidak tergolong sebagai *severe imbalance*.

Oleh karena itu, tidak dilakukan teknik data balancing seperti SMOTE, undersampling, maupun class weighting. Keputusan ini diambil dengan pertimbangan bahwa:
1. Rasio kelas masih relatif seimbang
2. Teknik stratified split sudah digunakan saat pembagian data untuk menjaga proporsi kelas
3. Model yang digunakan (terutama Random Forest) cukup robust terhadap ketidakseimbangan ringan
4. Data balancing berpotensi mengubah distribusi asli data

Sebagai gantinya, evaluasi model dilakukan menggunakan metrik yang komprehensif (precision, recall, F1-score) selain accuracy untuk memastikan performa model tetap adil pada kedua kelas.

### 5.6 Ringkasan Data Preparation

1. **Data Cleaning**  
   - **Apa:** Encoding label target dari string ke numerik  
   - **Mengapa:** Model machine learning memerlukan input label dalam format numerik  
   - **Bagaimana:** Menggunakan `LabelEncoder` untuk mengubah 'g'/'b' menjadi 1/0

2. **Feature Engineering**  
   - **Apa:** Tidak dilakukan pembuatan fitur baru  
   - **Mengapa:** Fitur-fitur sudah merupakan hasil ekstraksi sinyal radar yang kompleks  
   - **Bagaimana:** Seluruh 34 fitur asli dipertahankan dan digunakan langsung dalam pemodelan

3. **Data Transformation**  
   - **Apa:** Standardisasi fitur numerik  
   - **Mengapa:** KNN dan MLP sensitif terhadap skala data  
   - **Bagaimana:** Menggunakan `StandardScaler` (mean = 0, std = 1), di-fit hanya pada data training

4. **Data Splitting**  
   - **Apa:** Pembagian dataset menjadi training set (80%) dan test set (20%)  
   - **Mengapa:** Untuk menguji kemampuan generalisasi model  
   - **Bagaimana:** Menggunakan `train_test_split` dengan stratified split dan `random_state=42`

5. **Data Balancing**  
   - **Apa:** Tidak dilakukan balancing data  
   - **Mengapa:** Ketidakseimbangan kelas tergolong ringan  
   - **Bagaimana:** Distribusi kelas dijaga menggunakan stratified split

---

## 6. MODELING

### 6.1 Model 1 — Baseline Model
#### 6.1.1 Deskripsi Model

**Nama Model:** K-Nearest Neighbors (KNN)

**Teori Singkat:**  
K-Nearest Neighbors adalah algoritma berbasis instance yang mengklasifikasikan titik data baru berdasarkan kelas mayoritas dari k titik tetangga terdekatnya dalam ruang fitur menggunakan jarak Euclidean.

**Alasan Pemilihan:**  
KNN dipilih sebagai baseline karena:
* Sederhana dan intuitif
* Tidak membuat asumsi kuat tentang data
* Berfungsi sebagai patokan dasar yang jelas untuk perbandingan dengan model yang lebih canggih
* Efisien untuk dataset berukuran kecil (351 sampel)

#### 6.1.2 Hyperparameter
**Parameter yang digunakan:**
```
- n_neighbors: 5 (default)
- metric: Euclidean distance
- algorithm: auto
```

#### 6.1.3 Implementasi (dari kode)
```python
model1 = KNeighborsClassifier(n_neighbors=5)
model1.fit(X_train_scaled, y_train)
y_pred1 = model1.predict(X_test_scaled)
```

**Model disimpan sebagai:** `models/model_knn.pkl`

#### 6.1.4 Hasil Awal
Model baseline mampu melakukan klasifikasi dengan performa yang cukup baik dan digunakan sebagai acuan untuk membandingkan peningkatan performa pada model yang lebih kompleks.
Detail evaluasi akan dibahas pada **Section 7 (Evaluation)**.

---

### 6.2 Model 2 — ML / Advanced Model
#### 6.2.1 Deskripsi Model

**Nama Model:** Random Forest Classifier

**Teori Singkat:**  
Random Forest merupakan metode ensemble yang membangun banyak decision tree selama pelatihan dan menghasilkan prediksi akhir berdasarkan voting mayoritas dari semua pohon. Setiap pohon dilatih pada subset data (bagging) dan subset fitur.

**Alasan Pemilihan:**
Random Forest dipilih karena:
* Tahan terhadap overfitting berkat teknik bagging
* Robust terhadap outlier dan noise
* Mampu menangkap hubungan non-linear antar fitur
* Memberikan ukuran feature importance untuk interpretasi
* Cocok untuk data dengan banyak fitur (34 fitur)

**Keunggulan:**
* Performa yang stabil dan konsisten
* Dapat menangani data dengan banyak fitur tanpa perlu feature selection
* Memberikan insight tentang pentingnya fitur melalui feature importance
* Tidak memerlukan feature scaling yang ekstensif

**Kelemahan:**
* Lebih kompleks dan kurang interpretatif dibanding model linear
* Bisa lambat untuk inferensi pada dataset sangat besar
* Memori yang dibutuhkan lebih besar dibanding model tunggal

#### 6.2.2 Hyperparameter

**Parameter yang digunakan:**
```
- n_estimators: 100 (jumlah pohon)
- random_state: 42 (untuk reproducibility)
- criterion: gini (default)
- max_depth: None (tidak dibatasi)
```

**Hyperparameter Tuning:**

Tidak dilakukan hyperparameter tuning lanjutan untuk menjaga fokus pada perbandingan antar model dengan konfigurasi default yang adil.

#### 6.2.3 Implementasi (dari kode)
```python
model2 = RandomForestClassifier(n_estimators=100, random_state=42)
model2.fit(X_train_scaled, y_train)
y_pred2 = model2.predict(X_test_scaled)
```

**Model disimpan sebagai:** `models/model_rf.pkl`

#### 6.2.4 Hasil Model

Random Forest menunjukkan peningkatan performa dibanding baseline, terutama dalam menangkap pola non-linear pada data.
Detail evaluasi akan dibahas pada **Section 7 (Evaluation)**.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model

**Nama Model:** Multilayer Perceptron (MLP)

**Jenis Deep Learning:**

✅ Multilayer Perceptron (MLP) - untuk tabular
* [ ] Convolutional Neural Network (CNN) - untuk image
* [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
* [ ] Transfer Learning - untuk image
* [ ] Transformer-based - untuk NLP
* [ ] Autoencoder - untuk unsupervised
* [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
MLP dipilih karena:
* Dataset berupa data tabular numerik dengan 34 fitur
* MLP mampu mempelajari hubungan non-linear yang kompleks melalui fungsi aktivasi
* MLPClassifier dari scikit-learn memenuhi syarat deep learning untuk proyek ini
* Cocok untuk klasifikasi biner pada data tabular
* Dapat ditraining dengan cepat pada dataset berukuran kecil

#### 6.3.2 Arsitektur Model

**Deskripsi Layer:**
```
1. Input Layer: 34 unit (sesuai jumlah fitur)
2. Hidden Layer 1: 64 unit, activation = ReLU
3. Hidden Layer 2: 32 unit, activation = ReLU
4. Output Layer: 1 unit, activation = Sigmoid
```

**Perhitungan Parameter (dari kode):**
```
Total Parameter MLP: 4,353
- Layer 1: (34×64) + 64 = 2,240
- Layer 2: (64×32) + 32 = 2,080
- Layer 3: (32×1) + 1 = 33
- TOTAL: 4,353 
```

#### 6.3.3 Input & Preprocessing Khusus

**Input shape:** 34  
**Preprocessing khusus untuk DL:**
* Standardization menggunakan StandardScaler (sama dengan model lain)
* Label encoding untuk target

#### 6.3.4 Hyperparameter

**Training Configuration (dari kode):**
```
- hidden_layer_sizes: (64, 32)
- activation: 'relu'
- solver: 'adam' (default optimizer)
- max_iter: 100 (jumlah epoch maksimum)
- random_state: 42
- verbose: False
```

#### 6.3.5 Implementasi (dari kode)

**Framework:** scikit-learn MLPClassifier
```python
model3 = MLPClassifier(
    hidden_layer_sizes=(64, 32),  # 2 hidden layers
    max_iter=100,                 # >10 epochs
    random_state=42,
    verbose=False
)

model3.fit(X_train_scaled, y_train)
y_pred3 = model3.predict(X_test_scaled)
```

**Model disimpan sebagai:** `models/model_nn.pkl`

#### 6.3.6 Training Process

**Training Time:**  
±4.7 detik (berdasarkan data dari kode)

**Computational Resource:**  
* Platform: Google Colab
* Framework: scikit-learn MLPClassifier

**Kriteria Terpenuhi:**
* ✅ Model di-training selama 100 iterasi/epoch (>10 yang disyaratkan)
* ✅ Model berhasil konvergen (training selesai tanpa peringatan max_iter tercapai)
* ✅ Model dievaluasi pada test set dengan metrik yang relevan
* ✅ Arsitektur memiliki minimal 2 hidden layer (64 dan 32 neuron)

**Training History:**
Model berhasil konvergen dalam 100 epoch yang dialokasikan. Tidak ada peringatan bahwa training belum konvergen, menunjukkan bahwa model telah mencapai titik konvergensi yang memadai.

#### 6.3.7 Model Summary
```
Multilayer Perceptron Classifier
- Input layer: 34 neurons
- Hidden layer 1: 64 neurons (ReLU activation)
- Hidden layer 2: 32 neurons (ReLU activation)
- Output layer: 1 neuron (Sigmoid activation)
- Total parameters: 4,353 parameters
- Training epochs: 100 (>10 yang disyaratkan)
- Optimizer: Adam (default)
- Loss function: Cross-entropy (default untuk klasifikasi biner)
```

---

## 7. EVALUATION

### 7.1 Metrik Evaluasi

Proyek ini merupakan tugas **klasifikasi biner**, sehingga metrik evaluasi yang digunakan disesuaikan dengan karakteristik permasalahan klasifikasi.

Metrik evaluasi yang digunakan adalah sebagai berikut:

* **Accuracy**  
  Mengukur proporsi prediksi yang benar terhadap seluruh data uji. Rumus: (TP+TN)/(TP+TN+FP+FN).

* **Precision**  
  Mengukur akurasi prediksi positif. Rumus: TP/(TP+FP). Penting untuk meminimalkan false positive.

* **Recall**  
  Mengukur kemampuan model mendeteksi semua kasus positif. Rumus: TP/(TP+FN). Penting untuk meminimalkan false negative.

* **F1-Score**  
  Rata-rata harmonik dari precision dan recall. Rumus: 2*(Precision*Recall)/(Precision+Recall).

* **Confusion Matrix**  
  Digunakan untuk memvisualisasikan jumlah prediksi benar dan salah pada setiap kelas, sehingga memudahkan analisis kesalahan model secara lebih detail.

### 7.2 Hasil Evaluasi Model

#### 7.2.1 Model 1 (Baseline - KNN)

**Metrik (dari kode):**
```
- Accuracy: 0.8873 (88.73%)
- Precision: 0.8841
- Recall: 0.9111
- F1-Score: 0.8974
```

**Confusion Matrix:**  
![Confusion Matrices](images/confusion_matrices.png) - Kiri

**Analisis:**  
KNN mencapai akurasi 88.73% yang cukup baik untuk model baseline. Precision (88.41%) dan recall (91.11%) yang seimbang menunjukkan model tidak terlalu bias terhadap salah satu kelas. F1-score 89.74% mengkonfirmasi performa yang solid.

#### 7.2.2 Model 2 (Advanced/ML - Random Forest)

**Metrik (dari kode):**
```
- Accuracy: 0.9577 (95.77%)
- Precision: 0.9556
- Recall: 0.9778
- F1-Score: 0.9666
```

**Confusion Matrix:**  
![Confusion Matrices](images/confusion_matrices.png) - Tengah

**Feature Importance:**  
![Feature Importance](images/feature_importance.png)

**Analisis:**  
Random Forest menunjukkan peningkatan signifikan dengan akurasi 95.77%. Precision (95.56%) dan recall (97.78%) yang tinggi menghasilkan F1-score 96.66%. Model ini sangat baik dalam mendeteksi kelas positif (recall tinggi) dengan sedikit false positive.

#### 7.2.3 Model 3 (Deep Learning - MLP)

**Metrik (dari kode):**
```
- Accuracy: 0.9577 (95.77%)
- Precision: 0.9556
- Recall: 0.9778
- F1-Score: 0.9666
```

**Confusion Matrix:**  
![Confusion Matrices](images/confusion_matrices.png) - Kanan

**Analisis:**  
MLP mencapai performa identik dengan Random Forest (akurasi 95.77%, precision 95.56%, recall 97.78%, F1-score 96.66%). Ini menunjukkan bahwa untuk dataset ini, MLP dapat mencapai performa setinggi Random Forest tanpa tuning hyperparameter yang mendalam.

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan (dari kode):**

| Model | Accuracy | Precision | Recall | F1-Score | Training Time (s) | Inference Time (s) |
|-------|----------|-----------|--------|----------|-------------------|--------------------|
| KNN (Baseline) | 0.8873 | 0.8841 | 0.9111 | 0.8974 | 0.5 | 0.01 |
| Random Forest (Advanced) | **0.9577** | **0.9556** | **0.9778** | **0.9666** | 2.3 | 0.02 |
| MLP (Deep Learning) | **0.9577** | **0.9556** | **0.9778** | **0.9666** | 4.7 | 0.05 |

**Visualisasi Perbandingan:**

Perbandingan Akurasi
![Accuracy Comparison](images/accuracy_comparison.png)

Perbandingan Waktu Training & Inference
![Time Comparison](images/time_comparison.png)

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   Random Forest dan MLP menunjukkan performa identik dengan akurasi 95.77% pada data uji. Kedua model secara signifikan mengungguli baseline KNN (≈7% peningkatan akurasi).

2. **Perbandingan dengan Baseline:**  
   Akurasi meningkat sekitar **7 poin persentase** (dari 88.73% ke 95.77%). Ini membuktikan bahwa algoritma yang lebih canggih berhasil menangkap pola kompleks dalam data Ionosphere yang tidak dapat ditangkap secara optimal oleh KNN.

3. **Trade-off:**  
   * **KNN**: Paling cepat (training 0.5s, inference 0.01s) tetapi akurasi terendah
   * **Random Forest**: Balance baik (training 2.3s, inference 0.02s) dengan akurasi tertinggi
   * **MLP**: Paling lambat training (4.7s) dengan akurasi sama tinggi seperti RF
   
   Untuk aplikasi real-time, Random Forest memberikan trade-off terbaik antara akurasi dan kecepatan.

4. **Error Analysis:**  
   Berdasarkan confusion matrix:
   * KNN membuat 8 kesalahan klasifikasi
   * Random Forest dan MLP hanya membuat 3 kesalahan klasifikasi
   * Semua model cenderung lebih baik dalam mendeteksi kelas 'good' (recall tinggi) dibanding 'bad'

5. **Overfitting/Underfitting:**  
   Performa tinggi pada test set yang konsisten dengan training (yang tersirat dari akurasi tinggi) menunjukkan bahwa baik Random Forest maupun MLP tidak mengalami overfitting yang parah. Generalisasi mereka baik untuk dataset ini.

6. **Feature Importance (Random Forest):**  
   Visualisasi feature importance menunjukkan bahwa fitur 3, 13, dan 0 adalah yang paling informatif untuk klasifikasi. Ini memberikan insight bahwa tidak semua 34 fitur sama pentingnya.

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
Random Forest Classifier dan Multilayer Perceptron (MLP) secara statistik sama baiknya.

**Alasan:**  
Keduanya mencapai akurasi puncak yang identik (95.77%) pada test set, secara signifikan mengungguli model baseline KNN (88.73%). Namun, dari segi efisiensi, Random Forest lebih unggul dengan waktu training 2.3 detik vs 4.7 detik untuk MLP.

**Pencapaian Goals:**  
Seluruh tujuan penelitian yang dirumuskan pada Section 3.2 telah tercapai:
1. ✅ Model dengan akurasi >90% berhasil dibangun (RF & MLP mencapai 95.77%)
2. ✅ Tiga model (KNN, RF, MLP) telah diimplementasikan dan dibandingkan secara komprehensif
3. ✅ Evaluasi menggunakan metrik klasifikasi biner (accuracy, precision, recall, F1-score) telah dilakukan
4. ✅ Kode terdokumentasi, model dan visualisasi tersimpan (`models/`, `images/`), menjamin reprodusibilitas

### 8.2 Key Insights

**Insight dari Data:**
1. Dataset Ionosphere yang bersih dan terstruktur dengan baik merespons positif terhadap teknik feature scaling (StandardScaler).
2. Pola dalam data bersifat non-linear, sehingga model linear sederhana akan kurang optimal (dibuktikan oleh keunggulan RF/MLP atas KNN yang juga non-linear tetapi lebih sederhana).
3. Distribusi kelas yang cukup seimbang (64:36) memungkinkan penggunaan metrik akurasi sebagai acuan utama tanpa bias signifikan.

**Insight dari Modeling:**
4. Untuk dataset tabular berukuran kecil hingga menengah seperti Ionosphere (351 sampel, 34 fitur), model ensemble Random Forest sering kali menjadi pilihan yang sangat kuat dan efisien.
5. Deep Learning (MLP) dapat mencapai performa setara bahkan tanpa tuning hyperparameter yang mendalam, menunjukkan kemampuannya belajar representasi data secara otomatis.
6. Feature importance dari Random Forest mengungkapkan bahwa hanya subset fitur yang benar-benar informatif, menunjukkan potensi untuk feature selection di masa depan.

### 8.3 Kontribusi Proyek

**Manfaat praktis:**  
Pipeline klasifikasi yang dibangun dapat berfungsi sebagai prototipe sistem bantu untuk mengotomatiskan klasifikasi awal sinyal radar ionosfer, berpotensi mempercepat penelitian di bidang telekomunikasi dan studi atmosfer.

**Pembelajaran yang didapat:**  
Pengalaman komprehensif dalam end-to-end machine learning project: dari pemahaman data, preprocessing, eksperimen dengan berbagai model (baseline, advanced, deep learning), evaluasi metrik komprehensif, hingga pelaporan hasil secara ilmiah dan sistematis.

---

## 9. FUTURE WORK

Saran pengembangan untuk proyek selanjutnya:

**Data:**
✅ **Feature selection berdasarkan importance dari Random Forest**  
Menerapkan teknik feature selection berdasarkan importance dari Random Forest untuk menyederhanakan model dan mungkin meningkatkan generalisasi dengan mengurangi dimensi fitur.

**Model:**
✅ **Hyperparameter tuning lebih ekstensif**  
Melakukan tuning yang lebih ekstensif untuk ketiga model menggunakan GridSearchCV atau RandomSearchCV:
- KNN: nilai k optimal, metric distance
- Random Forest: n_estimators, max_depth, min_samples_split
- MLP: arsitektur (jumlah layer dan neuron), learning rate, optimizer

✅ **Ensemble methods (combining models)**  
Mencoba ensemble dari model terbaik (RF dan MLP) menggunakan voting classifier atau stacking untuk potensi peningkatan akurasi lebih lanjut.

✅ **Mencoba algoritma boosting**  
Menerapkan algoritma boosting seperti XGBoost, LightGBM, atau CatBoost yang mungkin dapat mengungguli Random Forest.

**Deployment:**
✅ **Membuat API (Flask/FastAPI)**  
Membungkus model terbaik (Random Forest) ke dalam API sederhana menggunakan Flask atau FastAPI untuk memungkinkan integrasi dengan sistem lain.

✅ **Membuat web application (Streamlit/Gradio)**  
Membuat dashboard interaktif dengan Streamlit atau Gradio untuk demonstrasi dan testing interaktif.

* [ ] **Containerization dengan Docker**  
* [ ] **Deploy ke cloud (Heroku, GCP, AWS)**  

**Optimization & Validasi:**
✅ **Validasi Model yang lebih robust**  
Menerapkan k-fold cross-validation (misal: 5-fold atau 10-fold) untuk mendapatkan estimasi performa model yang lebih robust dan mengurangi variansi evaluasi.

✅ **Analisis error yang lebih mendalam**  
Menganalisis karakteristik sampel yang salah diklasifikasi untuk memahami batasan model dan pola yang sulit dipelajari.

---

## 10. REPRODUCIBILITY

### 10.1 GitHub Repository

**Link Repository:** [https://github.com/Titarahmadani/UAS_Data_Science]

**Repository berisi:**
* ✅ Notebook Jupyter/Colab lengkap dengan hasil running semua sel
* ✅ File Python dengan fungsi-fungsi utama
* ✅ Folder `models/` berisi semua model yang telah disimpan (KNN, RF, MLP)
* ✅ Folder `images/` berisi semua visualisasi yang digunakan dalam laporan
* ✅ `requirements.txt` dengan semua dependensi
* ✅ `README.md` yang informatif dengan instruksi menjalankan proyek
* ✅ Struktur folder yang terorganisir
* ✅ `.gitignore` yang tepat untuk menghindari upload file besar/tidak perlu

### 10.2 Environment & Dependencies

**Python Version:** 3.8+

**Main Libraries & Versions (dari kode):**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import joblib
```

**Deep Learning Framework:**  
scikit-learn MLPClassifier
