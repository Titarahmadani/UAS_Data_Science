import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    """Class untuk preprocessing data Ionosphere"""
    
    def __init__(self, test_size=0.2, random_state=42):
        """
        Initialize DataPreprocessor
        
        Parameters:
        -----------
        test_size : float
            Proporsi data test (default: 0.2)
        random_state : int
            Random seed untuk reproducibility
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def check_data_quality(self, df):
        """Periksa kualitas data"""
        print("\nDATA QUALITY CHECK")
        print("=" * 40)
        
        # Check missing values
        missing_total = df.isnull().sum().sum()
        print(f"1. Missing Values: {missing_total} {'(Tidak ada)' if missing_total == 0 else '(Ada)'}")
        
        # Check duplicates
        duplicate_count = df.duplicated().sum()
        print(f"2. Duplicate Rows: {duplicate_count} {'(Tidak ada)' if duplicate_count == 0 else '(Ada)'}")
        
        # Check data types
        print(f"\n3. Data Types:")
        for i, col in enumerate(df.columns):
            dtype = df[col].dtype
            unique_count = df[col].nunique()
            print(f"   F{i:02d}: {dtype} | Unique values: {unique_count}")
        
        return missing_total, duplicate_count
    
    def analyze_target_distribution(self, df):
        """Analisis distribusi target"""
        print("\nTARGET DISTRIBUTION ANALYSIS")
        print("=" * 40)
        
        # Asumsi kolom terakhir adalah target
        target_col = df.iloc[:, -1]
        target_counts = target_col.value_counts()
        
        print(f"Target column: {df.columns[-1]}")
        print(f"Unique values: {target_counts.index.tolist()}")
        
        for value, count in target_counts.items():
            percentage = (count / len(df)) * 100
            print(f"   '{value}': {count} samples ({percentage:.1f}%)")
        
        # Visualisasi sederhana
        print(f"\nDistribution:")
        for value, count in target_counts.items():
            bar = '' * int(count / len(df) * 50)
            print(f"   {value}: {bar} {count}")
        
        return target_counts
    
    def encode_target(self, y):
        """Encode target variable"""
        print("\nLABEL ENCODING")
        print("=" * 40)
        
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Display mapping
        classes = self.label_encoder.classes_
        for cls in classes:
            encoded = self.label_encoder.transform([cls])[0]
            print(f"   '{cls}' → {encoded}")
        
        return y_encoded
    
    def preprocess(self, df):
        """
        Lakukan preprocessing lengkap
        
        Parameters:
        -----------
        df : DataFrame
            Dataset mentah
            
        Returns:
        --------
        tuple: (X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder)
        """
        print("\nCOMPLETE PREPROCESSING PIPELINE")
        print("=" * 40)
        
        # Pisahkan fitur dan target
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        
        print(f"1. Data Separation:")
        print(f"   Features (X): {X.shape}")
        print(f"   Target (y): {y.shape}")
        
        # Encode target
        y_encoded = self.encode_target(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y_encoded
        )
        
        print(f"\n2. Data Splitting (Train/Test):")
        print(f"   Training set: {X_train.shape[0]} samples ({int((1-self.test_size)*100)}%)")
        print(f"   Test set:     {X_test.shape[0]} samples ({int(self.test_size*100)}%)")
        
        print(f"\n3. Class Distribution:")
        train_counts = np.unique(y_train, return_counts=True)
        test_counts = np.unique(y_test, return_counts=True)
        
        print(f"   Training: Class 0: {train_counts[1][0]}, Class 1: {train_counts[1][1]}")
        print(f"   Test:     Class 0: {test_counts[1][0]}, Class 1: {test_counts[1][1]}")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"\n4. Feature Scaling (StandardScaler):")
        print(f"   Training mean after scaling: {X_train_scaled.mean():.4f}")
        print(f"   Training std after scaling:  {X_train_scaled.std():.4f}")
        print(f"   Test mean after scaling:     {X_test_scaled.mean():.4f}")
        print(f"   Test std after scaling:      {X_test_scaled.std():.4f}")
        
        # Simpan untuk penggunaan nanti
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        
        print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, self.scaler, self.label_encoder
    
    def get_preprocessed_data(self):
        """Dapatkan data yang sudah dipreprocess"""
        if self.X_train is None:
            raise ValueError("Data belum dipreprocess. Panggil method preprocess() terlebih dahulu.")
        
        return self.X_train, self.X_test, self.y_train, self.y_test