import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def load_data(file_path, header=None):
    """
    Load dataset Ionosphere dari file
    
    Parameters:
    -----------
    file_path : str
        Path ke file dataset
    header : None or int
        Baris header (default: None untuk no header)
    
    Returns:
    --------
    DataFrame
        Dataset yang sudah diload
    """
    print(f"Loading data from {file_path}")
    
    try:
        df = pd.read_csv(file_path, header=header)
        print(f"Data loaded successfully")
        print(f"   Shape: {df.shape}")
        print(f"   Columns: {df.shape[1]}")
        print(f"   Samples: {df.shape[0]}")
        return df
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        raise
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        raise

def explore_dataset(df, sample_size=5):
    """
    Melakukan eksplorasi awal dataset
    
    Parameters:
    -----------
    df : DataFrame
        Dataset
    sample_size : int
        Jumlah sampel yang ditampilkan
    """
    print("\nDATASET EXPLORATION")
    print("=" * 40)
    
    # Display basic info
    print("1. Dataset Info:")
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {df.columns.tolist()}")
    
    # Display data types
    print(f"\n2. Data Types:")
    for col in df.columns:
        dtype = df[col].dtype
        print(f"   {col}: {dtype}")
    
    # Display sample data
    print(f"\n3. Sample Data (first {sample_size} rows):")
    print(df.head(sample_size))
    
    # Display summary statistics
    print("\n4. Summary Statistics:")
    print(df.describe())
    
    return df