"""
Data Loader for Hospital Readmission Dataset
Handles loading, preprocessing, and splitting data
"""
import pandas as pd
import numpy as np
from sklearn.train_test_split import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
from torch.utils.data import DataLoader
from timeseries_processor import PatientTimeSeriesBuilder, TimeSeriesPatientDataset


class DiabedicDataLoader:
    """Data loading and preprocessing for diabetic patient data."""
    
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df = None
        self.scalers = {}
        self.label_encoders = {}
        
    def load_data(self):
        """Load CSV data."""
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded data shape: {self.df.shape}")
        print(f"Columns: {self.df.columns.tolist()}")
        return self.df
    
    def preprocess(self):
        """Clean and preprocess data."""
        if self.df is None:
            self.load_data()
        
        df = self.df.copy()
        
        # Handle missing values
        df = df.dropna(subset=['patient_nbr'])
        
        # Ensure required columns exist
        if 'encounter_id' not in df.columns:
            df['encounter_id'] = range(len(df))
        if 'encounter_date' not in df.columns:
            df['encounter_date'] = pd.date_range(start='2020-01-01', periods=len(df))
        
        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df['encounter_date']):
            df['encounter_date'] = pd.to_datetime(df['encounter_date'], errors='coerce')
        
        # Create binary readmission target
        if 'readmitted' in df.columns:
            # Handle different readmission indicators
            if df['readmitted'].dtype == 'object':
                # If it's categorical (e.g., '<30', '>30', 'NO')
                df['readmitted'] = (df['readmitted'] != 'NO').astype(int)
            else:
                df['readmitted'] = (df['readmitted'] > 0).astype(int)
        else:
            df['readmitted'] = 0  # Default no readmission
        
        # Fill numeric columns with mean
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col].fillna(df[col].mean(), inplace=True)
        
        return df
    
    def create_sequences(self, df: pd.DataFrame, sequence_length: int = 6):
        """Create time series sequences."""
        builder = PatientTimeSeriesBuilder(sequence_length=sequence_length)
        X, y, patient_ids = builder.build_sequences(df)
        self.scalers = builder.scalers
        return X, y, patient_ids
    
    def get_dataloaders(self, batch_size: int = 32, sequence_length: int = 6, 
                       test_size: float = 0.2, val_size: float = 0.1):
        """
        Prepare train/val/test dataloaders.
        
        Returns:
            train_loader, val_loader, test_loader
        """
        df = self.preprocess()
        X, y, patient_ids = self.create_sequences(df, sequence_length)
        
        # Filter out invalid sequences
        valid_mask = ~(np.isnan(X).any(axis=(1, 2)) | np.isnan(y))
        X, y, patient_ids = X[valid_mask], y[valid_mask], patient_ids[valid_mask]
        
        if len(X) == 0:
            raise ValueError("No valid sequences created. Check data preprocessing.")
        
        print(f"Created {len(X)} sequences")
        print(f"Readmission distribution: {np.bincount(y.astype(int))}")
        
        # Split data
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y.astype(int)
        )
        
        train_size = 1 - (val_size / (1 - test_size))
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, train_size=train_size, random_state=42, stratify=y_temp.astype(int)
        )
        
        # Create datasets
        train_dataset = TimeSeriesPatientDataset(X_train, y_train, include_positional_encoding=True)
        val_dataset = TimeSeriesPatientDataset(X_val, y_val, include_positional_encoding=True)
        test_dataset = TimeSeriesPatientDataset(X_test, y_test, include_positional_encoding=True)
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        
        return train_loader, val_loader, test_loader
