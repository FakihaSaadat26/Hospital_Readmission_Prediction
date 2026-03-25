"""
Time-Series Patient History Processor
Converts encounter-level data into temporal sequences for LSTM/Transformer
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset

class PatientTimeSeriesBuilder:
    """
    Builds temporal sequences from patient encounter history.
    Groups encounters by patient_id and creates time-ordered sequences.
    """
    
    def __init__(self, sequence_length: int = 6, gap_days: int = 30):
        """
        Args:
            sequence_length: Number of past encounters to include in sequence
            gap_days: Days in future to predict readmission (target: 30 days)
        """
        self.sequence_length = sequence_length
        self.gap_days = gap_days
        self.scalers: Dict[str, StandardScaler] = {}
        
    def _select_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select time-varying clinical features."""
        temporal_features = [
            'time_in_hospital',
            'num_lab_procedures', 
            'num_procedures',
            'num_medications',
            'number_diagnoses',
            'number_inpatient',
            'number_outpatient',
            'number_emergency',
            'readmitted'  # binary: 0=no, 1=yes (within 30 days)
        ]
        return df[[col for col in temporal_features if col in df.columns]]
    
    def build_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convert patient encounters into temporal sequences.
        
        Returns:
            X: (n_samples, sequence_length, n_features) - past patient history
            y: (n_samples,) - binary readmission label (0/1)
            patient_ids: (n_samples,) - patient identifiers for tracking
        """
        # Sort by patient and encounter time
        if 'encounter_date' not in df.columns:
            df['encounter_date'] = pd.date_range(start='2020-01-01', periods=len(df))
        
        df = df.sort_values(['patient_nbr', 'encounter_date']).reset_index(drop=True)
        
        # Select time-varying features
        features_df = self._select_features(df).copy()
        
        # Extract readmission labels before normalization
        readmission_labels = features_df['readmitted'].values if 'readmitted' in features_df.columns else np.zeros(len(df))
        features_df = features_df.drop('readmitted', axis=1, errors='ignore')
        
        # Normalize features
        scaler = StandardScaler()
        features_normalized = scaler.fit_transform(features_df)
        self.scalers['temporal_features'] = scaler
        
        sequences = []
        labels = []
        patient_ids = []
        
        # Group by patient
        for patient_id, group_indices in df.groupby('patient_nbr').groups.items():
            group_indices = sorted(group_indices)
            n_encounters = len(group_indices)
            
            # Skip patients with insufficient history
            if n_encounters < 2:
                continue
            
            # Create overlapping sequences
            for i in range(self.sequence_length, n_encounters):
                # Get past sequence_length encounters
                seq_indices = group_indices[i - self.sequence_length : i]
                sequence = features_normalized[seq_indices]
                
                # Label: readmitted in future (use current and next encounter info)
                future_readmitted = readmission_labels[group_indices[min(i, n_encounters-1)]]
                
                sequences.append(sequence)
                labels.append(future_readmitted)
                patient_ids.append(patient_id)
        
        X = np.array(sequences, dtype=np.float32)  # (n_samples, seq_len, n_features)
        y = np.array(labels, dtype=np.float32)      # (n_samples,)
        patient_ids = np.array(patient_ids)
        
        return X, y, patient_ids
    
    def create_temporal_embeddings(self, X: np.ndarray) -> np.ndarray:
        """
        Add temporal position embeddings to sequences.
        Helps model learn importance of recent vs. older encounters.
        """
        n_samples, seq_len, n_features = X.shape
        
        # Positional encoding: recent encounters get higher weight
        position_encoding = np.linspace(0, 1, seq_len)
        position_encoding = position_encoding.reshape(1, seq_len, 1)
        
        # Scale features and add position info
        X_with_pos = np.concatenate([X, np.tile(position_encoding, (n_samples, 1, 1))], axis=2)
        
        return X_with_pos


class TimeSeriesPatientDataset(Dataset):
    """PyTorch Dataset for temporal patient sequences."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray, include_positional_encoding: bool = False):
        """
        Args:
            X: (n_samples, sequence_length, n_features)
            y: (n_samples,) - binary labels
            include_positional_encoding: Whether to add position embeddings
        """
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        
        if include_positional_encoding:
            builder = PatientTimeSeriesBuilder()
            X_pos = builder.create_temporal_embeddings(X)
            self.X = torch.FloatTensor(X_pos)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_patient_history_features(df: pd.DataFrame, window_size: int = 365) -> pd.DataFrame:
    """
    Create aggregated patient history features based on past encounters.
    Useful for hybrid models combining temporal + traditional features.
    
    Args:
        df: Dataframe with per-encounter records
        window_size: Days of history to consider
        
    Returns:
        DataFrame with patient-level aggregated history features
    """
    agg_features = {}
    
    for patient_id, group in df.groupby('patient_nbr'):
        group = group.sort_values('encounter_date')
        
        # Recent encounter counts
        agg_features[patient_id] = {
            'total_encounters': len(group),
            'avg_los': group['time_in_hospital'].mean(),
            'total_procedures': group['num_procedures'].sum(),
            'total_medications': group['num_medications'].sum(),
            'admission_type_mode': group['admission_type_id'].mode().values[0] if len(group['admission_type_id'].mode()) > 0 else 0,
            'readmission_rate_history': (group['readmitted'].sum() / len(group)) if 'readmitted' in group.columns else 0,
        }
    
    return pd.DataFrame(agg_features).T
