"""
Configuration for Hospital Readmission Prediction System
"""

# Training Configuration
TRAINING_CONFIG = {
    'model_type': 'lstm',              # 'lstm', 'transformer', 'hybrid'
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 1e-3,
    'weight_decay': 1e-5,
    'sequence_length': 6,
    'patience': 10,                    # Early stopping patience
}

# Model Configuration
MODEL_CONFIG = {
    'lstm': {
        'hidden_size': 128,
        'num_layers': 2,
        'dropout': 0.3,
    },
    'transformer': {
        'hidden_size': 128,
        'num_heads': 4,
        'num_layers': 2,
        'dropout': 0.3,
    },
    'hybrid': {
        'hidden_size': 128,
        'num_layers': 2,
        'dropout': 0.3,
    }
}

# Data Configuration
DATA_CONFIG = {
    'csv_path': 'diabetic_data.csv',
    'test_size': 0.2,
    'val_size': 0.1,
    'random_state': 42,
}

# API Configuration
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': False,
    'threshold': 0.5,                  # Prediction probability threshold
}

# Feature Configuration
FEATURES = [
    'time_in_hospital',
    'num_lab_procedures',
    'num_procedures',
    'num_medications',
    'number_diagnoses',
    'number_inpatient',
    'number_outpatient',
    'number_emergency',
]

TARGET = 'readmitted'
