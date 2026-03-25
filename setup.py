#!/usr/bin/env python3
"""
Quick Start Setup Script
Initializes the project and prepares for training
"""
import os
import subprocess
import sys
from pathlib import Path


def create_directories():
    """Create necessary directories."""
    dirs = ['models', 'frontend/templates', 'frontend/static', 'logs']
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created directory: {d}")


def create_config_file():
    """Create default configuration file."""
    config_content = '''"""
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
'''
    
    with open('config.py', 'w') as f:
        f.write(config_content)
    print("✓ Created config.py")


def check_dependencies():
    """Check if required packages are installed."""
    required = ['torch', 'pandas', 'sklearn', 'flask']
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("✓ All dependencies installed")
    return True


def print_welcome():
    """Print welcome message."""
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║     🏥  CardioSentinel - Hospital Readmission Prediction  ║
    ║                     Setup Complete!                        ║
    ╚════════════════════════════════════════════════════════════╝
    
    📋 Next Steps:
    
    1. Train the Model:
       python train.py
       
    2. Start the Web Server:
       python app.py
       
    3. Open Browser:
       http://localhost:5000
    
    📚 Documentation:
       See README.md for detailed instructions
       
    ⚙️  Configuration:
       Edit config.py to customize training parameters
    
    """)


def main():
    """Run setup."""
    print("🚀 CardioSentinel Setup\n")
    
    # Create directories
    print("Creating directories...")
    create_directories()
    
    # Create config
    print("\nCreating configuration...")
    create_config_file()
    
    # Check dependencies
    print("\nChecking dependencies...")
    if check_dependencies():
        print_welcome()
    else:
        print("\n⚠️  Please install missing dependencies first")
        sys.exit(1)


if __name__ == '__main__':
    main()
