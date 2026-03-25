"""
Example Usage of Hospital Readmission Prediction System
Demonstrates how to use the system in different ways
"""

# ============================================================================
# EXAMPLE 1: Training a Model from Scratch
# ============================================================================

def example_train_model():
    """Train a new model."""
    from data_loader import DiabedicDataLoader
    from model import get_model
    from train import Trainer
    import torch
    
    print("=" * 60)
    print("EXAMPLE 1: Training a Model")
    print("=" * 60)
    
    # Load data
    print("\n1. Loading data...")
    loader = DiabedicDataLoader('diabetic_data.csv')
    train_loader, val_loader, test_loader = loader.get_dataloaders(
        batch_size=32,
        sequence_length=6
    )
    
    # Get input size from first batch
    sample_X, _ = next(iter(train_loader))
    input_size = sample_X.shape[2]
    
    # Create model
    print("\n2. Creating LSTM model...")
    model = get_model('lstm', input_size=input_size, hidden_size=128, num_layers=2)
    print(f"   Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    print("\n3. Training model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainer = Trainer(model, device=device, learning_rate=1e-3)
    history = trainer.train(train_loader, val_loader, epochs=50, patience=10)
    
    # Evaluate
    print("\n4. Evaluating on test set...")
    from sklearn.metrics import roc_auc_score, classification_report
    test_preds, test_labels = trainer.predict(test_loader)
    auc = roc_auc_score(test_labels, test_preds)
    print(f"   Test AUC: {auc:.4f}")
    
    # Save model
    trainer.save_model("models/my_model.pt")
    print("\n✓ Model training complete!")


# ============================================================================
# EXAMPLE 2: Making Single Predictions
# ============================================================================

def example_single_prediction():
    """Make a single prediction via API."""
    import requests
    import json
    
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Single Patient Prediction via API")
    print("=" * 60)
    
    # Patient data
    patient_data = {
        'time_in_hospital': 5,
        'num_lab_procedures': 40,
        'num_procedures': 1,
        'num_medications': 16,
        'number_diagnoses': 3,
        'number_inpatient': 0,
        'number_outpatient': 0,
        'number_emergency': 0
    }
    
    print("\nPatient Data:")
    for key, value in patient_data.items():
        print(f"  {key}: {value}")
    
    # Make request
    print("\nMaking prediction...")
    try:
        response = requests.post(
            'http://localhost:5000/api/predict',
            json=patient_data
        )
        result = response.json()
        
        print("\nPrediction Result:")
        print(f"  Readmission Probability: {result['probability']*100:.1f}%")
        print(f"  Risk Level: {result['risk_level']}")
        print(f"  Confidence: {result['confidence']*100:.1f}%")
        
    except Exception as e:
        print(f"  Error: {e}")
        print("  Make sure Flask server is running: python app.py")


# ============================================================================
# EXAMPLE 3: Batch Prediction from CSV
# ============================================================================

def example_batch_prediction():
    """Perform batch prediction from CSV."""
    import requests
    
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Batch Prediction from CSV")
    print("=" * 60)
    
    csv_file_path = 'diabetic_data.csv'
    
    print(f"\nLoading file: {csv_file_path}")
    print("Sending to server for batch prediction...")
    
    try:
        with open(csv_file_path, 'rb') as f:
            files = {'file': f}
            response = requests.post(
                'http://localhost:5000/api/batch-predict',
                files=files
            )
        
        result = response.json()
        
        print("\nBatch Results:")
        print(f"  Total Patients: {result['total_samples']}")
        print(f"  High Risk: {result['high_risk_count']} ({result['high_risk_count']/result['total_samples']*100:.1f}%)")
        print(f"  Medium Risk: {result['medium_risk_count']} ({result['medium_risk_count']/result['total_samples']*100:.1f}%)")
        print(f"  Low Risk: {result['low_risk_count']} ({result['low_risk_count']/result['total_samples']*100:.1f}%)")
        
        print("\nTop 10 High-Risk Patients:")
        for i, pred in enumerate(result['predictions'][:10], 1):
            print(f"  {i}. Patient {pred['patient_id']}: {pred['probability']*100:.1f}% ({pred['risk_level']})")
        
    except Exception as e:
        print(f"  Error: {e}")
        print("  Make sure Flask server is running: python app.py")


# ============================================================================
# EXAMPLE 4: Programmatic Prediction
# ============================================================================

def example_programmatic_prediction():
    """Predict without API - directly in Python."""
    import torch
    import numpy as np
    from model import get_model
    
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Programmatic Prediction (Direct Python)")
    print("=" * 60)
    
    # Load model
    print("\n1. Loading model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = get_model('lstm', input_size=10, hidden_size=128, num_layers=2)
    
    try:
        model.load_state_dict(torch.load('models/best_model.pt', map_location=device))
        model.to(device)
        model.eval()
        print("   ✓ Model loaded successfully")
    except:
        print("   ✗ Model not found. Train first with: python train.py")
        return
    
    # Create dummy patient sequence
    print("\n2. Creating patient data...")
    # Shape: (batch_size, sequence_length, features)
    # For example: (1, 6, 10) - 1 patient, 6 past encounters, 10 features
    dummy_data = np.random.randn(1, 6, 10).astype(np.float32)
    
    # Make prediction
    print("\n3. Making prediction...")
    with torch.no_grad():
        X = torch.FloatTensor(dummy_data).to(device)
        logits = model(X)
        probability = torch.sigmoid(logits).cpu().item()
    
    risk_level = 'High' if probability > 0.7 else ('Medium' if probability > 0.4 else 'Low')
    
    print(f"\n   Readmission Probability: {probability*100:.1f}%")
    print(f"   Risk Level: {risk_level}")


# ============================================================================
# EXAMPLE 5: Comparing Different Models
# ============================================================================

def example_compare_models():
    """Train and compare different model architectures."""
    from data_loader import DiabedicDataLoader
    from model import get_model
    from train import Trainer
    import torch
    
    print("\n" + "=" * 60)
    print("EXAMPLE 5: Comparing Model Architectures")
    print("=" * 60)
    
    # Load data once
    print("\n1. Loading data...")
    loader = DiabedicDataLoader('diabetic_data.csv')
    train_loader, val_loader, test_loader = loader.get_dataloaders(batch_size=32)
    
    sample_X, _ = next(iter(train_loader))
    input_size = sample_X.shape[2]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test different models
    models_to_test = ['lstm', 'transformer', 'hybrid']
    results = {}
    
    for model_type in models_to_test:
        print(f"\n2. Training {model_type.upper()} model...")
        
        model = get_model(model_type, input_size=input_size, hidden_size=128, num_layers=2)
        trainer = Trainer(model, device=device)
        
        # Train for just 5 epochs for comparison
        history = trainer.train(train_loader, val_loader, epochs=5, patience=5)
        
        # Evaluate
        from sklearn.metrics import roc_auc_score
        preds, labels = trainer.predict(test_loader)
        auc = roc_auc_score(labels, preds)
        
        results[model_type] = auc
        print(f"   Test AUC: {auc:.4f}")
    
    print("\n3. Summary:")
    best_model = max(results, key=results.get)
    for model_type, auc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        marker = "⭐" if model_type == best_model else "  "
        print(f"   {marker} {model_type.upper()}: {auc:.4f}")


# ============================================================================
# EXAMPLE 6: Using Custom Data
# ============================================================================

def example_custom_data():
    """Load and train on custom CSV data."""
    import pandas as pd
    from data_loader import DiabedicDataLoader
    import numpy as np
    
    print("\n" + "=" * 60)
    print("EXAMPLE 6: Using Custom Data")
    print("=" * 60)
    
    # Create dummy custom dataset
    print("\n1. Creating custom dataset...")
    custom_data = {
        'patient_nbr': list(range(1, 101)),
        'encounter_id': list(range(1, 101)),
        'encounter_date': pd.date_range('2020-01-01', periods=100),
        'time_in_hospital': np.random.randint(1, 15, 100),
        'num_lab_procedures': np.random.randint(0, 100, 100),
        'num_procedures': np.random.randint(0, 10, 100),
        'num_medications': np.random.randint(5, 50, 100),
        'number_diagnoses': np.random.randint(1, 10, 100),
        'number_inpatient': np.random.randint(0, 5, 100),
        'number_outpatient': np.random.randint(0, 5, 100),
        'number_emergency': np.random.randint(0, 3, 100),
        'readmitted': np.random.randint(0, 2, 100),
    }
    
    df = pd.DataFrame(custom_data)
    df.to_csv('custom_data.csv', index=False)
    print("   ✓ Custom data saved to custom_data.csv")
    
    # Load with data loader
    print("\n2. Loading custom data...")
    loader = DiabedicDataLoader('custom_data.csv')
    train_loader, val_loader, test_loader = loader.get_dataloaders(batch_size=16)
    
    print(f"   ✓ Data loaded successfully")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    import sys
    
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║  CardioSentinel - Hospital Readmission Prediction System   ║
    ║                    Example Usage Guide                      ║
    ╚════════════════════════════════════════════════════════════╝
    
    Choose an example to run:
    1. Train Model from Scratch
    2. Single Prediction via API
    3. Batch Prediction from CSV
    4. Programmatic Prediction
    5. Compare Model Architectures
    6. Using Custom Data
    
    Note: Some examples require Flask server running (python app.py)
    """)
    
    try:
        choice = input("Enter choice (1-6): ").strip()
        
        if choice == '1':
            example_train_model()
        elif choice == '2':
            example_single_prediction()
        elif choice == '3':
            example_batch_prediction()
        elif choice == '4':
            example_programmatic_prediction()
        elif choice == '5':
            example_compare_models()
        elif choice == '6':
            example_custom_data()
        else:
            print("Invalid choice")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
