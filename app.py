"""
Flask API for Hospital Readmission Prediction
"""
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import numpy as np
import json
from pathlib import Path
import pickle

# Try to import torch, but fall back to demo mode if it fails
try:
    import torch
    TORCH_AVAILABLE = True
except (ImportError, OSError) as e:
    TORCH_AVAILABLE = False
    print(f"Warning: PyTorch not available: {e}")
    print("Running in DEMO MODE - predictions will be simulated")

app = Flask(__name__, template_folder='frontend/templates', static_folder='frontend/static')
CORS(app)

# Global model and config
MODEL = None
if TORCH_AVAILABLE:
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
else:
    DEVICE = 'cpu'

CONFIG = {
    'model_type': 'lstm',
    'input_size': 10,
    'sequence_length': 6,
    'threshold': 0.5,
    'demo_mode': not TORCH_AVAILABLE
}


def load_model():
    """Load trained model."""
    global MODEL
    
    if not TORCH_AVAILABLE:
        print("Demo mode: Using simulated model")
        return True
    
    model_path = Path("models/best_model.pt")
    if not model_path.exists():
        print(f"Model not found at {model_path}")
        return False
    
    try:
        from model import get_model
        MODEL = get_model(CONFIG['model_type'], input_size=CONFIG['input_size'], 
                         hidden_size=128, num_layers=2)
        MODEL.load_state_dict(torch.load(model_path, map_location=DEVICE))
        MODEL.to(DEVICE)
        MODEL.eval()
        print("Model loaded successfully")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


@app.route('/')
def index():
    """Serve main page."""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Make prediction from patient data.
    
    Expected JSON:
    {
        "time_in_hospital": <int>,
        "num_lab_procedures": <int>,
        "num_procedures": <int>,
        "num_medications": <int>,
        "number_diagnoses": <int>,
        "number_inpatient": <int>,
        "number_outpatient": <int>,
        "number_emergency": <int>
    }
    """
    try:
        data = request.json
        
        # Use simulated prediction in demo mode
        if CONFIG['demo_mode']:
            # Simulate based on input features
            time_in_hospital = float(data.get('time_in_hospital', 0))
            num_medications = float(data.get('num_medications', 0))
            number_diagnoses = float(data.get('number_diagnoses', 0))
            
            # Simulate: higher values -> higher risk
            risk_score = (time_in_hospital * 0.1 + num_medications * 0.02 + number_diagnoses * 0.05)
            prob = min(1.0, 0.2 + (risk_score * 0.01))  # Scale to 0.2-1.0 range
            prob = np.random.normal(prob, 0.1)  # Add some variation
            prob = np.clip(prob, 0.0, 1.0)
        else:
            if MODEL is None:
                return jsonify({'error': 'Model not loaded'}), 500
            
            # Create feature array (single encounter, needs to be in sequence length)
            features = np.array([[
                float(data.get('time_in_hospital', 0)),
                float(data.get('num_lab_procedures', 0)),
                float(data.get('num_procedures', 0)),
                float(data.get('num_medications', 0)),
                float(data.get('number_diagnoses', 0)),
                float(data.get('number_inpatient', 0)),
                float(data.get('number_outpatient', 0)),
                float(data.get('number_emergency', 0)),
                0.5,  # placeholder for other features if needed
                1.0   # position encoding
            ]])
            
            # Replicate sequence for temporal context
            X = np.tile(features, (1, CONFIG['sequence_length'], 1)).astype(np.float32)
            
            # Predict
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X).to(DEVICE)
                logits = MODEL(X_tensor)
                prob = torch.sigmoid(logits).cpu().item()
        
        prediction = int(prob > CONFIG['threshold'])
        
        return jsonify({
            'probability': float(prob),
            'prediction': prediction,
            'risk_level': 'High' if prob > 0.7 else ('Medium' if prob > 0.4 else 'Low'),
            'confidence': float(max(prob, 1-prob)),
            'demo_mode': CONFIG['demo_mode']
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """
    Batch predict from CSV data.
    """
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        # Load data
        import pandas as pd
        df = pd.read_csv(file)
        
        if CONFIG['demo_mode']:
            # Simulate batch predictions
            predictions = []
            for idx, row in df.iterrows():
                time_in_hospital = float(row.get('time_in_hospital', 0))
                num_medications = float(row.get('num_medications', 0))
                number_diagnoses = float(row.get('number_diagnoses', 0))
                
                risk_score = (time_in_hospital * 0.1 + num_medications * 0.02 + number_diagnoses * 0.05)
                prob = min(1.0, 0.2 + (risk_score * 0.01))
                prob = np.random.normal(prob, 0.1)
                prob = np.clip(prob, 0.0, 1.0)
                
                predictions.append({
                    'patient_id': str(idx),
                    'probability': float(prob),
                    'prediction': int(prob > CONFIG['threshold']),
                    'risk_level': 'High' if prob > 0.7 else ('Medium' if prob > 0.4 else 'Low')
                })
            
            return jsonify({
                'predictions': predictions,
                'total_samples': len(predictions),
                'high_risk_count': sum(1 for p in predictions if p['risk_level'] == 'High'),
                'medium_risk_count': sum(1 for p in predictions if p['risk_level'] == 'Medium'),
                'low_risk_count': sum(1 for p in predictions if p['risk_level'] == 'Low'),
                'demo_mode': True
            })
        else:
            if MODEL is None:
                return jsonify({'error': 'Model not loaded'}), 500
            
            # Preprocess
            from data_loader import DiabedicDataLoader
            loader = DiabedicDataLoader.__new__(DiabedicDataLoader)
            loader.df = df
            preprocessed = loader.preprocess()
            
            # Create sequences
            X, y, patient_ids = loader.create_sequences(preprocessed)
            
            # Make predictions
            predictions = []
            with torch.no_grad():
                for i in range(len(X)):
                    X_tensor = torch.FloatTensor(X[i:i+1]).to(DEVICE)
                    logits = MODEL(X_tensor)
                    prob = torch.sigmoid(logits).cpu().item()
                    predictions.append({
                        'patient_id': str(patient_ids[i]),
                        'probability': float(prob),
                        'prediction': int(prob > CONFIG['threshold']),
                        'risk_level': 'High' if prob > 0.7 else ('Medium' if prob > 0.4 else 'Low')
                    })
            
            return jsonify({
                'predictions': predictions,
                'total_samples': len(predictions),
                'high_risk_count': sum(1 for p in predictions if p['risk_level'] == 'High'),
                'medium_risk_count': sum(1 for p in predictions if p['risk_level'] == 'Medium'),
                'low_risk_count': sum(1 for p in predictions if p['risk_level'] == 'Low')
            })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model information."""
    if CONFIG['demo_mode']:
        return jsonify({
            'model_type': 'LSTM (Demo Mode)',
            'parameters': 0,
            'device': 'cpu',
            'threshold': CONFIG['threshold'],
            'sequence_length': CONFIG['sequence_length'],
            'mode': 'DEMO - Using simulated predictions',
            'message': 'To use real predictions, install PyTorch correctly'
        })
    
    if MODEL is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_type': CONFIG['model_type'],
        'parameters': sum(p.numel() for p in MODEL.parameters()),
        'device': str(DEVICE),
        'threshold': CONFIG['threshold'],
        'sequence_length': CONFIG['sequence_length']
    })


@app.route('/api/training-history', methods=['GET'])
def get_training_history():
    """Get training history if available."""
    history_file = Path("models/training_history.json")
    
    if history_file.exists():
        with open(history_file) as f:
            history = json.load(f)
        return jsonify(history)
    else:
        return jsonify({'error': 'Training history not found'}), 404


if __name__ == '__main__':
    print("Loading model...")
    if load_model():
        print("Starting Flask app...")
        app.run(debug=False, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Make sure to train it first using train.py")
