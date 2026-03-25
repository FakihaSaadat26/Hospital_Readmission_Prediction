# 🏥 CardioSentinel - Hospital Readmission Prediction System

A comprehensive AI-powered system that predicts 30-day hospital readmission risk using deep learning on temporal patient data. Built with advanced neural networks (LSTM, Transformer) and includes a modern web-based frontend for easy access.

## 🌟 Features

- **Advanced Neural Networks**: LSTM and Transformer models with attention mechanisms
- **Temporal Analysis**: Processes patient encounter history as time-series data
- **Single & Batch Predictions**: Predict individual patients or analyze entire datasets
- **Interactive Dashboard**: Modern web interface with real-time predictions
- **Training Visualization**: Monitor model performance during training
- **Risk Stratification**: Classifies patients into High, Medium, and Low risk categories
- **REST API**: Easy integration with existing healthcare systems

## 📊 Project Structure

```
Hospital_Readmission_Prediction/
├── data_loader.py           # Data loading & preprocessing
├── model.py                 # Neural network architectures (LSTM, Transformer, Hybrid)
├── train.py                 # Training pipeline with early stopping
├── timeseries_processor.py  # Time-series sequence creation
├── app.py                   # Flask API server
├── diabetic_data.csv        # Dataset
├── models/                  # Trained model weights
├── frontend/
│   ├── templates/
│   │   └── index.html       # Web interface
│   └── static/
│       ├── style.css        # Styling
│       └── script.js        # Client-side logic
└── requirements.txt         # Python dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to project directory
cd Hospital_Readmission_Prediction

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

This will:
- Load and preprocess the diabetic dataset
- Create temporal sequences from patient encounters
- Train the LSTM model with early stopping
- Save the best model to `models/best_model.pt`
- Generate training history and loss curves

**Configuration Options** (in `train.py`):
- `MODEL_TYPE`: 'lstm', 'transformer', or 'hybrid'
- `BATCH_SIZE`: Training batch size (default: 32)
- `EPOCHS`: Maximum epochs (default: 50)
- `SEQUENCE_LENGTH`: Past encounters to consider (default: 6)

### 3. Run the Web Server

```bash
python app.py
```

Server runs on `http://localhost:5000`

### 4. Access the Web Interface

Open your browser and navigate to **http://localhost:5000**

## 💡 Usage

### Single Patient Prediction
1. Go to "Single Prediction" tab
2. Enter patient clinical data:
   - Time in hospital
   - Number of lab procedures
   - Number of medications
   - Past medical encounters
3. Click "Predict Readmission Risk"
4. View readmission probability and risk level

### Batch Analysis
1. Open the "Batch Analysis" tab
2. Upload a CSV file with patient data (columns must match training features)
3. View statistics, risk distribution, and top high-risk patients

### Model Insights
- View model configuration and parameters
- Check training history curves
- Understand model architecture

## 📈 Model Architecture

### LSTM Model (Default)
```
Input → Bidirectional LSTM (2 layers, 128 hidden units)
      → Self-Attention (4 heads)
      → Fully Connected Layers
      → Sigmoid → Output Probability
```

### Transformer Model
```
Input → Linear Projection
     → Transformer Encoder (2 layers, 4 attention heads)
     → Fully Connected Layers
     → Sigmoid → Output Probability
```

### Hybrid Model
```
Temporal (LSTM) ─┐
                 ├→ Concatenate → FC Layers → Output
Static Features ─┘
```

## 📊 Dataset

The system expects a CSV with the following columns:
- `patient_nbr`: Patient ID
- `encounter_id`: Encounter identifier
- `encounter_date`: Date of encounter
- `time_in_hospital`: Length of stay (days)
- `num_lab_procedures`: Number of lab tests
- `num_procedures`: Number of procedures
- `num_medications`: Number of distinct medications
- `number_diagnoses`: Number of diagnoses
- `number_inpatient`: Prior inpatient visits
- `number_outpatient`: Prior outpatient visits
- `number_emergency`: Prior emergency visits
- `readmitted`: Target variable (0/1 or 'NO'/>30'/<30')

## 🔌 API Endpoints

### POST `/api/predict`
Single prediction from patient data
```json
{
  "time_in_hospital": 5,
  "num_lab_procedures": 40,
  "num_procedures": 1,
  "num_medications": 16,
  "number_diagnoses": 3,
  "number_inpatient": 0,
  "number_outpatient": 0,
  "number_emergency": 0
}
```

**Response**:
```json
{
  "probability": 0.35,
  "prediction": 0,
  "risk_level": "Low",
  "confidence": 0.65
}
```

### POST `/api/batch-predict`
Batch predictions from CSV file (multipart form data with 'file' parameter)

**Response**:
```json
{
  "predictions": [...],
  "total_samples": 100,
  "high_risk_count": 20,
  "medium_risk_count": 35,
  "low_risk_count": 45
}
```

### GET `/api/model-info`
Model configuration and statistics

### GET `/api/training-history`
Training history and metrics

## 📚 Key Components

### Data Loader (`data_loader.py`)
- Loads diabetic patient dataset
- Handles missing values and data cleaning
- Creates temporal sequences
- Splits data into train/val/test sets
- Normalizes features with StandardScaler

### Models (`model.py`)
- **LSTMReadmissionPredictor**: Bidirectional LSTM with attention
- **TransformerReadmissionPredictor**: Pure transformer architecture
- **HybridReadmissionPredictor**: Combines temporal + static features
- Factory function `get_model()` for easy model selection

### Training (`train.py`)
- Full training loop with early stopping
- Automatic best model saving
- Training history visualization
- Comprehensive evaluation metrics

### Frontend
- Responsive modern UI with Tailwind-inspired design
- Real-time visualizations with Chart.js
- Drag-and-drop file upload
- Risk level color coding
- Mobile-friendly interface

## 🎯 Performance Metrics

The model is evaluated using:
- **AUC-ROC**: Area under receiver operating characteristic curve
- **Accuracy**: Proportion of correct predictions
- **Precision**: True positives / (true positives + false positives)
- **Recall**: True positives / (true positives + false negatives)
- **F1-Score**: Harmonic mean of precision and recall

## 🔧 Configuration

Edit these variables in respective files:

**`train.py`**:
- `MODEL_TYPE`: Model architecture choice
- `SEQUENCE_LENGTH`: Number of past encounters
- `LEARNING_RATE`: Optimizer learning rate

**`app.py`**:
- `CONFIG['threshold']`: Decision threshold (default: 0.5)
- `CONFIG['sequence_length']`: Inference sequence length

## 📦 Dependencies

- **PyTorch**: Deep learning framework
- **Pandas**: Data manipulation
- **NumPy**: Numerical operations
- **Scikit-learn**: Preprocessing and metrics
- **Flask**: Web server
- **Chart.js**: Frontend visualizations

## 🚨 Troubleshooting

### Model not loading
```
Error: Model not found at models/best_model.pt
```
**Solution**: Train the model first using `python train.py`

### CUDA out of memory
```
Error: RuntimeError: CUDA out of memory
```
**Solution**: 
- Reduce `BATCH_SIZE` in `train.py`
- Set `DEVICE` to CPU in model loading

### API connection refused
```
Error: Failed to connect to http://localhost:5000
```
**Solution**: Ensure Flask app is running with `python app.py`

## 🔐 Important Notes

- **Clinical Use**: This model is for research/demonstration only and should not be used for actual clinical decisions
- **Data Privacy**: Ensure all patient data is properly anonymized and HIPAA-compliant
- **Model Validation**: Always validate predictions with clinical experts
- **Regular Retraining**: Update model with new data periodically

## 📝 Example Workflow

```python
from data_loader import DiabedicDataLoader
from model import get_model
from train import Trainer

# Load data
loader = DiabedicDataLoader('diabetic_data.csv')
train_loader, val_loader, test_loader = loader.get_dataloaders()

# Create model
model = get_model('lstm', input_size=10, hidden_size=128, num_layers=2)

# Train
trainer = Trainer(model)
history = trainer.train(train_loader, val_loader, epochs=50)

# Evaluate
preds, labels = trainer.predict(test_loader)
print(f"AUC: {trainer.calculate_auc(labels, preds):.4f}")
```

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Additional model architectures
- Handling imbalanced datasets
- Cross-validation implementation
- Hyperparameter optimization
- Clinical feature engineering

## 📄 License

This project is provided as-is for educational and research purposes.

## 📧 Support

For issues or questions, please refer to the troubleshooting section or check the template code comments.