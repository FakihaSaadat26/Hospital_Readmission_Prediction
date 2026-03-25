# 🚀 Quick Start Guide

## System Overview

CardioSentinel is a complete hospital readmission prediction system with:
- ✅ **Backend**: LSTM/Transformer neural networks with PyTorch
- ✅ **Data Pipeline**: Temporal sequence processing from encounter history  
- ✅ **Training**: Full training pipeline with early stopping
- ✅ **API**: Flask REST API for predictions
- ✅ **Frontend**: Modern interactive web interface

## Installation (5 minutes)

### Step 1: Install Python Packages
```bash
pip install -r requirements.txt
```

### Step 2: Create Directories
```bash
python setup.py
```

## Train Model (10-30 minutes)

```bash
python train.py
```

This will:
- Load `diabetic_data.csv`
- Preprocess data and create temporal sequences
- Train LSTM model with validation monitoring
- Save best model to `models/best_model.pt`
- Generate training curves

**Configuration** (edit `train.py` before running):
- Line 186: `MODEL_TYPE` - Choose 'lstm', 'transformer', or 'hybrid'
- Line 187: `BATCH_SIZE` - Batch size (default: 32)
- Line 188: `EPOCHS` - Max epochs (default: 50)

## Run Web Server (Immediate)

```bash
python app.py
```

Then open: **http://localhost:5000**

## Use the System

### Single Prediction
1. Go to "Single Prediction" tab
2. Fill in patient clinical data
3. Click "Predict Readmission Risk"
4. View probability and risk level

### Batch Analysis
1. Go to "Batch Analysis" tab
2. Upload CSV file with patient data
3. View risk distribution and top high-risk patients

### Model Insights
- Check model configuration
- View training history curves
- Understand architecture

## File Overview

| File | Purpose |
|------|---------|
| `data_loader.py` | Load, preprocess, and split data |
| `model.py` | Neural network architectures |
| `train.py` | Training pipeline |
| `timeseries_processor.py` | Create temporal sequences |
| `app.py` | Flask web server |
| `config.py` | Configuration settings |
| `examples.py` | Usage examples |

## API Endpoints

### Single Prediction
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "time_in_hospital": 5,
    "num_lab_procedures": 40,
    "num_procedures": 1,
    "num_medications": 16,
    "number_diagnoses": 3,
    "number_inpatient": 0,
    "number_outpatient": 0,
    "number_emergency": 0
  }'
```

### Batch Prediction
```bash
curl -X POST http://localhost:5000/api/batch-predict \
  -F "file=@diabetic_data.csv"
```

## Troubleshooting

### "Model not found" Error
Train the model first:
```bash
python train.py
```

### "CUDA out of memory" Error
Reduce batch size in `train.py`:
```python
BATCH_SIZE = 16  # Reduce from 32
```

### Port Already in Use
Change port in `app.py`:
```python
app.run(debug=False, host='0.0.0.0', port=5001)
```

### "Connection Refused" on API Call
Make sure Flask server is running:
```bash
python app.py
```

## Example Python Usage

```python
# Single prediction
from data_loader import DiabedicDataLoader
from model import get_model
import torch

# Load data
loader = DiabedicDataLoader('diabetic_data.csv')
train_loader, val_loader, test_loader = loader.get_dataloaders()

# Create model
model = get_model('lstm', input_size=10, hidden_size=128, num_layers=2)

# Load trained weights
model.load_state_dict(torch.load('models/best_model.pt'))
model.eval()

# Make prediction
with torch.no_grad():
    sample, label = next(iter(test_loader))
    output = model(sample)
    probability = torch.sigmoid(output).mean().item()
    print(f"Readmission probability: {probability:.2%}")
```

## Performance

Expected performance when fully trained:
- **AUC-ROC**: ~0.70-0.75 (depends on data)
- **Accuracy**: ~65-70%
- **Training Time**: 5-20 minutes (CPU)
- **Inference Time**: <10ms per patient

## Next Steps

1. **Explore Data**: Check `diabetic_data.csv` structure
2. **Train Models**: Compare different architectures in `train.py`
3. **Tune Hyperparameters**: Edit `config.py`
4. **Deploy**: Use `app.py` with production server (e.g., Gunicorn)
5. **Monitor**: Track predictions and model performance

## Support

- **Documentation**: See [README.md](README.md)
- **Examples**: Run `python examples.py`
- **Config**: Edit `config.py` for settings
- **Issues**: Check troubleshooting section above

---

**Ready to get started?** Run:
```bash
python setup.py
python train.py
python app.py
```

Then open: http://localhost:5000 🎉
