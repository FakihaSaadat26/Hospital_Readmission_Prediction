"""
Training script for Hospital Readmission Prediction models
"""
import torch
import torch.nn as nn
from torch.optim import Adam
import numpy as np
from tqdm import tqdm
import json
from pathlib import Path
from typing import Tuple, Dict
import matplotlib.pyplot as plt

from data_loader import DiabedicDataLoader
from model import get_model


class Trainer:
    """Handles model training and evaluation."""
    
    def __init__(self, model: nn.Module, device: torch.device = None, 
                 learning_rate: float = 1e-3, weight_decay: float = 1e-5):
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.criterion = nn.BCEWithLogitsLoss()  # Binary classification
        
        self.train_losses = []
        self.val_losses = []
        self.val_aucs = []
        
    def train_epoch(self, train_loader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for X, y in tqdm(train_loader, desc="Training"):
            X = X.to(self.device)
            y = y.to(self.device).unsqueeze(1)
            
            # Forward
            logits = self.model(X)
            loss = self.criterion(logits, y)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def evaluate(self, val_loader) -> Tuple[float, float]:
        """Evaluate on validation set. Returns loss and AUC."""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X, y in tqdm(val_loader, desc="Evaluating"):
                X = X.to(self.device)
                y = y.to(self.device).unsqueeze(1)
                
                logits = self.model(X)
                loss = self.criterion(logits, y)
                total_loss += loss.item()
                
                # Store predictions
                preds = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(preds)
                all_labels.append(y.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(val_loader)
        all_preds = np.concatenate(all_preds, axis=0).flatten()
        all_labels = np.concatenate(all_labels, axis=0).flatten()
        
        auc = self.calculate_auc(all_labels, all_preds)
        
        self.val_losses.append(avg_loss)
        self.val_aucs.append(auc)
        
        return avg_loss, auc
    
    @staticmethod
    def calculate_auc(y_true, y_pred):
        """Calculate AUC-ROC score."""
        from sklearn.metrics import roc_auc_score
        try:
            return roc_auc_score(y_true, y_pred)
        except:
            return 0.0
    
    def train(self, train_loader, val_loader, epochs: int = 50, patience: int = 10) -> Dict:
        """
        Full training loop with early stopping.
        
        Returns:
            Dictionary with training history
        """
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Train
            train_loss = self.train_epoch(train_loader)
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss, val_auc = self.evaluate(val_loader)
            print(f"Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                self.save_model(f"models/best_model.pt")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping after {epoch+1} epochs")
                    break
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_aucs': self.val_aucs
        }
    
    def predict(self, test_loader) -> Tuple[np.ndarray, np.ndarray]:
        """Make predictions on test set."""
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X, y in test_loader:
                X = X.to(self.device)
                logits = self.model(X)
                preds = torch.sigmoid(logits).cpu().numpy()
                all_preds.append(preds)
                all_labels.append(y.numpy())
        
        all_preds = np.concatenate(all_preds, axis=0).flatten()
        all_labels = np.concatenate(all_labels, axis=0).flatten()
        
        return all_preds, all_labels
    
    def save_model(self, path: str):
        """Save model weights."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model weights."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Model loaded from {path}")


def main():
    """Main training script."""
    # Configuration
    MODEL_TYPE = 'lstm'  # 'lstm', 'transformer', 'hybrid'
    DATA_PATH = 'diabetic_data.csv'
    BATCH_SIZE = 32
    EPOCHS = 50
    SEQUENCE_LENGTH = 6
    
    # Data loading
    print("Loading data...")
    loader = DiabedicDataLoader(DATA_PATH)
    train_loader, val_loader, test_loader = loader.get_dataloaders(
        batch_size=BATCH_SIZE,
        sequence_length=SEQUENCE_LENGTH
    )
    
    # Get input size from first batch
    sample_X, _ = next(iter(train_loader))
    input_size = sample_X.shape[2]
    print(f"Input size: {input_size}")
    
    # Model creation
    print(f"Creating {MODEL_TYPE} model...")
    model = get_model(MODEL_TYPE, input_size=input_size, hidden_size=128, num_layers=2)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training
    trainer = Trainer(model, learning_rate=1e-3)
    history = trainer.train(train_loader, val_loader, epochs=EPOCHS, patience=10)
    
    # Evaluation
    print("\nEvaluating on test set...")
    trainer.load_model("models/best_model.pt")
    test_preds, test_labels = trainer.predict(test_loader)
    
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    test_preds_binary = (test_preds > 0.5).astype(int)
    
    print("\nTest Set Results:")
    print(f"AUC-ROC: {roc_auc_score(test_labels, test_preds):.4f}")
    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds_binary))
    print("\nConfusion Matrix:")
    print(confusion_matrix(test_labels, test_preds_binary))
    
    # Save history
    Path("models").mkdir(exist_ok=True)
    with open("models/training_history.json", "w") as f:
        json.dump(history, f)
    
    # Plot training curves
    plot_training_history(history)


def plot_training_history(history: Dict):
    """Plot training and validation curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curve
    ax1.plot(history['train_losses'], label='Train Loss')
    ax1.plot(history['val_losses'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)
    
    # AUC curve
    ax2.plot(history['val_aucs'], label='Val AUC')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('AUC')
    ax2.set_title('Validation AUC')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    Path("models").mkdir(exist_ok=True)
    plt.savefig("models/training_curves.png", dpi=100)
    print("Training curves saved to models/training_curves.png")


if __name__ == "__main__":
    main()
