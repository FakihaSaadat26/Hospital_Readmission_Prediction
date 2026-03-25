"""
Neural Network Models for Hospital Readmission Prediction
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class LSTMReadmissionPredictor(nn.Module):
    """LSTM-based model for readmission prediction."""
    
    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2, 
                 dropout: float = 0.3, output_size: int = 1):
        """
        Args:
            input_size: Number of input features (including positional encoding)
            hidden_size: LSTM hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            output_size: Output dimension (1 for binary classification)
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Attention layer
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Classification head
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch_size, seq_len, input_size)
            
        Returns:
            logits: (batch_size, 1)
        """
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: (batch, seq_len, hidden*2)
        
        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Global average pooling
        pooled = torch.mean(attn_out, dim=1)  # (batch, hidden*2)
        
        # Classification
        logits = self.fc(pooled)
        
        return logits


class TransformerReadmissionPredictor(nn.Module):
    """Transformer-based model for readmission prediction."""
    
    def __init__(self, input_size: int, hidden_size: int = 128, num_heads: int = 4,
                 num_layers: int = 2, dropout: float = 0.3, output_size: int = 1):
        """
        Args:
            input_size: Number of input features
            hidden_size: Transformer hidden dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
            output_size: Output dimension
        """
        super().__init__()
        
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation='relu'
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers
        )
        
        # Classification head
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (batch_size, seq_len, input_size)
            
        Returns:
            logits: (batch_size, 1)
        """
        # Project input
        x = self.input_projection(x)  # (batch, seq_len, hidden)
        
        # Transformer
        transformer_out = self.transformer(x)  # (batch, seq_len, hidden)
        
        # Global average pooling over sequence
        pooled = torch.mean(transformer_out, dim=1)  # (batch, hidden)
        
        # Classification
        logits = self.fc(pooled)
        
        return logits


class HybridReadmissionPredictor(nn.Module):
    """Hybrid model combining temporal sequences + static features."""
    
    def __init__(self, temporal_input_size: int, static_input_size: int = 0,
                 hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.3):
        """
        Args:
            temporal_input_size: Features in time sequence
            static_input_size: Static patient features (demographics, etc)
            hidden_size: Hidden dimension
            num_layers: Number of layers in temporal encoder
            dropout: Dropout rate
        """
        super().__init__()
        
        # Temporal encoder (LSTM)
        self.temporal_encoder = nn.LSTM(
            input_size=temporal_input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        
        # Static feature processor
        if static_input_size > 0:
            self.static_processor = nn.Sequential(
                nn.Linear(static_input_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        else:
            self.static_processor = None
        
        # Fusion and classification
        fusion_input_size = hidden_size * 2 + (hidden_size if static_input_size > 0 else 0)
        
        self.classifier = nn.Sequential(
            nn.Linear(fusion_input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, temporal: torch.Tensor, static: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            temporal: (batch_size, seq_len, temporal_input_size)
            static: (batch_size, static_input_size) or None
            
        Returns:
            logits: (batch_size, 1)
        """
        # Encode temporal
        lstm_out, (h_n, c_n) = self.temporal_encoder(temporal)
        temporal_repr = torch.mean(lstm_out, dim=1)  # Global average pooling
        
        # Process static if provided
        if static is not None and self.static_processor is not None:
            static_repr = self.static_processor(static)
            combined = torch.cat([temporal_repr, static_repr], dim=1)
        else:
            combined = temporal_repr
        
        # Classify
        logits = self.classifier(combined)
        
        return logits


def get_model(model_type: str, input_size: int, **kwargs) -> nn.Module:
    """
    Factory function to create model.
    
    Args:
        model_type: 'lstm', 'transformer', or 'hybrid'
        input_size: Input feature dimension
        **kwargs: Additional arguments for model
        
    Returns:
        Initialized model
    """
    if model_type.lower() == 'lstm':
        return LSTMReadmissionPredictor(input_size=input_size, **kwargs)
    elif model_type.lower() == 'transformer':
        return TransformerReadmissionPredictor(input_size=input_size, **kwargs)
    elif model_type.lower() == 'hybrid':
        return HybridReadmissionPredictor(temporal_input_size=input_size, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
