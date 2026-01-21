"""
Transformer-based Time Series Forecasting
==========================================

State-of-the-art Transformer architecture for financial time series:
- Positional encoding for temporal awareness
- Multi-head self-attention for pattern capture
- Layer normalization for training stability
- Dropout regularization

Based on "Attention Is All You Need" adapted for financial forecasting.

Author: Zuraiz
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """
    Positional encoding using sine and cosine functions.
    Provides temporal position information to the transformer.
    """
    
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TimeSeriesTransformer(nn.Module):
    """
    Transformer model for financial time series prediction.
    
    Architecture:
    1. Input projection to d_model dimensions
    2. Positional encoding
    3. Transformer encoder layers
    4. Global average pooling
    5. Classification head
    
    Features:
    - Multi-head self-attention for capturing long-range dependencies
    - Layer normalization for stable training
    - Residual connections
    - Dropout regularization
    """
    
    def __init__(
        self,
        input_dim: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_classes: int = 2,
        max_seq_len: int = 100
    ):
        """
        Initialize the Transformer model.
        
        Args:
            input_dim: Number of input features
            d_model: Dimension of the model
            nhead: Number of attention heads
            num_layers: Number of transformer encoder layers
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout rate
            num_classes: Number of output classes (2 for binary)
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"Initialized TimeSeriesTransformer: input_dim={input_dim}, d_model={d_model}, "
                   f"nhead={nhead}, num_layers={num_layers}")
    
    def _init_weights(self):
        """Initialize model weights using Xavier initialization"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            src_mask: Mask for the source sequence
            src_key_padding_mask: Mask for padded positions
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Project input to d_model dimensions
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x, mask=src_mask, src_key_padding_mask=src_key_padding_mask)
        
        # Global average pooling over sequence dimension
        x = x.mean(dim=1)
        
        # Classification
        logits = self.classifier(x)
        
        return logits
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get probability predictions"""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract attention weights for interpretability.
        Note: This is a simplified version; full attention extraction
        requires hooks on the attention layers.
        """
        # This would require registering forward hooks
        # Placeholder for attention visualization
        pass


class TemporalFusionTransformer(nn.Module):
    """
    Simplified Temporal Fusion Transformer for interpretable forecasting.
    
    Key components:
    - Variable selection network
    - Static covariate encoder (if applicable)
    - Temporal self-attention
    - Gated residual connections
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_classes: int = 2
    ):
        super().__init__()
        
        # Variable selection
        self.variable_selection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Softmax(dim=-1)
        )
        
        # Feature processing
        self.feature_layer = nn.Linear(input_dim, hidden_dim)
        
        # Temporal attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Gated residual connection
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Output
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Variable selection
        var_weights = self.variable_selection(x)
        x = x * var_weights
        
        # Feature processing
        x = self.feature_layer(x)
        
        # Self-attention
        attn_out, _ = self.attention(x, x, x)
        
        # Gated residual
        gate_input = torch.cat([x, attn_out], dim=-1)
        gate = self.gate(gate_input)
        x = gate * attn_out + (1 - gate) * x
        
        # Normalize
        x = self.layer_norm(x)
        
        # Pool and classify
        x = x.mean(dim=1)
        logits = self.output_layer(x)
        
        return logits


def create_transformer_model(
    input_dim: int,
    model_type: str = "standard",
    **kwargs
) -> nn.Module:
    """
    Factory function to create transformer models.
    
    Args:
        input_dim: Number of input features
        model_type: "standard" or "tft"
        **kwargs: Additional model arguments
        
    Returns:
        Transformer model instance
    """
    if model_type == "tft":
        return TemporalFusionTransformer(input_dim, **kwargs)
    else:
        return TimeSeriesTransformer(input_dim, **kwargs)


if __name__ == "__main__":
    # Test the models
    batch_size = 32
    seq_len = 10
    input_dim = 50
    
    # Create sample data
    x = torch.randn(batch_size, seq_len, input_dim)
    
    # Test standard transformer
    model = TimeSeriesTransformer(input_dim=input_dim)
    output = model(x)
    print(f"Standard Transformer output shape: {output.shape}")
    
    # Test TFT
    tft = TemporalFusionTransformer(input_dim=input_dim)
    output = tft(x)
    print(f"TFT output shape: {output.shape}")
