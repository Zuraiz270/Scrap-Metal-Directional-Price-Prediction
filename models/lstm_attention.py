"""
LSTM with Attention for Financial Time Series
==============================================

Advanced LSTM architecture with self-attention mechanism:
- Bidirectional LSTM for capturing forward and backward patterns
- Multi-head self-attention for focusing on relevant time steps
- Layer normalization for stable training
- Residual connections

Author: Zuraiz
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class SelfAttention(nn.Module):
    """
    Multi-head self-attention layer for sequence data.
    Allows the model to focus on relevant time steps.
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        self.scale = self.head_dim ** -0.5
    
    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_dim)
            mask: Optional attention mask
            
        Returns:
            output: Attention output of shape (batch_size, seq_len, hidden_dim)
            attention_weights: Attention weights of shape (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Reshape and project output
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        output = self.out_proj(context)
        
        return output, attention_weights


class LSTMAttention(nn.Module):
    """
    Bidirectional LSTM with Multi-Head Self-Attention.
    
    Architecture:
    1. Bidirectional LSTM layers
    2. Self-attention mechanism
    3. Residual connection
    4. Layer normalization
    5. Classification head
    
    Features:
    - Captures both forward and backward temporal patterns
    - Attention focuses on most relevant time steps
    - Residual connections for gradient flow
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        bidirectional: bool = True,
        num_classes: int = 2
    ):
        """
        Initialize the LSTM-Attention model.
        
        Args:
            input_dim: Number of input features
            hidden_dim: LSTM hidden dimension
            num_layers: Number of LSTM layers
            num_heads: Number of attention heads
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
            num_classes: Number of output classes
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Attention layer
        attention_dim = hidden_dim * self.num_directions
        self.attention = SelfAttention(attention_dim, num_heads, dropout)
        
        # Layer normalization
        self.layer_norm1 = nn.LayerNorm(attention_dim)
        self.layer_norm2 = nn.LayerNorm(attention_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(attention_dim, attention_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(attention_dim * 2, attention_dim)
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(attention_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.dropout = nn.Dropout(dropout)
        
        logger.info(f"Initialized LSTMAttention: input_dim={input_dim}, hidden_dim={hidden_dim}, "
                   f"num_layers={num_layers}, bidirectional={bidirectional}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # Input projection
        x = self.input_proj(x)
        x = self.dropout(x)
        
        # LSTM encoding
        lstm_out, _ = self.lstm(x)
        
        # Self-attention with residual
        attn_out, self.attention_weights = self.attention(lstm_out)
        x = self.layer_norm1(lstm_out + self.dropout(attn_out))
        
        # FFN with residual
        ffn_out = self.ffn(x)
        x = self.layer_norm2(x + self.dropout(ffn_out))
        
        # Global average pooling
        x = x.mean(dim=1)
        
        # Classification
        logits = self.classifier(x)
        
        return logits
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get probability predictions"""
        logits = self.forward(x)
        return F.softmax(logits, dim=-1)
    
    def get_attention_weights(self) -> Optional[torch.Tensor]:
        """Get the last computed attention weights"""
        if hasattr(self, 'attention_weights'):
            return self.attention_weights
        return None


class ConvLSTMAttention(nn.Module):
    """
    Hybrid CNN-LSTM with Attention.
    
    Architecture:
    1. 1D CNN for local feature extraction
    2. Bidirectional LSTM for sequence modeling
    3. Self-attention
    4. Classification head
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        kernel_size: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
        num_classes: int = 2
    ):
        super().__init__()
        
        # CNN layers
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size, padding=kernel_size//2)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size//2)
        self.batch_norm1 = nn.BatchNorm1d(hidden_dim)
        self.batch_norm2 = nn.BatchNorm1d(hidden_dim)
        
        # LSTM
        self.lstm = nn.LSTM(
            hidden_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention
        self.attention = SelfAttention(hidden_dim * 2, num_heads, dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        
        # Output
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        # CNN feature extraction (need to permute for Conv1d)
        x = x.permute(0, 2, 1)  # (batch, features, seq_len)
        
        x = F.gelu(self.batch_norm1(self.conv1(x)))
        x = self.dropout(x)
        x = F.gelu(self.batch_norm2(self.conv2(x)))
        x = self.dropout(x)
        
        x = x.permute(0, 2, 1)  # Back to (batch, seq_len, features)
        
        # LSTM
        lstm_out, _ = self.lstm(x)
        
        # Attention
        attn_out, _ = self.attention(lstm_out)
        x = self.layer_norm(lstm_out + self.dropout(attn_out))
        
        # Pool and classify
        x = x.mean(dim=1)
        logits = self.classifier(x)
        
        return logits


def create_lstm_model(
    input_dim: int,
    model_type: str = "attention",
    **kwargs
) -> nn.Module:
    """
    Factory function to create LSTM models.
    
    Args:
        input_dim: Number of input features
        model_type: "attention" or "conv_attention"
        **kwargs: Additional model arguments
        
    Returns:
        LSTM model instance
    """
    if model_type == "conv_attention":
        return ConvLSTMAttention(input_dim, **kwargs)
    else:
        return LSTMAttention(input_dim, **kwargs)


if __name__ == "__main__":
    # Test the models
    batch_size = 32
    seq_len = 10
    input_dim = 50
    
    # Create sample data
    x = torch.randn(batch_size, seq_len, input_dim)
    
    # Test LSTM with Attention
    model = LSTMAttention(input_dim=input_dim)
    output = model(x)
    print(f"LSTMAttention output shape: {output.shape}")
    
    # Get attention weights
    attn_weights = model.get_attention_weights()
    if attn_weights is not None:
        print(f"Attention weights shape: {attn_weights.shape}")
    
    # Test Conv-LSTM-Attention
    conv_model = ConvLSTMAttention(input_dim=input_dim)
    output = conv_model(x)
    print(f"ConvLSTMAttention output shape: {output.shape}")
