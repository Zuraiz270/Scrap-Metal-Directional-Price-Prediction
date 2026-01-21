"""
Deep Learning Trainer for Financial Prediction
==============================================

Unified training framework for all deep learning models:
- Transformer, LSTM-Attention, CNN-LSTM
- Learning rate scheduling
- Early stopping
- Model checkpointing
- TensorBoard logging support

Author: Zuraiz
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List, Union
from dataclasses import dataclass
import time
import os
import logging
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report

from transformer_model import TimeSeriesTransformer, TemporalFusionTransformer
from lstm_attention import LSTMAttention, ConvLSTMAttention

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration"""
    epochs: int = 100
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    early_stopping_patience: int = 15
    scheduler_patience: int = 5
    scheduler_factor: float = 0.5
    min_lr: float = 1e-6
    gradient_clip: float = 1.0
    use_amp: bool = True  # Automatic Mixed Precision


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
        elif self._is_improvement(score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop
    
    def _is_improvement(self, score: float) -> bool:
        if self.mode == 'min':
            return score < self.best_score - self.min_delta
        else:
            return score > self.best_score + self.min_delta


class DeepLearningTrainer:
    """
    Unified deep learning trainer for financial prediction models.
    
    Supports:
    - TimeSeriesTransformer
    - TemporalFusionTransformer
    - LSTMAttention
    - ConvLSTMAttention
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainingConfig] = None,
        device: Optional[str] = None
    ):
        self.model = model
        self.config = config or TrainingConfig()
        
        # Set device
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')
        
        self.model.to(self.device)
        
        # Initialize training components
        self.optimizer = None
        self.scheduler = None
        self.scaler = torch.amp.GradScaler('cuda') if self.config.use_amp and self.device.type == 'cuda' else None
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        logger.info(f"Initialized DeepLearningTrainer on {self.device}")
    
    def _create_optimizer(self):
        """Create optimizer and scheduler"""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=self.config.scheduler_patience,
            factor=self.config.scheduler_factor,
            min_lr=self.config.min_lr,
            verbose=True
        )
    
    def _create_dataloaders(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> Tuple[DataLoader, DataLoader]:
        """Create PyTorch DataLoaders"""
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train)
        y_train_t = torch.LongTensor(y_train)
        X_val_t = torch.FloatTensor(X_val)
        y_val_t = torch.LongTensor(y_val)
        
        # Add sequence dimension if needed (for non-sequential data)
        if X_train_t.dim() == 2:
            X_train_t = X_train_t.unsqueeze(1)
            X_val_t = X_val_t.unsqueeze(1)
        
        train_dataset = TensorDataset(X_train_t, y_train_t)
        val_dataset = TensorDataset(X_val_t, y_val_t)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0
        )
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            
            if self.scaler:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(batch_x)
                    loss = F.cross_entropy(outputs, batch_y)
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(batch_x)
                loss = F.cross_entropy(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                self.optimizer.step()
            
            total_loss += loss.item() * batch_x.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(batch_y).sum().item()
            total += batch_y.size(0)
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            outputs = self.model(batch_x)
            loss = F.cross_entropy(outputs, batch_y)
            
            total_loss += loss.item() * batch_x.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(batch_y).sum().item()
            total += batch_y.size(0)
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        verbose: bool = True
    ) -> Dict:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            verbose: Whether to print progress
            
        Returns:
            Training history dictionary
        """
        logger.info("Starting training...")
        
        # Create optimizer and dataloaders
        self._create_optimizer()
        train_loader, val_loader = self._create_dataloaders(X_train, y_train, X_val, y_val)
        
        # Early stopping
        early_stopping = EarlyStopping(patience=self.config.early_stopping_patience)
        
        best_val_loss = float('inf')
        best_model_state = None
        
        start_time = time.time()
        
        for epoch in range(self.config.epochs):
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
            
            # Logging
            if verbose and (epoch + 1) % 5 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{self.config.epochs} | "
                    f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                    f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                    f"LR: {current_lr:.2e}"
                )
            
            # Early stopping
            if early_stopping(val_loss):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        elapsed = time.time() - start_time
        logger.info(f"Training completed in {elapsed:.1f}s. Best val loss: {best_val_loss:.4f}")
        
        return self.history
    
    @torch.no_grad()
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Get class predictions"""
        self.model.eval()
        X_t = torch.FloatTensor(X).to(self.device)
        if X_t.dim() == 2:
            X_t = X_t.unsqueeze(1)
        
        outputs = self.model(X_t)
        _, predicted = outputs.max(1)
        return predicted.cpu().numpy()
    
    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get probability predictions"""
        self.model.eval()
        X_t = torch.FloatTensor(X).to(self.device)
        if X_t.dim() == 2:
            X_t = X_t.unsqueeze(1)
        
        outputs = self.model(X_t)
        probs = F.softmax(outputs, dim=-1)
        return probs.cpu().numpy()
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Evaluate model performance"""
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'roc_auc': roc_auc_score(y, y_proba),
            'f1': f1_score(y, y_pred, average='weighted')
        }
        
        return metrics
    
    def save(self, path: str):
        """Save model checkpoint"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'history': self.history,
            'config': self.config
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.history = checkpoint.get('history', {})
        logger.info(f"Model loaded from {path}")


def train_deep_learning_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_type: str = "transformer",
    **model_kwargs
) -> Tuple[DeepLearningTrainer, Dict]:
    """
    Factory function to train deep learning models.
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        model_type: "transformer", "tft", "lstm_attention", "conv_lstm"
        **model_kwargs: Model-specific arguments
        
    Returns:
        Trained trainer instance and history
    """
    input_dim = X_train.shape[-1]
    
    # Create model
    if model_type == "transformer":
        model = TimeSeriesTransformer(input_dim=input_dim, **model_kwargs)
    elif model_type == "tft":
        model = TemporalFusionTransformer(input_dim=input_dim, **model_kwargs)
    elif model_type == "lstm_attention":
        model = LSTMAttention(input_dim=input_dim, **model_kwargs)
    elif model_type == "conv_lstm":
        model = ConvLSTMAttention(input_dim=input_dim, **model_kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train
    trainer = DeepLearningTrainer(model)
    history = trainer.fit(X_train, y_train, X_val, y_val)
    
    return trainer, history
