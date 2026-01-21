"""
Advanced FinBERT Sentiment Analysis with Confidence Scores
==========================================================

State-of-the-art financial sentiment analysis using:
- ProsusAI/finbert (newer, more accurate than yiyanghkust/finbert-tone)
- Softmax probabilities for confidence scores
- Optimized batch processing with DataLoader
- GPU memory management
- Detailed sentiment probability distribution

Author: Zuraiz
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForSequenceClassification
import numpy as np
import pandas as pd
import time
import os
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FinBertResult:
    """Structured FinBERT sentiment result"""
    sentiment: int  # 0=negative, 1=neutral, 2=positive
    confidence: float  # Maximum class probability
    probabilities: Dict[str, float]  # All class probabilities


class ArticleDataset(Dataset):
    """Custom Dataset for batch processing articles"""
    
    def __init__(self, articles: List[str], tokenizer, max_length: int = 512):
        self.articles = articles
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.articles)
    
    def __getitem__(self, idx):
        article = str(self.articles[idx]) if self.articles[idx] else ""
        encoding = self.tokenizer(
            article,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze()
        }


class AdvancedFinBert:
    """
    Advanced FinBERT sentiment analyzer with confidence scores.
    
    Features:
    - ProsusAI/finbert model (state-of-the-art financial BERT)
    - Softmax probabilities for confidence estimation
    - Efficient batch processing with DataLoader
    - GPU/MPS/CPU auto-detection
    - Probability distribution for all sentiment classes
    """
    
    SENTIMENT_LABELS = {0: 'negative', 1: 'neutral', 2: 'positive'}
    
    def __init__(
        self,
        tickr: str,
        df: Optional[pd.DataFrame] = None,
        model_name: str = "ProsusAI/finbert",
        max_length: int = 512,
        batch_size: int = 16,
        input_col: str = 'body',
        load: bool = False
    ):
        """
        Initialize the Advanced FinBERT analyzer.
        
        Args:
            tickr: Stock ticker symbol
            df: Optional DataFrame with articles
            model_name: HuggingFace model name
            max_length: Maximum token length
            batch_size: Batch size for inference
            input_col: Column name containing article text
            load: Whether to load existing sentiment data
        """
        self.tickr = tickr
        self.df = df
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.input_col = input_col
        self.load = load
        self.data_path = os.path.dirname(os.path.abspath(__file__)) + '/data'
        
        # Initialize model and tokenizer
        logger.info(f"Loading {model_name}...")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name)
        
        # Set device
        self.device = self._get_device()
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Initialized AdvancedFinBert for {tickr} on {self.device}")
    
    def _get_device(self) -> torch.device:
        """Detect and return the best available device"""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using Apple MPS")
        else:
            device = torch.device("cpu")
            logger.info("Using CPU")
        return device
    
    def predict_single(self, text: str) -> FinBertResult:
        """
        Predict sentiment for a single text.
        
        Args:
            text: Article text to analyze
            
        Returns:
            FinBertResult with sentiment, confidence, and probabilities
        """
        if not text or pd.isna(text):
            return FinBertResult(
                sentiment=1,
                confidence=0.33,
                probabilities={'negative': 0.33, 'neutral': 0.34, 'positive': 0.33}
            )
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors='pt'
        ).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        
        sentiment = int(np.argmax(probs))
        confidence = float(probs[sentiment])
        
        return FinBertResult(
            sentiment=sentiment,
            confidence=confidence,
            probabilities={
                'negative': float(probs[0]),
                'neutral': float(probs[1]),
                'positive': float(probs[2])
            }
        )
    
    def predict_batch(self, texts: List[str]) -> List[FinBertResult]:
        """
        Predict sentiment for a batch of texts efficiently.
        
        Args:
            texts: List of article texts
            
        Returns:
            List of FinBertResult objects
        """
        # Create dataset and dataloader
        dataset = ArticleDataset(texts, self.tokenizer, self.max_length)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        all_results = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Processing batches"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                probs = F.softmax(outputs.logits, dim=-1).cpu().numpy()
                
                for prob in probs:
                    sentiment = int(np.argmax(prob))
                    confidence = float(prob[sentiment])
                    
                    all_results.append(FinBertResult(
                        sentiment=sentiment,
                        confidence=confidence,
                        probabilities={
                            'negative': float(prob[0]),
                            'neutral': float(prob[1]),
                            'positive': float(prob[2])
                        }
                    ))
        
        return all_results
    
    def get_sentiment(self) -> pd.DataFrame:
        """Load existing sentiment data"""
        path = f"{self.data_path}/finbert_v2/{self.tickr}.csv"
        if os.path.exists(path):
            return pd.read_csv(path)
        return pd.DataFrame()
    
    def get_benzinga(self) -> pd.DataFrame:
        """Load Benzinga articles"""
        if self.load:
            sentiment = self.get_sentiment()
            if not sentiment.empty and 'sentiment' in sentiment.columns:
                # Get articles that haven't been processed yet
                df = pd.read_csv(f"{self.data_path}/benzinga/{self.tickr}.csv")
                last_date = sentiment['created'].iloc[-1]
                df = df[df['created'] > last_date]
                return df.reset_index(drop=True)
        
        path = f"{self.data_path}/benzinga/{self.tickr}.csv"
        df = pd.read_csv(path)
        df = df[[col for col in df.columns if col in ['created', self.input_col, 'title']]]
        df = df.dropna(subset=[self.input_col])
        return df.reset_index(drop=True)
    
    def main(self) -> pd.DataFrame:
        """
        Process all articles and generate sentiment scores.
        
        Returns:
            DataFrame with sentiment, confidence, and probability columns
        """
        logger.info(f"Starting FinBERT sentiment analysis for {self.tickr}")
        
        df = self.get_benzinga()
        
        if df.empty:
            logger.info(f"No new articles to process for {self.tickr}")
            return self.get_sentiment()
        
        logger.info(f"Processing {len(df)} articles...")
        
        start_time = time.time()
        
        # Get all articles
        articles = df[self.input_col].tolist()
        
        # Batch prediction
        results = self.predict_batch(articles)
        
        # Add results to dataframe
        df['sentiment'] = [r.sentiment for r in results]
        df['confidence'] = [r.confidence for r in results]
        df['prob_negative'] = [r.probabilities['negative'] for r in results]
        df['prob_neutral'] = [r.probabilities['neutral'] for r in results]
        df['prob_positive'] = [r.probabilities['positive'] for r in results]
        
        # Save results
        output_dir = f"{self.data_path}/finbert_v2"
        os.makedirs(output_dir, exist_ok=True)
        
        # Merge with existing data if loading
        if self.load:
            existing = self.get_sentiment()
            if not existing.empty:
                df = pd.concat([existing, df], ignore_index=True)
                df = df.drop_duplicates(subset=['created'], keep='last')
                df = df.sort_values('created')
        
        output_path = f"{output_dir}/{self.tickr}.csv"
        df.to_csv(output_path, index=False)
        
        elapsed = time.time() - start_time
        logger.info(f"Completed {self.tickr} in {elapsed:.1f} seconds. Saved to {output_path}")
        
        return df


# Backward compatibility alias
FinBert = AdvancedFinBert


if __name__ == "__main__":
    # Test with a sample
    finbert = AdvancedFinBert("AA", load=False)
    result = finbert.predict_single(
        "Alcoa Corporation reported strong Q3 earnings, beating analyst expectations. "
        "Revenue increased 12% year-over-year driven by higher aluminum prices."
    )
    print(f"Sentiment: {finbert.SENTIMENT_LABELS[result.sentiment]}")
    print(f"Confidence: {result.confidence:.2%}")
    print(f"Probabilities: {result.probabilities}")
