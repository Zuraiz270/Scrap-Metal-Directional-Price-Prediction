"""
Sentiment Ensemble: Multi-Model Financial Sentiment Analysis
============================================================

Combines multiple sentiment models for robust predictions:
- GPT-4 with Chain-of-Thought reasoning
- FinBERT for fast, accurate classification
- Weighted ensemble for final predictions
- Disagreement detection for edge cases

Author: Zuraiz
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from gpt_v2 import AdvancedGPT, SentimentResult as GPTResult
from finbert_v2 import AdvancedFinBert, FinBertResult
from config import get_config

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EnsembleSentimentResult:
    """Combined ensemble sentiment result"""
    sentiment: int  # Final ensemble sentiment (0, 1, 2)
    confidence: float  # Ensemble confidence
    gpt_result: Optional[GPTResult]
    finbert_result: Optional[FinBertResult]
    agreement: bool  # Whether models agreed
    reasoning: str  # Combined reasoning


class SentimentEnsemble:
    """
    Ensemble sentiment analyzer combining GPT-4 and FinBERT.
    
    Uses weighted voting with confidence-based adjustments:
    - Higher weight to more confident predictions
    - Disagreement detection for edge cases
    - Optional parallel processing
    
    Default weights: GPT-4 (0.6) + FinBERT (0.4)
    """
    
    def __init__(
        self,
        tickr: str,
        weight_gpt: float = 0.6,
        weight_finbert: float = 0.4,
        use_gpt: bool = True,
        use_finbert: bool = True,
        gpt_model: str = "gpt-4-turbo",
        finbert_model: str = "ProsusAI/finbert"
    ):
        """
        Initialize the sentiment ensemble.
        
        Args:
            tickr: Stock ticker symbol
            weight_gpt: Weight for GPT predictions
            weight_finbert: Weight for FinBERT predictions
            use_gpt: Whether to use GPT
            use_finbert: Whether to use FinBERT
            gpt_model: GPT model name
            finbert_model: FinBERT model name
        """
        self.tickr = tickr
        self.weight_gpt = weight_gpt
        self.weight_finbert = weight_finbert
        self.use_gpt = use_gpt
        self.use_finbert = use_finbert
        
        # Initialize models
        if use_gpt:
            self.gpt = AdvancedGPT(
                tickr=tickr,
                model=gpt_model,
                load=False
            )
        else:
            self.gpt = None
        
        if use_finbert:
            self.finbert = AdvancedFinBert(
                tickr=tickr,
                model_name=finbert_model,
                load=False
            )
        else:
            self.finbert = None
        
        logger.info(f"Initialized SentimentEnsemble for {tickr} (GPT: {use_gpt}, FinBERT: {use_finbert})")
    
    def predict(self, text: str) -> EnsembleSentimentResult:
        """
        Predict sentiment using the ensemble.
        
        Args:
            text: Article text to analyze
            
        Returns:
            EnsembleSentimentResult with combined prediction
        """
        gpt_result = None
        finbert_result = None
        
        # Get predictions from each model
        if self.use_gpt and self.gpt:
            gpt_result = self.gpt.score_article(text)
        
        if self.use_finbert and self.finbert:
            finbert_result = self.finbert.predict_single(text)
        
        # Combine predictions
        return self._combine_predictions(gpt_result, finbert_result)
    
    def _combine_predictions(
        self,
        gpt_result: Optional[GPTResult],
        finbert_result: Optional[FinBertResult]
    ) -> EnsembleSentimentResult:
        """Combine predictions from multiple models using weighted voting"""
        
        # Handle single-model cases
        if gpt_result is None and finbert_result is None:
            return EnsembleSentimentResult(
                sentiment=1,
                confidence=0.33,
                gpt_result=None,
                finbert_result=None,
                agreement=True,
                reasoning="No models available"
            )
        
        if gpt_result is None:
            return EnsembleSentimentResult(
                sentiment=finbert_result.sentiment,
                confidence=finbert_result.confidence,
                gpt_result=None,
                finbert_result=finbert_result,
                agreement=True,
                reasoning="FinBERT only"
            )
        
        if finbert_result is None:
            return EnsembleSentimentResult(
                sentiment=gpt_result.sentiment,
                confidence=gpt_result.confidence,
                gpt_result=gpt_result,
                finbert_result=None,
                agreement=True,
                reasoning=gpt_result.reasoning
            )
        
        # Both models available - perform weighted ensemble
        gpt_sentiment = gpt_result.sentiment
        gpt_confidence = gpt_result.confidence
        
        finbert_sentiment = finbert_result.sentiment
        finbert_confidence = finbert_result.confidence
        
        # Check agreement
        agreement = (gpt_sentiment == finbert_sentiment)
        
        if agreement:
            # Models agree - average confidence
            final_sentiment = gpt_sentiment
            final_confidence = (
                self.weight_gpt * gpt_confidence +
                self.weight_finbert * finbert_confidence
            )
            reasoning = f"Models agree: {gpt_result.reasoning}"
        else:
            # Models disagree - use confidence-weighted voting
            gpt_weighted = self.weight_gpt * gpt_confidence
            finbert_weighted = self.weight_finbert * finbert_confidence
            
            if gpt_weighted > finbert_weighted:
                final_sentiment = gpt_sentiment
                final_confidence = gpt_confidence * 0.8  # Reduce for disagreement
                reasoning = f"GPT prevailed (disagreement): {gpt_result.reasoning}"
            else:
                final_sentiment = finbert_sentiment
                final_confidence = finbert_confidence * 0.8
                reasoning = f"FinBERT prevailed (disagreement with GPT)"
        
        return EnsembleSentimentResult(
            sentiment=final_sentiment,
            confidence=final_confidence,
            gpt_result=gpt_result,
            finbert_result=finbert_result,
            agreement=agreement,
            reasoning=reasoning
        )
    
    def predict_batch(
        self,
        texts: List[str],
        use_parallel: bool = False
    ) -> List[EnsembleSentimentResult]:
        """
        Predict sentiment for a batch of texts.
        
        Args:
            texts: List of article texts
            use_parallel: Whether to use parallel processing
            
        Returns:
            List of EnsembleSentimentResult objects
        """
        if not use_parallel:
            return [self.predict(text) for text in texts]
        
        # Parallel processing
        results = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(self.predict, text): i for i, text in enumerate(texts)}
            results = [None] * len(texts)
            
            for future in as_completed(futures):
                idx = futures[future]
                results[idx] = future.result()
        
        return results
    
    def get_model_comparison(self, text: str) -> Dict:
        """
        Get detailed comparison between models for a single text.
        Useful for debugging and analysis.
        """
        result = self.predict(text)
        
        comparison = {
            "final_sentiment": result.sentiment,
            "final_confidence": result.confidence,
            "agreement": result.agreement,
            "reasoning": result.reasoning
        }
        
        if result.gpt_result:
            comparison["gpt"] = {
                "sentiment": result.gpt_result.sentiment,
                "confidence": result.gpt_result.confidence,
                "reasoning": result.gpt_result.reasoning
            }
        
        if result.finbert_result:
            comparison["finbert"] = {
                "sentiment": result.finbert_result.sentiment,
                "confidence": result.finbert_result.confidence,
                "probabilities": result.finbert_result.probabilities
            }
        
        return comparison


def create_sentiment_pipeline(
    tickr: str,
    mode: str = "ensemble"
) -> 'SentimentEnsemble':
    """
    Factory function to create sentiment pipeline.
    
    Args:
        tickr: Stock ticker
        mode: "ensemble", "gpt_only", or "finbert_only"
        
    Returns:
        Configured SentimentEnsemble instance
    """
    config = get_config()
    
    if mode == "gpt_only":
        return SentimentEnsemble(
            tickr=tickr,
            use_gpt=True,
            use_finbert=False,
            gpt_model=config.sentiment.gpt_model
        )
    elif mode == "finbert_only":
        return SentimentEnsemble(
            tickr=tickr,
            use_gpt=False,
            use_finbert=True,
            finbert_model=config.sentiment.finbert_model
        )
    else:  # ensemble
        return SentimentEnsemble(
            tickr=tickr,
            weight_gpt=config.sentiment.ensemble_weight_gpt,
            weight_finbert=config.sentiment.ensemble_weight_finbert,
            gpt_model=config.sentiment.gpt_model,
            finbert_model=config.sentiment.finbert_model
        )


if __name__ == "__main__":
    # Test ensemble
    ensemble = SentimentEnsemble("AA", use_gpt=False, use_finbert=True)  # GPT costs money
    
    result = ensemble.predict(
        "Alcoa Corporation reported strong Q3 earnings, beating analyst expectations. "
        "Revenue increased 12% year-over-year driven by higher aluminum prices."
    )
    
    print(f"Sentiment: {result.sentiment}")
    print(f"Confidence: {result.confidence:.2%}")
    print(f"Agreement: {result.agreement}")
    print(f"Reasoning: {result.reasoning}")
