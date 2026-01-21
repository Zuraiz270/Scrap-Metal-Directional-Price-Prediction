"""
Advanced GPT-4 Sentiment Analysis with Chain-of-Thought Reasoning
================================================================

State-of-the-art financial sentiment analysis using:
- GPT-4-turbo for superior financial reasoning
- Chain-of-Thought (CoT) prompting for explainable predictions
- Few-shot learning with curated financial examples
- Confidence score extraction
- Structured JSON output parsing
- Robust retry logic with exponential backoff

Author: Zuraiz
"""

import numpy as np
import pandas as pd
import time
import os
import json
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass
from openai import OpenAI
import logging

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_openai_api_key() -> str:
    """Get OpenAI API key from environment or api-keys.json"""
    # Try environment variable first
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        return api_key
    
    # Fallback to api-keys.json
    try:
        with open('api-keys.json') as f:
            api_keys = json.load(f)
            return api_keys.get('openai', '')
    except FileNotFoundError:
        raise ValueError("No OpenAI API key found. Set OPENAI_API_KEY env var or add to api-keys.json")


@dataclass
class SentimentResult:
    """Structured sentiment analysis result"""
    sentiment: int  # 0=negative, 1=neutral, 2=positive
    confidence: float  # 0.0 to 1.0
    reasoning: str  # Chain-of-thought explanation
    raw_response: Optional[str] = None


# Few-shot examples for consistent and accurate sentiment scoring
FEW_SHOT_EXAMPLES = [
    {
        "article": "Alcoa reported a 15% decline in quarterly revenue due to falling aluminum prices and reduced demand from automotive manufacturers. The company also announced layoffs of 500 workers.",
        "analysis": {
            "sentiment": 0,
            "confidence": 0.92,
            "reasoning": "Strong negative indicators: revenue decline (15%), falling prices, reduced demand, and workforce reduction (layoffs). Multiple negative factors confirm bearish sentiment."
        }
    },
    {
        "article": "Steel prices remained stable this week as supply and demand balanced out. Market participants await the Federal Reserve's interest rate decision for direction.",
        "analysis": {
            "sentiment": 1,
            "confidence": 0.85,
            "reasoning": "Neutral indicators: price stability, balanced supply/demand. Article lacks clear directional catalysts - market is in wait-and-see mode."
        }
    },
    {
        "article": "Nucor Corporation announced record quarterly earnings, driven by strong steel demand from the construction sector. The company raised its dividend by 20% and announced a $2B share buyback program.",
        "analysis": {
            "sentiment": 2,
            "confidence": 0.95,
            "reasoning": "Strong positive signals: record earnings, strong demand, dividend increase (20%), and significant buyback ($2B). Multiple bullish indicators confirm positive sentiment."
        }
    }
]


SYSTEM_PROMPT = """You are an expert financial analyst specializing in commodity markets, particularly steel, aluminum, and scrap metal industries.

Your task is to analyze news articles and determine the sentiment impact on specific stock tickers.

Use Chain-of-Thought reasoning:
1. Identify key facts (earnings, prices, demand, supply, macro factors)
2. Assess impact direction (positive/negative/neutral for the ticker)
3. Consider market context and industry dynamics
4. Determine confidence based on clarity of signals

IMPORTANT SCORING GUIDELINES:
- Score 0 (NEGATIVE): Price declines, revenue/earnings misses, layoffs, demand weakness, supply oversupply
- Score 1 (NEUTRAL): Mixed signals, stable conditions, wait-and-see situations, irrelevant news
- Score 2 (POSITIVE): Price increases, earnings beats, demand strength, capacity expansion, dividends/buybacks

Return ONLY valid JSON in this exact format:
{"sentiment": <0|1|2>, "confidence": <0.0-1.0>, "reasoning": "<brief 1-2 sentence explanation>"}"""


class AdvancedGPT:
    """
    Advanced GPT-4 based financial sentiment analyzer with Chain-of-Thought reasoning.
    
    Features:
    - GPT-4-turbo for superior financial understanding
    - Chain-of-Thought prompting for explainable predictions
    - Few-shot learning for consistent outputs
    - Confidence scores for prediction reliability
    - Structured JSON output parsing
    - Exponential backoff retry logic
    """
    
    def __init__(
        self, 
        tickr: str, 
        df: Optional[pd.DataFrame] = None, 
        input_col: str = 'body',
        model: str = "gpt-4-turbo",
        temperature: float = 0.1,
        max_tokens: int = 150,
        timeout: int = 60,
        max_retries: int = 3,
        load: bool = True,
        use_few_shot: bool = True,
        use_cot: bool = True
    ):
        """
        Initialize the Advanced GPT sentiment analyzer.
        
        Args:
            tickr: Stock ticker symbol
            df: Optional DataFrame with articles
            input_col: Column name containing article text
            model: OpenAI model to use (gpt-4-turbo recommended)
            temperature: Sampling temperature (lower = more consistent)
            max_tokens: Maximum response tokens
            timeout: API request timeout in seconds
            max_retries: Maximum retry attempts
            load: Whether to load existing sentiment data
            use_few_shot: Whether to include few-shot examples
            use_cot: Whether to use Chain-of-Thought prompting
        """
        # Get API key
        api_key = get_openai_api_key()
        
        self.client = OpenAI(api_key=api_key)
        self.tickr = tickr
        self.df = df
        self.input_col = input_col
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.load = load
        self.use_few_shot = use_few_shot
        self.use_cot = use_cot
        self.data_path = os.path.dirname(os.path.abspath(__file__)) + '/data'
        
        logger.info(f"Initialized AdvancedGPT for {tickr} using {model}")
    
    def _build_messages(self, article: str) -> List[Dict]:
        """Build the message list for the API call with optional few-shot examples"""
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        # Add few-shot examples if enabled
        if self.use_few_shot:
            for example in FEW_SHOT_EXAMPLES:
                messages.append({
                    "role": "user",
                    "content": f"Analyze sentiment for ticker {self.tickr}:\n\n{example['article']}"
                })
                messages.append({
                    "role": "assistant",
                    "content": json.dumps(example['analysis'])
                })
        
        # Add the actual article to analyze
        messages.append({
            "role": "user",
            "content": f"Analyze sentiment for ticker {self.tickr}:\n\n{article}"
        })
        
        return messages
    
    def _parse_response(self, response_text: str) -> SentimentResult:
        """Parse the JSON response from GPT"""
        try:
            # Clean the response (remove markdown code blocks if present)
            cleaned = response_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("```")[1]
                if cleaned.startswith("json"):
                    cleaned = cleaned[4:]
            cleaned = cleaned.strip()
            
            data = json.loads(cleaned)
            
            sentiment = int(data.get("sentiment", 1))
            confidence = float(data.get("confidence", 0.5))
            reasoning = str(data.get("reasoning", ""))
            
            # Validate sentiment
            if sentiment not in [0, 1, 2]:
                sentiment = 1
                confidence *= 0.5  # Reduce confidence on invalid response
            
            # Clamp confidence
            confidence = max(0.0, min(1.0, confidence))
            
            return SentimentResult(
                sentiment=sentiment,
                confidence=confidence,
                reasoning=reasoning,
                raw_response=response_text
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"Failed to parse response: {e}. Response: {response_text[:100]}")
            return SentimentResult(
                sentiment=1,
                confidence=0.3,
                reasoning=f"Parse error: {str(e)}",
                raw_response=response_text
            )
    
    def score_article(self, article: str) -> SentimentResult:
        """
        Score a single article using GPT-4 with Chain-of-Thought reasoning.
        
        Args:
            article: The article text to analyze
            
        Returns:
            SentimentResult with sentiment, confidence, and reasoning
        """
        # Truncate very long articles
        if len(article) > 8000:
            article = article[:8000] + "..."
        
        messages = self._build_messages(article)
        
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"}
                )
                
                response_text = response.choices[0].message.content
                result = self._parse_response(response_text)
                
                if result.sentiment in [0, 1, 2]:
                    return result
                    
            except Exception as e:
                wait_time = 2 ** attempt
                logger.warning(f"Attempt {attempt + 1} failed: {e}. Waiting {wait_time}s...")
                time.sleep(wait_time)
        
        # Return neutral with low confidence on failure
        return SentimentResult(
            sentiment=1,
            confidence=0.2,
            reasoning="Failed after maximum retries"
        )
    
    def get_sentiment(self) -> pd.DataFrame:
        """Load existing sentiment data"""
        path = f"{self.data_path}/gpt_v2/{self.tickr}.csv"
        if os.path.exists(path):
            return pd.read_csv(path)
        return pd.DataFrame()
    
    def get_benzinga(self) -> pd.DataFrame:
        """Load Benzinga articles"""
        if self.load:
            sentiment = self.get_sentiment()
            if not sentiment.empty:
                df = sentiment.dropna(subset=[self.input_col])
                return df.reset_index(drop=True)
        
        path = f"{self.data_path}/benzinga/{self.tickr}.csv"
        df = pd.read_csv(path)
        return df.reset_index(drop=True)
    
    def main(self) -> pd.DataFrame:
        """
        Process all articles and generate sentiment scores.
        
        Returns:
            DataFrame with sentiment, confidence, and reasoning columns
        """
        logger.info(f"Starting GPT-4 sentiment analysis for {self.tickr}")
        
        df = self.get_benzinga()
        
        # Initialize columns if needed
        if 'sentiment' not in df.columns:
            df['sentiment'] = np.nan
        if 'confidence' not in df.columns:
            df['confidence'] = np.nan
        if 'reasoning' not in df.columns:
            df['reasoning'] = ''
        
        # Find starting index
        start_idx = 0
        if 'sentiment' in df.columns:
            valid_idx = df['sentiment'].last_valid_index()
            if valid_idx is not None:
                start_idx = valid_idx + 1
        
        if start_idx >= len(df):
            logger.info(f"Sentiment data for {self.tickr} is already complete")
            return df
        
        logger.info(f"Processing {len(df) - start_idx} articles starting from index {start_idx}")
        
        start_time = time.time()
        checkpoint = 50
        
        for i in range(start_idx, len(df)):
            article = df.loc[i, self.input_col]
            
            if pd.isna(article) or not article:
                continue
            
            result = self.score_article(str(article))
            
            df.loc[i, 'sentiment'] = result.sentiment
            df.loc[i, 'confidence'] = result.confidence
            df.loc[i, 'reasoning'] = result.reasoning
            
            # Progress logging
            if (i - start_idx + 1) % 10 == 0:
                elapsed = time.time() - start_time
                rate = (i - start_idx + 1) / elapsed * 60
                logger.info(f"Processed {i - start_idx + 1} articles ({rate:.1f}/min)")
            
            # Checkpoint save
            if (i - start_idx + 1) % checkpoint == 0:
                self._save_checkpoint(df, i)
        
        # Final save
        self._save_checkpoint(df, len(df))
        
        elapsed = (time.time() - start_time) / 60
        logger.info(f"Completed {self.tickr} in {elapsed:.1f} minutes")
        
        return df
    
    def _save_checkpoint(self, df: pd.DataFrame, idx: int):
        """Save checkpoint to disk"""
        output_dir = f"{self.data_path}/gpt_v2"
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = f"{output_dir}/{self.tickr}.csv"
        df.to_csv(output_path, index=False)
        logger.info(f"Saved checkpoint at index {idx} to {output_path}")


# Backward compatibility alias
GPT = AdvancedGPT


if __name__ == "__main__":
    # Test with a sample article
    gpt = AdvancedGPT("AA", load=False)
    result = gpt.score_article(
        "Alcoa Corporation reported strong Q3 earnings, beating analyst expectations. "
        "Revenue increased 12% year-over-year driven by higher aluminum prices."
    )
    print(f"Sentiment: {result.sentiment}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Reasoning: {result.reasoning}")
