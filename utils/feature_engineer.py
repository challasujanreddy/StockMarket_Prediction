import numpy as np
import pandas as pd
from datetime import datetime, timezone
import ast

class SentimentFeatureEngineer:
    """Creates sentiment features as per architecture"""
    
    def __init__(self):
        # Higher weight for reliable sources
        self.source_weights = {
            'cnbc': 0.9, 'marketwatch': 0.85, 'ft': 0.95, 
            'reuters': 0.95, 'bloomberg': 0.95, 'reddit': 0.6,
            'theblock': 0.8, 'google_news': 0.7, 'investing': 0.75
        }
    
    def create_features(self, df: pd.DataFrame, current_time=None) -> pd.DataFrame:
        """Create all sentiment features from raw articles"""
        
        if current_time is None:
            current_time = datetime.now(timezone.utc)
        elif current_time.tzinfo is None:
             current_time = current_time.replace(tzinfo=timezone.utc)
        
        # 1. ROBUST DATE PARSING
        if 'published' in df.columns:
            df['published_dt'] = pd.to_datetime(df['published'], utc=True, errors='coerce')
            df['published_dt'] = df['published_dt'].fillna(current_time)
        else:
            df['published_dt'] = current_time
        
        # Extract ticker data
        ticker_data = self._extract_ticker_data(df)
        
        features = []
        
        for ticker, articles in ticker_data.items():
            if len(articles) == 0:
                continue
            
            ticker_features = self._create_ticker_features(
                ticker, articles, current_time
            )
            features.append(ticker_features)
        
        return pd.DataFrame(features)
    
    def _extract_ticker_data(self, df: pd.DataFrame) -> dict:
        """Extract articles by ticker"""
        ticker_dict = {}
        
        for idx, row in df.iterrows():
            tickers = row.get('tickers')

            # --- FIX: Handle Lists safely vs NaNs ---
            # If it's None, skip
            if tickers is None:
                continue
                
            # If it's a float/nan (pandas standard missing value), skip
            if isinstance(tickers, float) and pd.isna(tickers):
                continue
            
            # If it's a string (old format), parse it
            if isinstance(tickers, str):
                try:
                    if tickers.startswith('['):
                        tickers = ast.literal_eval(tickers)
                    else:
                        tickers = [t.strip() for t in tickers.split(',')]
                except:
                    continue
            
            # Now we assume it is a list. If it's not a list/tuple, skip
            if not isinstance(tickers, (list, tuple)):
                continue
            # ----------------------------------------

            for ticker in tickers:
                # Basic validation
                if ticker and isinstance(ticker, str) and len(ticker) <= 6:
                    ticker = ticker.upper()
                    if ticker not in ticker_dict:
                        ticker_dict[ticker] = []
                    
                    article_data = {
                        'source': row.get('source', 'unknown'),
                        'sentiment': row.get('sentiment_score', 0),
                        'confidence': row.get('sentiment_confidence', 0.5),
                        'published': row['published_dt'],
                        'text_length': len(str(row.get('text', ''))),
                        'title': row.get('title', '')
                    }
                    ticker_dict[ticker].append(article_data)
        
        return ticker_dict
    
    def _create_ticker_features(self, ticker: str, articles: list, current_time: datetime) -> dict:
        """Create features for a single ticker"""
        
        # Sort by recency
        articles_sorted = sorted(articles, key=lambda x: x['published'], reverse=True)
        
        # Time decay weights (1-hour half-life)
        weights = []
        for article in articles_sorted:
            delta = (current_time - article['published']).total_seconds()
            hours_ago = max(0, delta / 3600.0)
            decay = np.exp(-np.log(2) * hours_ago)
            weights.append(decay)
        
        # Source-weighted average sentiment
        weighted_sentiment = 0
        total_weight = 0
        
        for article, weight in zip(articles_sorted, weights):
            source_weight = self.source_weights.get(article['source'], 0.7)
            combined_weight = weight * source_weight * article['confidence']
            
            weighted_sentiment += article['sentiment'] * combined_weight
            total_weight += combined_weight
        
        avg_sentiment = weighted_sentiment / total_weight if total_weight > 0 else 0
        
        # Calculate moving averages
        sentiments = [a['sentiment'] for a in articles_sorted]
        
        recent_1h = [a for a in articles_sorted 
                     if (current_time - a['published']).total_seconds() <= 3600]
        sentiment_1h = np.mean([a['sentiment'] for a in recent_1h]) if recent_1h else avg_sentiment
        
        recent_4h = [a for a in articles_sorted 
                     if (current_time - a['published']).total_seconds() <= 14400]
        sentiment_4h = np.mean([a['sentiment'] for a in recent_4h]) if recent_4h else avg_sentiment
        
        sentiment_momentum = sentiment_1h - sentiment_4h
        sentiment_volatility = np.std(sentiments[:min(10, len(sentiments))]) if len(sentiments) > 1 else 0
        
        bull_count = sum(1 for a in articles_sorted if a['sentiment'] > 0.1)
        bear_count = sum(1 for a in articles_sorted if a['sentiment'] < -0.1)
        bull_bear_ratio = np.log((bull_count + 1) / (bear_count + 1))
        
        article_volume = len(articles_sorted)
        volume_penalty = min(1.0, article_volume / 5.0)
        overall_confidence = np.mean([a['confidence'] for a in articles]) * volume_penalty
        
        return {
            'ticker': ticker,
            'timestamp': current_time,
            'sentiment_score': avg_sentiment,
            'sentiment_1h': sentiment_1h,
            'sentiment_4h': sentiment_4h,
            'sentiment_momentum': sentiment_momentum,
            'sentiment_volatility': sentiment_volatility,
            'article_count': article_volume,
            'volume_trend': volume_trend,
            'bull_bear_ratio': bull_bear_ratio,
            'confidence': overall_confidence,
            'source_diversity': len(set(a['source'] for a in articles_sorted)),
            'market_mood': 1 if avg_sentiment > 0 else -1,
            'sentiment_strength': abs(avg_sentiment),
            'recent_sentiments': sentiments[:20]
        }