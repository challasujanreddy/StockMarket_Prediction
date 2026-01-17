import hashlib
import json
import redis
import os
from typing import Optional, Dict, List, Tuple
from datetime import datetime

class SentimentCache:
    """
    Redis-based caching for sentiment analysis results.
    Fallbacks to a local dictionary if Redis is unavailable.
    """
    
    def __init__(self, host='localhost', port=6379, db=0, ttl_hours=24):
        self.enabled = False
        self.local_cache = {}  # In-memory fallback
        self.ttl_seconds = ttl_hours * 3600
        
        # Try connecting to Redis
        try:
            self.redis_client = redis.Redis(
                host=host, 
                port=port, 
                db=db,
                decode_responses=True
            )
            self.redis_client.ping()
            self.enabled = True
            print("✅ Redis cache connected")
        except:
            print("⚠️ Redis not available, using local dictionary cache")
            self.enabled = False

    def _generate_key(self, text: str) -> str:
        """Generate unique cache key from text content"""
        # Create a consistent hash of the text
        return hashlib.md5(text.encode('utf-8')).hexdigest()

    def get_cached_sentiments(self, texts: List[str]) -> Tuple[Dict[int, Dict], List[int]]:
        """
        Batch retrieval of cached sentiments.
        
        Args:
            texts: List of text strings to analyze
            
        Returns:
            Tuple containing:
            1. Dictionary of {original_index: sentiment_result} for cached items
            2. List of indices that were NOT found in cache (need processing)
        """
        cached_results = {}
        indices_to_process = []
        
        for idx, text in enumerate(texts):
            key = self._generate_key(text)
            result = None
            
            if self.enabled:
                try:
                    cached_json = self.redis_client.get(f"sentiment:{key}")
                    if cached_json:
                        result = json.loads(cached_json)
                except Exception:
                    pass
            else:
                # Fallback to local memory cache
                result = self.local_cache.get(key)
                
            if result:
                cached_results[idx] = result
            else:
                indices_to_process.append(idx)
                
        return cached_results, indices_to_process

    def update_cache(self, text: str, result: Dict):
        """Update cache for a single item"""
        key = self._generate_key(text)
        
        if self.enabled:
            try:
                self.redis_client.setex(
                    f"sentiment:{key}",
                    self.ttl_seconds,
                    json.dumps(result)
                )
            except Exception as e:
                print(f"Cache set error: {e}")
        else:
            self.local_cache[key] = result

    def save_cache(self):
        """
        For Redis, this is a no-op (data is saved instantly).
        For file-based systems, this would write to disk.
        """
        pass