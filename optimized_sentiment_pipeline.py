import os
import sys
import time
import logging
import pandas as pd
import re
from datetime import datetime
import concurrent.futures

# --- Import your specific Utils ---
from utils.finbert_batch import BatchFinBERT
from utils.feature_engineer import SentimentFeatureEngineer
from utils.sentiment_cache import SentimentCache

# --- Import your Sources ---
try:
    from sources import (
        cnbc, ft, google_news_business, investing, 
        marketwatch, moneycontrol, reddit, # nasdaq, (Disabled due to timeouts)
        reuters_feeds, theblock
    )
    SOURCES_MODULES = [
        cnbc, ft, google_news_business, investing, 
        marketwatch, moneycontrol, reddit, # nasdaq, 
        reuters_feeds, theblock
    ]
except ImportError as e:
    print(f"❌ Error importing sources: {e}")
    SOURCES_MODULES = []

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def collect_real_news(days=1):
    """
    Iterates through all configured source modules and fetches articles.
    """
    all_articles = []
    
    def fetch_from_module(module):
        source_name = module.__name__.split('.')[-1]
        items = []
        try:
            # Call the fetch_items function
            for item in module.fetch_items(days=days):
                if item.get('title') or item.get('summary'):
                    items.append(item)
            logger.info(f"   > {source_name}: Found {len(items)} items")
            return items
        except Exception as e:
            logger.error(f"   > {source_name} failed: {e}")
            return []

    logger.info(f"📡 Polling {len(SOURCES_MODULES)} sources (Parallel)...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        results = executor.map(fetch_from_module, SOURCES_MODULES)
        
    for res in results:
        all_articles.extend(res)
        
    logger.info(f"✅ Total articles collected: {len(all_articles)}")
    return pd.DataFrame(all_articles)

def main():
    logger.info("======================================================================")
    logger.info(f"🕐 OPTIMIZED SENTIMENT PIPELINE - {datetime.now().strftime('%Y%m%d_%H%M')}")
    logger.info("======================================================================")

    # 1. SETUP
    cache = SentimentCache()
    
    try:
        model = BatchFinBERT(
            model_name="ProsusAI/finbert", 
            batch_size=32
        )
    except Exception as e:
        logger.critical(f"Failed to load FinBERT: {e}")
        return

    # 2. COLLECT DATA
    logger.info("\n📡 Step 1: Collecting real data from sources...")
    
    if not SOURCES_MODULES:
        logger.warning("⚠️ No source modules loaded. Please check your 'sources' folder.")
        df = pd.DataFrame()
    else:
        df = collect_real_news(days=1)

    if df.empty:
        logger.warning("⚠️ No articles found! Check internet connection or source parsers.")
        return

    # 3. PREPROCESSING
    logger.info("\n🔧 Step 2: Preprocessing texts...")
    df['text_to_analyze'] = df['summary'].fillna('') + " " + df['title'].fillna('')
    df['text_to_analyze'] = df['text_to_analyze'].str.strip()
    
    initial_count = len(df)
    df.drop_duplicates(subset=['text_to_analyze'], inplace=True)
    logger.info(f"   Dropped {initial_count - len(df)} duplicates")

    # 4. SENTIMENT ANALYSIS
    logger.info("\n🧠 Step 3: Running Sentiment Analysis...")
    
    texts = df['text_to_analyze'].tolist()
    cached_results, indices_to_process = cache.get_cached_sentiments(texts)
    
    logger.info(f"   ⚡ Processing {len(indices_to_process)} new articles ({len(cached_results)} cached)")
    
    if indices_to_process:
        texts_to_process = [texts[i] for i in indices_to_process]
        
        # Analyze sentiment
        new_results = model.analyze_batch(texts_to_process)
        
        final_results = [None] * len(texts)
        
        for idx, res in cached_results.items():
            final_results[idx] = res
            
        for i, res in enumerate(new_results):
            original_idx = indices_to_process[i]
            final_results[original_idx] = res
            cache.update_cache(texts[original_idx], res)
            
        cache.save_cache()
    else:
        final_results = [cached_results[i] for i in range(len(texts))]

    df['sentiment_score'] = [r['sentiment_score'] for r in final_results]
    df['sentiment_label'] = [r['sentiment_label'] for r in final_results]
    df['sentiment_confidence'] = [r.get('sentiment_confidence', 0.5) for r in final_results]
    
    # 5. FEATURE ENGINEERING & TICKER MAPPING
    logger.info("\n📊 Step 4: Engineering Features...")
    
    # --- DEFINE WATCHLIST (Matched to Technical Analysis Universe) ---
    # We define specific keywords for major companies to ensure we catch "Apple" for "AAPL"
    WATCHLIST = {
        # US MEGA
        'AAPL': ['Apple', 'AAPL', 'iPhone', 'MacBook', 'Tim Cook'],
        'MSFT': ['Microsoft', 'MSFT', 'Windows', 'Azure', 'Satya Nadella', 'Copilot'],
        'GOOGL': ['Google', 'Alphabet', 'GOOGL', 'GOOG', 'YouTube', 'Sundar Pichai', 'Gemini'],
        'AMZN': ['Amazon', 'AMZN', 'AWS', 'Prime', 'Andy Jassy'],
        'NVDA': ['Nvidia', 'NVDA', 'Jensen Huang', 'GPU', 'Blackwell'],
        'META': ['Meta', 'Facebook', 'Instagram', 'WhatsApp', 'Zuckerberg'],
        'TSLA': ['Tesla', 'TSLA', 'Musk', 'Cybertruck', 'Model 3', 'Model Y'],
        
        # US LARGE (Selected keywords)
        'JPM': ['JPMorgan', 'JPM', 'Jamie Dimon'],
        'V':   ['Visa', 'Visa Inc'], # Careful with 'V'
        'WMT': ['Walmart', 'WMT'],
        'DIS': ['Disney', 'DIS', 'Bob Iger'],
        'T':   ['AT&T'], # Careful with 'T'
        
        # TECH
        'UBER': ['Uber', 'UBER'],
        'SHOP': ['Shopify', 'SHOP'],
        
        # COMMODITIES
        'GLD': ['Gold', 'GLD', 'Bullion'],
        'SLV': ['Silver', 'SLV'],
        'USO': ['Oil', 'Crude', 'WTI', 'Brent', 'USO'],
        
        # CRYPTO PROXY (Since you have TheBlock source)
        'BTC': ['Bitcoin', 'BTC', 'Crypto'],
        'ETH': ['Ethereum', 'ETH']
    }

    # --- ADD REMAINING TICKERS FROM YOUR TECHNICAL UNIVERSE ---
    # These are added with the ticker symbol itself as the keyword
    TECHNICAL_UNIVERSE = [
        'JNJ', 'UNH', 'HD', 'MA', 'BAC', 'PG', 'XOM', 'CVX', 'MRK', 'ABBV', 'COST', 'PEP', 'KO', 'CSCO', 'VZ', # Large
        'AMD', 'INTC', 'NFLX', 'CRM', 'ADBE', 'PYPL', 'QCOM', 'TXN', 'LOW', 'CAT', 'DE', 'GS', 'MS', 'AXP', 'BLK', 'C', 'WFC', 'USB', 'PNC', 'TFC', # Mid
        'ORCL', 'IBM', 'NOW', 'ZM', 'SNAP', 'PINS', # Tech
        'SPY', 'QQQ', 'IWM', 'DIA', 'VTI', 'VOO', 'VTV', 'VUG', 'IVV', 'IJH', # ETFs
        'XLF', 'XLK', 'XLE', 'XLV', 'XLI', 'XLY', 'XLP', 'XLU', 'XLB', 'XLRE', # Sectors
        'TLT', 'IEF', 'SHY', 'BND', 'AGG' # Bonds
    ]

    for ticker in TECHNICAL_UNIVERSE:
        if ticker not in WATCHLIST:
            WATCHLIST[ticker] = [ticker]

    def match_tickers(text):
        """
        Scans text for keywords. Uses Regex word boundaries (\b) 
        to prevent partial matches (e.g., preventing 'T' matching 'The').
        """
        found = set()
        text_lower = str(text).lower()
        
        for ticker, keywords in WATCHLIST.items():
            for kw in keywords:
                # Escape special regex chars if any (like + or &)
                kw_esc = re.escape(kw.lower())
                # \b ensures we match "Apple" but not "Pineapple"
                # For very short tickers (1-2 chars), word boundaries are strictly enforced.
                if re.search(r'\b' + kw_esc + r'\b', text_lower):
                    found.add(ticker)
                    break # Found this ticker, move to next ticker
        
        # If no specific company found, mark as General Market (SPY)
        if not found:
            found.add('SPY') 
            
        return list(found)

    logger.info("   🔍 Mapping articles to technical universe...")
    # Apply the matching function
    df['tickers'] = df['text_to_analyze'].apply(match_tickers)
    
    # --- END TICKER MAPPING ---

    engineer = SentimentFeatureEngineer()
    
    if 'source' not in df.columns:
        df['source'] = 'unknown'

    agg_df = engineer.create_features(df)

    if agg_df.empty:
        logger.warning("   ⚠️ No aggregate features created. Check ticker extraction logic.")
    else:
        logger.info(f"   Created features for {len(agg_df)} tickers")

    # 6. SAVE
    logger.info("\n💾 Step 5: Saving Outputs...")
    os.makedirs('data', exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save raw articles
    raw_path = f"data/real_news_raw_{timestamp}.csv"
    df.to_csv(raw_path, index=False)
    logger.info(f"   Saved raw data: {raw_path}")
    
    # Save aggregated features (ready for LSTM)
    if not agg_df.empty:
        feat_path = f"data/market_features_{timestamp}.csv"
        agg_df.to_csv(feat_path, index=False)
        logger.info(f"   Saved market features: {feat_path}")

    logger.info(f"\n✅ COMPLETE. Analyzed {len(df)} articles.")

if __name__ == "__main__":
    main()