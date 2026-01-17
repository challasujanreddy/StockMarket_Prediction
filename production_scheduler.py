import schedule
import time
import logging
import os
from datetime import datetime
from optimized_sentiment_pipeline import OptimizedSentimentPipeline

# Setup logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/sentiment_hourly.log'),
        logging.StreamHandler()
    ]
)

class ProductionScheduler:
    """Production-ready hourly scheduler with error handling"""
    
    def __init__(self):
        self.pipeline = OptimizedSentimentPipeline(
            use_cache=True,
            batch_size=64
        )
        self.consecutive_failures = 0
        self.max_failures = 3
    
    def run_hourly_job(self):
        """Run hourly sentiment analysis with error handling"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        logging.info(f"\n{'='*70}")
        logging.info(f"🚀 HOURLY JOB START - {timestamp}")
        logging.info(f"{'='*70}")
        
        try:
            # Run pipeline (last 4 hours of data)
            result = self.pipeline.run_hourly(days_back=0.167)
            
            if result and result['embeddings'] is not None:
                n_tickers = len(result['embeddings'])
                logging.info(f"✅ SUCCESS: Generated {n_tickers} embeddings")
                
                # Reset failure counter
                self.consecutive_failures = 0
                
                # Optional: Upload to cloud storage for Kaggle access
                # self._upload_to_cloud(result['files'])
                
                # Optional: Trigger technical model
                # self._trigger_technical_model(result['files']['latest'])
                
            else:
                logging.warning("⚠️ Pipeline returned no results")
                self.consecutive_failures += 1
        
        except Exception as e:
            logging.error(f"❌ Pipeline error: {e}", exc_info=True)
            self.consecutive_failures += 1
        
        # Check failure threshold
        if self.consecutive_failures >= self.max_failures:
            logging.critical(f"🚨 {self.consecutive_failures} consecutive failures! Alerting...")
            # self._send_alert()
        
        logging.info(f"{'='*70}\n")
    
    def start(self):
        """Start the scheduler"""
        logging.info("🚀 Starting Production Scheduler")
        logging.info("⏰ Schedule: Every hour")
        logging.info(f"📊 Output: 256D embeddings for PATH 3 fusion")
        
        # Run immediately
        self.run_hourly_job()
        
        # Schedule hourly runs
        schedule.every(1).hours.do(self.run_hourly_job)
        
        # Keep running
        while True:
            schedule.run_pending()
            time.sleep(60)


if __name__ == "__main__":
    scheduler = ProductionScheduler()
    scheduler.start()