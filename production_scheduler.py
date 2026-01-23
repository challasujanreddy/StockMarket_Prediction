import schedule
import time
import logging
import sys
import subprocess
import os
from datetime import datetime

# --- LOGGING SETUP ---
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/scheduler.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("SCHEDULER")

def run_sentiment_task():
    """Runs the sentiment pipeline for the last 4 hours (0.17 days)"""
    logger.info("------------------------------------------------")
    logger.info("📡 STARTING HOURLY SENTIMENT COLLECTION")
    try:
        # We run it as a subprocess to keep memory clean
        # --days 0.2 covers the last ~5 hours to ensure we don't miss anything
        cmd = [sys.executable, "optimized_sentiment_pipeline.py", "--days", "0.2"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("✅ Sentiment Pipeline Finished Successfully")
            # Optional: Log the last few lines of output
            lines = result.stdout.strip().split('\n')
            if lines:
                logger.info(f"   Output: {lines[-1]}")
            return True
        else:
            logger.error("❌ Sentiment Pipeline Failed")
            logger.error(result.stderr)
            return False
            
    except Exception as e:
        logger.error(f"❌ Execution Error: {e}")
        return False

def run_fusion_task():
    """Runs the Fusion Trading System to generate signals"""
    logger.info("🧠 STARTING FUSION PREDICTION")
    try:
        cmd = [sys.executable, "fusion_trading_system.py"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            logger.info("✅ Fusion System Finished Successfully")
            
            # Print the table to the scheduler log
            output_lines = result.stdout.split('\n')
            table_start = False
            for line in output_lines:
                if "TICKER" in line: table_start = True
                if table_start:
                    logger.info(line)
                    
            logger.info("💾 Signals saved to data/ folder")
        else:
            logger.error("❌ Fusion System Failed")
            logger.error(result.stderr)
            
    except Exception as e:
        logger.error(f"❌ Execution Error: {e}")

def job_cycle():
    """The Main Hourly Job"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    logger.info(f"\n🚀 JOB START: {timestamp}")
    
    # 1. Run Sentiment (Get the News)
    # We ignore the return value; even if news fails, we want to run Technicals
    run_sentiment_task()
    
    # 2. Run Fusion (Get the Prediction)
    run_fusion_task()
    
    logger.info(f"💤 JOB COMPLETE. Waiting for next hour...\n")

def start_scheduler():
    logger.info("🕒 SCHEDULER INITIALIZED")
    logger.info("   - Task: Sentiment + Fusion")
    logger.info("   - Interval: Every 1 Hour")
    
    # Run once immediately on startup so you don't have to wait an hour to see if it works
    job_cycle()
    
    # Schedule execution every hour at minute 00
    schedule.every().hour.at(":00").do(job_cycle)
    
    while True:
        schedule.run_pending()
        time.sleep(60)

if __name__ == "__main__":
    start_scheduler()