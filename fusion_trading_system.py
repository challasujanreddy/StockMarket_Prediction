import os
import sys
import time
import json
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import yfinance as yf
import pickle
import glob
from datetime import datetime, timedelta
from sklearn.preprocessing import RobustScaler

# --- LOGGING SETUP ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("FUSION_SYSTEM")

# =============================================================================
# 1. MODEL ARCHITECTURE
# =============================================================================

class SqueezeExcite(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    def forward(self, x):
        weights = self.fc(x.mean(dim=1))
        return x * weights.unsqueeze(1)

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, dropout=0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=kernel//2),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel, padding=kernel//2),
            nn.BatchNorm1d(out_ch),
        )
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.se = SqueezeExcite(out_ch)
        
    def forward(self, x):
        out = self.conv(x) + self.shortcut(x)
        out = out.transpose(1, 2)
        out = self.se(out)
        out = out.transpose(1, 2)
        return F.gelu(out)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        self.pe = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TradingModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=384, num_layers=4, dropout=0.25):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5)
        )
        self.conv1 = ResidualBlock(hidden_dim, hidden_dim, kernel=3, dropout=dropout)
        self.conv2 = ResidualBlock(hidden_dim, hidden_dim, kernel=5, dropout=dropout)
        self.conv3 = ResidualBlock(hidden_dim, hidden_dim, kernel=7, dropout=dropout)
        self.pool = nn.AdaptiveAvgPool1d(30)
        self.pos_enc = PositionalEncoding(hidden_dim, max_len=60)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim // 2, num_layers, batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, dim_feedforward=hidden_dim * 4, dropout=dropout, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=dropout, batch_first=True)
        fusion_dim = hidden_dim * 3
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 3)
        )
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_enc(x)
        x_cnn = x.transpose(1, 2)
        x_cnn = self.conv1(x_cnn)
        x_cnn = self.conv2(x_cnn)
        x_cnn = self.conv3(x_cnn)
        x_cnn = self.pool(x_cnn).transpose(1, 2)
        lstm_out, _ = self.lstm(x_cnn)
        trans_out = self.transformer(x_cnn)
        attn_out, _ = self.cross_attention(lstm_out, trans_out, trans_out)
        lstm_pool = torch.cat([lstm_out.mean(dim=1), lstm_out.max(dim=1)[0]], dim=-1)[:, :self.hidden_dim]
        trans_pool = torch.cat([trans_out.mean(dim=1), trans_out.max(dim=1)[0]], dim=-1)[:, :self.hidden_dim]
        attn_pool = attn_out.mean(dim=1)
        fused = torch.cat([lstm_pool, trans_pool, attn_pool], dim=-1)
        logits = self.classifier(fused) / self.temperature.clamp(min=0.1)
        return logits

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================

class TechnicalIndicators:
    @staticmethod
    def sma(data, period): return data.rolling(window=period, min_periods=1).mean()
    @staticmethod
    def ema(data, period): return data.ewm(span=period, adjust=False, min_periods=1).mean()
    @staticmethod
    def rsi(data, period=14):
        delta = data.diff()
        gain = delta.clip(lower=0).rolling(window=period, min_periods=1).mean()
        loss = (-delta.clip(upper=0)).rolling(window=period, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))
    @staticmethod
    def macd(data, fast=12, slow=26, signal=9):
        ema_fast = TechnicalIndicators.ema(data, fast)
        ema_slow = TechnicalIndicators.ema(data, slow)
        macd = ema_fast - ema_slow
        sig = TechnicalIndicators.ema(macd, signal)
        return {'macd': macd, 'signal': sig, 'histogram': macd - sig}
    @staticmethod
    def bollinger_bands(data, period=20, std_dev=2):
        sma = TechnicalIndicators.sma(data, period)
        std = data.rolling(window=period, min_periods=1).std()
        return {'upper': sma + (std * std_dev), 'middle': sma, 'lower': sma - (std * std_dev)}
    @staticmethod
    def atr(high, low, close, period=14):
        tr = pd.concat([high-low, (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
        return tr.rolling(window=period, min_periods=1).mean()
    @staticmethod
    def stochastic(high, low, close, period=14):
        lowest = low.rolling(window=period, min_periods=1).min()
        highest = high.rolling(window=period, min_periods=1).max()
        k = 100 * ((close - lowest) / (highest - lowest + 1e-10))
        d = k.rolling(window=3, min_periods=1).mean()
        return {'k': k, 'd': d}
    @staticmethod
    def williams_r(high, low, close, period=14):
        highest = high.rolling(window=period, min_periods=1).max()
        lowest = low.rolling(window=period, min_periods=1).min()
        return -100 * ((highest - close) / (highest - lowest + 1e-10))
    @staticmethod
    def mfi(high, low, close, volume, period=14):
        tp = (high + low + close) / 3
        mf = tp * volume
        pos = mf.where(tp.diff() > 0, 0).rolling(period).sum()
        neg = mf.where(tp.diff() < 0, 0).rolling(period).sum()
        return 100 - (100 / (1 + pos / (neg + 1e-10)))
    @staticmethod
    def obv(close, volume): return (np.sign(close.diff()) * volume).cumsum()
    @staticmethod
    def vwap(high, low, close, volume): return ((high+low+close)/3 * volume).cumsum() / (volume.cumsum() + 1e-10)

class FeatureEngineer:
    def create_features(self, df):
        df = df.copy()
        try:
            df['returns'] = df['Close'].pct_change()
            df['log_returns'] = np.log(df['Close'] / df['Close'].shift(1))
            for p in [2, 5, 10, 20]: df[f'return_{p}d'] = df['Close'].pct_change(p)
            df['hl_ratio'] = (df['High'] - df['Low']) / (df['Close'] + 1e-10)
            df['co_ratio'] = (df['Close'] - df['Open']) / (df['Open'] + 1e-10)
            df['gap'] = df['Open'] / df['Close'].shift(1) - 1
            for p in [5, 10, 20, 50]:
                df[f'sma_{p}'] = TechnicalIndicators.sma(df['Close'], p)
                df[f'ema_{p}'] = TechnicalIndicators.ema(df['Close'], p)
                df[f'price_to_sma_{p}'] = df['Close'] / (df[f'sma_{p}'] + 1e-10)
            df['rsi_14'] = TechnicalIndicators.rsi(df['Close'], 14)
            df['rsi_7'] = TechnicalIndicators.rsi(df['Close'], 7)
            macd = TechnicalIndicators.macd(df['Close'])
            df['macd'], df['macd_signal'], df['macd_hist'] = macd['macd'], macd['signal'], macd['histogram']
            bb = TechnicalIndicators.bollinger_bands(df['Close'])
            df['bb_width'] = (bb['upper'] - bb['lower']) / (bb['middle'] + 1e-10)
            df['bb_position'] = (df['Close'] - bb['lower']) / (bb['upper'] - bb['lower'] + 1e-10)
            df['atr'] = TechnicalIndicators.atr(df['High'], df['Low'], df['Close'])
            df['atr_ratio'] = df['atr'] / (df['Close'] + 1e-10)
            stoch = TechnicalIndicators.stochastic(df['High'], df['Low'], df['Close'])
            df['stoch_k'], df['stoch_d'] = stoch['k'], stoch['d']
            df['williams_r'] = TechnicalIndicators.williams_r(df['High'], df['Low'], df['Close'])
            if 'Volume' in df.columns:
                df['mfi'] = TechnicalIndicators.mfi(df['High'], df['Low'], df['Close'], df['Volume'])
                df['obv'] = TechnicalIndicators.obv(df['Close'], df['Volume'])
                df['vwap'] = TechnicalIndicators.vwap(df['High'], df['Low'], df['Close'], df['Volume'])
                for p in [5, 10, 20]:
                    df[f'volume_ma_{p}'] = df['Volume'].rolling(p).mean()
                    df[f'volume_ratio_{p}'] = df['Volume'] / (df[f'volume_ma_{p}'] + 1e-10)
            df['volatility_10'] = df['returns'].rolling(10).std()
            df['volatility_20'] = df['returns'].rolling(20).std()
            df['trend_5_20'] = (df['sma_5'] - df['sma_20']) / (df['Close'] + 1e-10)
            df['trend_10_50'] = (df['sma_10'] - df['sma_50']) / (df['Close'] + 1e-10)
            for p in [5, 10, 20]: df[f'momentum_{p}'] = df['Close'] / df['Close'].shift(p) - 1
        except Exception as e:
            return pd.DataFrame()
        return df.replace([np.inf, -np.inf], np.nan).ffill().bfill()

# =============================================================================
# 3. FUSION SYSTEM CORE
# =============================================================================

class FusionTradingSystem:
    def __init__(self, model_path='complete_model_v17.pth', scaler_path='scaler.pkl', thresholds_path='thresholds.json'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"🚀 Initializing Fusion System on {self.device}")
        
        # 1. Load Scaler
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"❌ Scaler not found at {scaler_path}. Please move 'scaler.pkl' to the root folder.")
        
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        logger.info("✅ Scaler loaded")

        # 2. Load Thresholds
        if not os.path.exists(thresholds_path):
            logger.warning(f"⚠️ Thresholds file not found at {thresholds_path}. Using default [0.33, 0.33, 0.33].")
            self.thresholds = [0.33, 0.33, 0.33]
        else:
            with open(thresholds_path, 'r') as f:
                data = json.load(f)
                # Handle dictionary format if present
                if isinstance(data, dict):
                    if 'thresholds' in data:
                        self.thresholds = data['thresholds']
                    elif 'sell_threshold' in data:
                        self.thresholds = [data['sell_threshold'], data['hold_threshold'], data['buy_threshold']]
                    else:
                        self.thresholds = [0.33, 0.33, 0.33]
                else:
                    self.thresholds = data
        logger.info(f"✅ Thresholds loaded: {self.thresholds}")

        # 3. Load Model
        if not os.path.exists(model_path):
             raise FileNotFoundError(f"❌ Model not found at {model_path}. Please move 'complete_model_v17.pth' to the root folder.")

        # FIXED: Initialize with 49 input features to match saved model
        self.model = TradingModel(input_dim=49, hidden_dim=384, num_layers=4, dropout=0.25)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Handle cases where checkpoint is nested
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.to(self.device)
        self.model.eval()
        logger.info("✅ Model loaded")
        
        self.engineer = FeatureEngineer()
        
    def get_latest_sentiment(self):
        """Loads the most recent market_features csv"""
        list_of_files = glob.glob('data/market_features_*.csv') 
        if not list_of_files:
            return None
        latest_file = max(list_of_files, key=os.path.getctime)
        logger.info(f"📖 Loaded Sentiment Data: {latest_file}")
        return pd.read_csv(latest_file)

    def fetch_live_technical(self, ticker):
        """Fetches live candles using yfinance (Simple & Stable)"""
        try:
            # Fetch ~1 year to ensure enough data for MA50
            df = yf.Ticker(ticker).history(period="1y", interval="1d")
            
            if len(df) < 100:
                # Retry with '.NS' suffix for Indian stocks if needed
                return None
                
            return df
        except:
            return None

    def predict(self, ticker, sentiment_row=None):
        # 1. Fetch & Process Technical Data
        df = self.fetch_live_technical(ticker)
        if df is None: return None
        
        df = self.engineer.create_features(df)
        if len(df) < 60: return None
        
        # Prepare Tensor (Last 60 days)
        # Filter only numeric columns used in training
        exclude = ['Open', 'High', 'Low', 'Close', 'Volume', 'Dividends', 'Stock Splits']
        feature_cols = [c for c in df.columns if c not in exclude and df[c].dtype in ['float64', 'float32', 'int64']]
        
        # FIXED: Slice features to match model input_dim (49)
        seq = df[feature_cols].values[-60:]
        if seq.shape[1] > 49:
            seq = seq[:, :49] # Take only the first 49 columns
        
        # Check if we have enough columns (padding if somehow less)
        if seq.shape[1] < 49:
             return None

        # Scale
        try:
            seq_scaled = np.clip(self.scaler.transform(seq), -5, 5).astype(np.float32)
        except Exception as e:
            # Fallback if scaler expects different shape (try-catch safety)
            return None

        tensor = torch.FloatTensor(seq_scaled).unsqueeze(0).to(self.device)
        
        # 2. Technical Prediction
        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0] # [Sell, Hold, Buy]

        # 3. Sentiment Fusion (Late Fusion Logic)
        sentiment_score = 0
        
        if sentiment_row is not None:
            sentiment_score = sentiment_row['sentiment_score'] # -1 to 1
            sentiment_confidence = sentiment_row['confidence'] # 0 to 1
            
            # Impact Factor
            alpha = 0.4 * sentiment_confidence 
            
            # Adjust probabilities
            if sentiment_score > 0:
                probs[2] *= (1 + alpha * sentiment_score)
                probs[0] *= (1 - alpha * sentiment_score)
            else:
                probs[0] *= (1 + alpha * abs(sentiment_score))
                probs[2] *= (1 - alpha * abs(sentiment_score))
                
            # Renormalize
            probs = probs / probs.sum()

        # 4. Final Decision
        t = self.thresholds # [t_sell, t_hold, t_buy]
        
        decision = "HOLD"
        if probs[0] > t[0] and probs[0] > probs[2]: decision = "SELL"
        elif probs[2] > t[2] and probs[2] > probs[0]: decision = "BUY"
        
        return {
            "Ticker": ticker,
            "Decision": decision,
            "Tech_Probs": np.round(probs, 3),
            "Sentiment": round(sentiment_score, 3) if sentiment_row is not None else 0,
            "Confidence": round(np.max(probs), 2)
        }

# =============================================================================
# 4. MAIN EXECUTION
# =============================================================================

def main():
    logger.info("==================================================")
    logger.info("🧠 FUSION TRADING SYSTEM (Tech + Sentiment)")
    logger.info("==================================================")
    
    # Initialize
    try:
        # We assume files are in root directory now
        system = FusionTradingSystem() 
    except FileNotFoundError as e:
        logger.error(str(e))
        return

    # Load Sentiment Data
    sent_df = system.get_latest_sentiment()
    if sent_df is None:
        logger.warning("⚠️ No sentiment data found. Running Technical Only.")
        tickers = ['AAPL', 'MSFT', 'SPY', 'BTC-USD']
    else:
        # Standardize tickers for yfinance (e.g., BTC -> BTC-USD)
        def clean_ticker(t):
            if t in ['BTC', 'ETH', 'SOL']: return f"{t}-USD"
            return t
        
        sent_df['ticker_yf'] = sent_df['ticker'].apply(clean_ticker)
        tickers = sent_df['ticker_yf'].unique()
    
    logger.info(f"🔍 Analyzing {len(tickers)} assets...")
    print("\n" + "="*85)
    print(f"{'TICKER':<10} | {'SENTIMENT':<10} | {'TECH PROBS (S/H/B)':<20} | {'DECISION':<10} | {'CONF':<5}")
    print("="*85)
    
    results = []
    for ticker in tickers:
        # Get sentiment row
        s_row = None
        if sent_df is not None:
            matches = sent_df[sent_df['ticker_yf'] == ticker]
            if not matches.empty:
                s_row = matches.iloc[0]
        
        # Predict
        res = system.predict(ticker, s_row)
        if res:
            results.append(res)
            # Print row
            probs_str = f"{res['Tech_Probs'][0]:.2f}/{res['Tech_Probs'][1]:.2f}/{res['Tech_Probs'][2]:.2f}"
            
            # Colors
            dec = res['Decision']
            color = "\033[93m" # Yellow for HOLD
            if dec == "BUY": color = "\033[92m" # Green
            elif dec == "SELL": color = "\033[91m" # Red
            
            print(f"{res['Ticker']:<10} | {res['Sentiment']:<10} | {probs_str:<20} | {color}{dec:<10}\033[0m | {res['Confidence']:<5}")
            
    print("="*85)
    
    # Save Report
    if results:
        df_res = pd.DataFrame(results)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        df_res.to_csv(f"data/final_trade_signals_{timestamp}.csv", index=False)
        logger.info(f"💾 Saved signals to data/final_trade_signals_{timestamp}.csv")

if __name__ == "__main__":
    main()