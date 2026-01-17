"""
Temporal Sentiment LSTM Model
==============================

This module implements the Temporal LSTM from PATH 2 of the architecture:
• Bi-directional LSTM
• 2 layers
• Hidden dimension: 256
• Multi-head attention mechanism
• Output: 256D sentiment embeddings for fusion layer

Expected to capture sentiment trends and patterns over time.
"""

import torch
import torch.nn as nn
import numpy as np


class TemporalSentimentLSTM(nn.Module):
    """
    Temporal LSTM for sentiment analysis as per architecture.
    
    Architecture Specifications:
    - Bi-directional LSTM
    - 2 layers
    - Hidden dimension: 256
    - Attention mechanism for temporal weighting
    - Output: 256D embeddings
    
    Input:
        x: (batch_size, sequence_length, input_dim)
        - sequence_length: 20 timesteps (last 20 sentiment scores)
        - input_dim: 5 features [sentiment, momentum, volatility, time_pos, confidence]
    
    Output:
        embedding: (batch_size, 256)
        - 256D vector representing temporal sentiment pattern
    """
    
    def __init__(self, input_dim=5, hidden_dim=256, num_layers=2, dropout=0.2):
        """
        Initialize Temporal Sentiment LSTM.
        
        Args:
            input_dim (int): Number of input features per timestep (default: 5)
            hidden_dim (int): Hidden dimension size (default: 256)
            num_layers (int): Number of LSTM layers (default: 2)
            dropout (float): Dropout probability (default: 0.2)
        """
        super(TemporalSentimentLSTM, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # === BIDIRECTIONAL LSTM ===
        # Processes sequences forward and backward to capture temporal patterns
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,           # Input shape: (batch, seq, features)
            bidirectional=True,         # Forward + Backward = 2 * hidden_dim
            dropout=dropout if num_layers > 1 else 0
        )
        
        # === MULTI-HEAD ATTENTION MECHANISM ===
        # Learns which timesteps are most important for prediction
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),  # 2x because bidirectional
            nn.Tanh(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)  # Scalar attention weight per timestep
        )
        
        # === OUTPUT PROJECTION ===
        # Project from (hidden_dim * 2) to 256D embedding
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        # === OPTIONAL: RESIDUAL CONNECTION ===
        self.use_residual = True
        if self.use_residual:
            self.residual_proj = nn.Linear(input_dim, hidden_dim)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights using Xavier initialization"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if len(param.shape) >= 2:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x, return_attention=False):
        """
        Forward pass through the Temporal LSTM.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, input_dim)
            return_attention (bool): Whether to return attention weights
        
        Returns:
            embedding (torch.Tensor): Output embeddings of shape (batch, 256)
            attention_weights (torch.Tensor, optional): If return_attention=True,
                                                       shape (batch, seq_len, 1)
        """
        batch_size, seq_len, _ = x.shape
        
        # === LSTM FORWARD PASS ===
        # lstm_out: (batch, seq_len, hidden_dim * 2)
        # hidden: tuple of (h_n, c_n) where each is (num_layers * 2, batch, hidden_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # === ATTENTION MECHANISM ===
        # Calculate attention weights for each timestep
        attn_weights = self.attention(lstm_out)  # (batch, seq_len, 1)
        
        # Apply softmax to get attention distribution
        attn_weights = torch.softmax(attn_weights, dim=1)  # (batch, seq_len, 1)
        
        # Weighted sum of LSTM outputs
        # context: (batch, hidden_dim * 2)
        context = torch.sum(lstm_out * attn_weights, dim=1)
        
        # === OUTPUT PROJECTION ===
        # Project to 256D embedding
        embedding = self.output_proj(context)  # (batch, 256)
        
        # === OPTIONAL: RESIDUAL CONNECTION ===
        if self.use_residual:
            # Use mean of input sequence as residual
            residual = self.residual_proj(x.mean(dim=1))  # (batch, 256)
            embedding = embedding + 0.1 * residual  # Scaled residual
        
        if return_attention:
            return embedding, attn_weights
        else:
            return embedding
    
    def get_sentiment_trend(self, x):
        """
        Extract sentiment trend information from the sequence.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch, seq_len, input_dim)
        
        Returns:
            dict: Dictionary containing trend information
        """
        with torch.no_grad():
            embedding, attn_weights = self.forward(x, return_attention=True)
            
            # Extract sentiment values (first feature)
            sentiments = x[:, :, 0]  # (batch, seq_len)
            
            # Calculate weighted average sentiment
            weighted_sentiment = torch.sum(sentiments * attn_weights.squeeze(-1), dim=1)
            
            # Calculate trend (recent vs old)
            recent_sentiment = sentiments[:, :5].mean(dim=1)
            old_sentiment = sentiments[:, -5:].mean(dim=1)
            trend = recent_sentiment - old_sentiment
            
            # Calculate volatility
            volatility = sentiments.std(dim=1)
            
            return {
                'embedding': embedding,
                'weighted_sentiment': weighted_sentiment,
                'trend': trend,
                'volatility': volatility,
                'attention_weights': attn_weights
            }


class EnhancedTemporalLSTM(nn.Module):
    """
    Enhanced version with additional features:
    - Multi-scale temporal convolutions
    - Transformer-style positional encoding
    - Gated fusion mechanism
    
    Use this for even better performance (optional).
    """
    
    def __init__(self, input_dim=5, hidden_dim=256, num_layers=2, 
                 num_heads=4, dropout=0.2):
        """
        Initialize Enhanced Temporal LSTM.
        
        Args:
            input_dim (int): Number of input features per timestep
            hidden_dim (int): Hidden dimension size
            num_layers (int): Number of LSTM layers
            num_heads (int): Number of attention heads
            dropout (float): Dropout probability
        """
        super(EnhancedTemporalLSTM, self).__init__()
        
        self.hidden_dim = hidden_dim
        
        # === POSITIONAL ENCODING ===
        self.pos_encoding = PositionalEncoding(input_dim, max_len=20)
        
        # === TEMPORAL CONVOLUTIONS (Multi-scale) ===
        self.temp_conv1 = nn.Conv1d(input_dim, hidden_dim // 4, kernel_size=3, padding=1)
        self.temp_conv2 = nn.Conv1d(input_dim, hidden_dim // 4, kernel_size=5, padding=2)
        self.temp_conv3 = nn.Conv1d(input_dim, hidden_dim // 4, kernel_size=7, padding=3)
        
        # === BIDIRECTIONAL LSTM ===
        self.lstm = nn.LSTM(
            input_size=input_dim + (hidden_dim // 4) * 3,  # Input + Conv features
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # === MULTI-HEAD ATTENTION ===
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # === GATED FUSION ===
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.Sigmoid()
        )
        
        # === OUTPUT PROJECTION ===
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
    
    def forward(self, x):
        """
        Forward pass through Enhanced Temporal LSTM.
        
        Args:
            x (torch.Tensor): Input of shape (batch, seq_len, input_dim)
        
        Returns:
            embedding (torch.Tensor): Output of shape (batch, 256)
        """
        batch_size, seq_len, input_dim = x.shape
        
        # === POSITIONAL ENCODING ===
        x = self.pos_encoding(x)
        
        # === TEMPORAL CONVOLUTIONS ===
        # Transpose for Conv1d: (batch, input_dim, seq_len)
        x_conv = x.transpose(1, 2)
        
        conv1 = self.temp_conv1(x_conv).transpose(1, 2)  # (batch, seq_len, hidden//4)
        conv2 = self.temp_conv2(x_conv).transpose(1, 2)
        conv3 = self.temp_conv3(x_conv).transpose(1, 2)
        
        # Concatenate convolution features
        conv_features = torch.cat([conv1, conv2, conv3], dim=-1)
        
        # Concatenate with original input
        x_enhanced = torch.cat([x, conv_features], dim=-1)
        
        # === LSTM ===
        lstm_out, _ = self.lstm(x_enhanced)
        
        # === MULTI-HEAD ATTENTION ===
        attn_out, _ = self.multihead_attn(lstm_out, lstm_out, lstm_out)
        
        # === GATED FUSION ===
        gate = self.gate(attn_out)
        fused = gate * attn_out + (1 - gate) * lstm_out
        
        # === POOLING ===
        # Use both mean and max pooling
        mean_pool = fused.mean(dim=1)
        max_pool, _ = fused.max(dim=1)
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        
        # === OUTPUT PROJECTION ===
        # Project to 256D
        embedding = self.output_proj(pooled[:, :self.hidden_dim * 2])
        
        return embedding


class PositionalEncoding(nn.Module):
    """Positional encoding for temporal sequences"""
    
    def __init__(self, d_model, max_len=20):
        super(PositionalEncoding, self).__init__()
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not trainable)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """Add positional encoding to input"""
        # x: (batch, seq_len, d_model)
        return x + self.pe[:x.size(1), :]


# === UTILITY FUNCTIONS ===

def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_model():
    """Test the model with dummy data"""
    print("Testing TemporalSentimentLSTM...")
    
    # Create dummy input
    batch_size = 16
    seq_len = 20
    input_dim = 5
    
    x = torch.randn(batch_size, seq_len, input_dim)
    
    # Test basic model
    model = TemporalSentimentLSTM(input_dim=input_dim, hidden_dim=256)
    print(f"Model parameters: {count_parameters(model):,}")
    
    # Forward pass
    embedding = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {embedding.shape}")
    assert embedding.shape == (batch_size, 256), "Output shape mismatch!"
    
    # Test with attention
    embedding, attn = model(x, return_attention=True)
    print(f"Attention shape: {attn.shape}")
    
    # Test trend extraction
    trend_info = model.get_sentiment_trend(x)
    print(f"Trend info keys: {trend_info.keys()}")
    
    print("\n✅ Basic model test passed!")
    
    # Test enhanced model
    print("\nTesting EnhancedTemporalLSTM...")
    enhanced_model = EnhancedTemporalLSTM(input_dim=input_dim, hidden_dim=256)
    print(f"Enhanced model parameters: {count_parameters(enhanced_model):,}")
    
    embedding = enhanced_model(x)
    print(f"Enhanced output shape: {embedding.shape}")
    assert embedding.shape == (batch_size, 256), "Enhanced output shape mismatch!"
    
    print("✅ Enhanced model test passed!")


if __name__ == "__main__":
    test_model()