# analyze_sentiment_csv.py
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
from tqdm import tqdm
from utils.finbert_local import analyze_sentiment


def analyze_csv(input_csv="data/sentiment_latest.csv", output_csv="data/sentiment_analyzed.csv"):
    df = pd.read_csv(input_csv)
    if "text" not in df.columns:
        raise ValueError("CSV must contain a 'text' column with news content")

    sentiments = []
    scores = []

    for text in tqdm(df["text"].fillna(""), desc="Analyzing Sentiment"):
        if text.strip():
            try:
                label, score = analyze_sentiment(text)
            except Exception as e:
                print(f"Error: {e}")
                label, score = "error", 0.0
        else:
            label, score = "neutral", 0.0
        sentiments.append(label)
        scores.append(score)

    df["sentiment_label"] = sentiments
    df["sentiment_score"] = scores

    df.to_csv(output_csv, index=False)
    print(f"✅ Saved analyzed data to {output_csv}")

if __name__ == "__main__":
    analyze_csv()
