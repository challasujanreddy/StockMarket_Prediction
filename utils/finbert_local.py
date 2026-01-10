# finbert_local.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load FinBERT model (financial sentiment)
MODEL_NAME = "ProsusAI/finbert"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

def analyze_sentiment(text):
    """Run FinBERT locally and return label + score"""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        scores = torch.nn.functional.softmax(outputs.logits, dim=1).cpu().numpy()[0]

    labels = ["negative", "neutral", "positive"]
    max_index = scores.argmax()
    sentiment_label = labels[max_index]
    sentiment_score = float(scores[max_index])
    return sentiment_label, sentiment_score
