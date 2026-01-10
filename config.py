
import os

# Load .env file if present (do not overwrite existing environment variables)
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
	try:
		with open(_env_path, "r", encoding="utf-8") as f:
			for line in f:
				line = line.strip()
				if not line or line.startswith("#"):
					continue
				if "=" not in line:
					continue
				k, v = line.split("=", 1)
				k = k.strip()
				v = v.strip().strip('"').strip("'")
				# Only set if not already present in environment
				if not os.environ.get(k):
					os.environ[k] = v
	except Exception:
		# If reading .env fails, continue and rely on environment variables
		pass

HF_TOKEN = os.environ.get("HF_TOKEN", "")
# Use the specified HF model for FinBERT-style financial sentiment.
# Switched to yiyanghkust/finbert-tone which provides a tone/finance model.
# Prioritized candidate HF model IDs (the inference API URL will be built from these).
# The pipeline will try these in order and fall back if a model endpoint returns 410/Gone.
HF_MODEL_CANDIDATES = [
	"yiyanghkust/finbert-tone",
	"ProsusAI/finbert",
	# add a general sentiment fallback if finbert-specific models are unavailable
	"cardiffnlp/twitter-roberta-base-sentiment",
]

# Default: use the first candidate's inference API URL. The sentiment code will
# try others automatically if the endpoint is not available for inference.
HF_FINBERT_ENDPOINT = f"https://api-inference.huggingface.co/models/{HF_MODEL_CANDIDATES[0]}"
USER_AGENT = "news-sentiment-bot/1.0 (+research; contact: you@example.com)"
TIMEOUT = 20
