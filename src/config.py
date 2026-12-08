"""Central configuration. Every experiment reads its settings from here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEATURE_DIR = ROOT / "features"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Keep the Hugging Face cache next to the project (E: is nearly full on this machine).
os.environ.setdefault("HF_HOME", str(Path("D:/hf-cache")))

# Model under study. Open-weight, Apache-2.0, small enough for an 8 GB GPU in fp16.
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
# Sentence-embedding model used by the sampling-consistency detector.
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SYSTEM_PROMPT = "Answer the question concisely in one short sentence."

# Data sizes
HALUEVAL_N_QUESTIONS = 1000  # each question yields 2 examples (right + hallucinated answer)
# TruthfulQA has 817 questions in total; all are used.

# Sampling-consistency settings
N_SAMPLES = 5
SAMPLE_TEMPERATURE = 1.0
SAMPLE_TOP_P = 0.95
MAX_NEW_TOKENS = 48

# Splits are made by question so both answers to one question stay in the same split.
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)  # train / validation / test
SEED = 42
N_BOOTSTRAP = 1000
