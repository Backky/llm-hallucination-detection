"""Step 1 (GPU): extract features for both benchmarks. Usage: python run_extract.py [--limit N]"""
import argparse

from src import config  # noqa: F401  (sets HF_HOME before transformers is imported)
from src.data import load_halueval, load_truthfulqa
from src.extract import load_model, run

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="use only the first N rows per dataset (smoke test)")
args = ap.parse_args()

tok, model = load_model()
for name, df in (("halueval", load_halueval()), ("truthfulqa", load_truthfulqa())):
    if args.limit:
        df = df.head(args.limit)
    run(df, name, tok, model)
