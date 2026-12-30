#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = (
    "split_data.py", "preprocess.py", "tokenization.py", "stopwords.py",
    "lemmatization.py", "ner.py", "configs.py", "baseline.py", "evaluate.py",
    "build_reports.py",
)

if __name__ == "__main__":
    for name in STEPS:
        print("running", name)
        subprocess.check_call([sys.executable, str(ROOT / "src" / name)], cwd=str(ROOT))
    print("done. models/ and reports/ are updated.")
