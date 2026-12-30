#!/usr/bin/env python3

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = (
    "split_data.py",
    "preprocess.py",
    "tokenization.py",
    "stopwords.py",
    "lemmatization.py",
    "ner.py",
    "configs.py",
    "baseline.py",
    "evaluate.py",
    "build_reports.py",
    "verify_project.py",
)


def main():
    python = sys.executable
    for name in STEPS:
        script = ROOT / "src" / name
        print("=" * 60)
        print("running", name)
        print("=" * 60)
        subprocess.check_call([python, str(script)], cwd=str(ROOT))
    print()
    print("اجرای کامل فاز ۱ تمام شد.")
    print("مدل در models/ و ماتریس و گزارش‌ها در reports/ ذخیره شدند.")


if __name__ == "__main__":
    main()
