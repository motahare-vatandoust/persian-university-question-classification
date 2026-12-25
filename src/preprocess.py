#!/usr/bin/env python3

import csv
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "questions_group_b.csv"
SPLIT_DIR = ROOT / "data" / "splits"
PROCESSED_DIR = ROOT / "data" / "processed"

DIGIT_MAP = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩",
    "01234567890123456789",
)

# Arabic/Persian letter 
LETTER_MAP = str.maketrans(
    {
        "ي": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
    }
)


def normalize(text):
    if text is None:
        return ""

    text = unicodedata.normalize("NFC", str(text))
    text = text.translate(LETTER_MAP)
    text = text.replace("هٔ", "ه")  
    text = text.translate(DIGIT_MAP)
    text = text.replace("?", "؟")
    text = text.lower()

    # ZWNJ
    text = text.replace("\u200d", "\u200c")
    text = re.sub(r"\u200c+", "\u200c", text)
    text = re.sub(r" *\u200c *", "\u200c", text)
    text = re.sub(r"[ \t\r\n]+", " ", text)
    return text.strip()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    if "text_norm" not in fieldnames:
        fieldnames.append("text_norm")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def add_text_norm(rows):
    for row in rows:
        row["text_norm"] = normalize(row["text"])
    return rows


def process_file(in_path, out_path):
    rows = add_text_norm(read_rows(in_path))
    write_rows(out_path, rows)
    changed = sum(row["text"] != row["text_norm"] for row in rows)
    print(f"{in_path.name}: {len(rows)} rows, {changed} changed -> {out_path}")
    return rows


def main():
    examples = [
        "يک كتاب عربي؟",
        "عدد ۱۲ و ٣",
        "درس NLP چیست?",
        "پیش‌  نیاز   درس",
        "معنی کلمهٔ استعاره",
        "تأخیر در پاسخ",
    ]
    print("نمونه Normalization:")
    for sample in examples:
        print(" ", sample, "->", normalize(sample))
    print()

    process_file(RAW_PATH, PROCESSED_DIR / "questions_group_b.csv")
    for name in ("train.csv", "val.csv", "test_holdout_10pct.csv"):
        process_file(SPLIT_DIR / name, PROCESSED_DIR / name)


if __name__ == "__main__":
    main()
