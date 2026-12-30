#!/usr/bin/env python3
import re
import unicodedata

from common import ROOT, PROCESSED, read_rows, write_rows

DIGIT_MAP = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
LETTER_MAP = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا"})


def normalize(text):
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text)).translate(LETTER_MAP)
    text = text.replace("هٔ", "ه").translate(DIGIT_MAP).replace("?", "؟").lower()
    text = text.replace("\u200d", "\u200c")
    text = re.sub(r"\u200c+", "\u200c", text)
    text = re.sub(r" *\u200c *", "\u200c", text)
    return re.sub(r"[ \t\r\n]+", " ", text).strip()


def process_file(in_path, out_path):
    rows = read_rows(in_path)
    for row in rows:
        row["text_norm"] = normalize(row["text"])
    fields = list(rows[0].keys())
    if "text_norm" not in fields:
        fields.append("text_norm")
    write_rows(out_path, rows, fields)
    print(f"{in_path.name}: {len(rows)} rows -> {out_path.name}")


def main():
    for sample in ("يک كتاب عربي؟", "عدد ۱۲ و ٣", "درس NLP چیست?", "پیش‌  نیاز   درس"):
        print(sample, "->", normalize(sample))
    process_file(ROOT / "data/raw/questions_group_b.csv", PROCESSED / "questions_group_b.csv")
    for name in ("train.csv", "val.csv", "test_holdout_10pct.csv"):
        process_file(ROOT / "data/splits" / name, PROCESSED / name)


if __name__ == "__main__":
    main()
