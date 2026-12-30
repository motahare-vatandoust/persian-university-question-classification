#!/usr/bin/env python3
from hazm import word_tokenize

from common import PROCESSED, read_rows, train_and_eval


def tokenize_space(text):
    return text.split()


def tokenize_hazm(text):
    return word_tokenize(text)


def main():
    samples = (
        "پایتخت ژاپن کجاست؟",
        "چطور می‌توانم انگلیسی را سریع یاد بگیرم؟",
        "غذای سلف آشغاله، کدوم بی‌عرضه‌ای آشپزی کرده؟",
    )
    print("نمونه توکن‌سازی:")
    for sample in samples:
        print(sample)
        print("  space:", tokenize_space(sample))
        print("  hazm :", tokenize_hazm(sample))

    train, val = read_rows(PROCESSED / "train.csv"), read_rows(PROCESSED / "val.csv")
    print("روش       Accuracy  Macro-F1  ویژگی")
    for name, tok in (("space", tokenize_space), ("hazm", tokenize_hazm)):
        out = train_and_eval(train, val, tok)
        print(f"{name:<8}  {out['accuracy']:.3f}     {out['macro_f1']:.3f}     {out['n_features']}")


if __name__ == "__main__":
    main()
