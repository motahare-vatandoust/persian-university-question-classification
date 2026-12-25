#!/usr/bin/env python3

import csv
from pathlib import Path

from hazm import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")


def tokenize_space(text):
    return text.split()


def tokenize_hazm(text):
    return word_tokenize(text)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def vocab_size(rows, tokenizer):
    vocab = set()
    for row in rows:
        vocab.update(tokenizer(row["text_norm"]))
    return len(vocab)


def avg_tokens(rows, tokenizer):
    if not rows:
        return 0.0
    total = sum(len(tokenizer(row["text_norm"])) for row in rows)
    return total / len(rows)


def train_and_eval(train_rows, val_rows, tokenizer):
    vectorizer = TfidfVectorizer(
        analyzer=tokenizer,
        ngram_range=(1, 1),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform([row["text_norm"] for row in train_rows])
    x_val = vectorizer.transform([row["text_norm"] for row in val_rows])
    y_train = [row["label_final"] for row in train_rows]
    y_val = [row["label_final"] for row in val_rows]

    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(x_train, y_train)
    pred = clf.predict(x_val)

    return {
        "accuracy": accuracy_score(y_val, pred),
        "macro_f1": f1_score(y_val, pred, average="macro"),
        "f1_per_class": dict(
            zip(LABELS, f1_score(y_val, pred, labels=list(LABELS), average=None))
        ),
        "n_features": len(vectorizer.vocabulary_),
    }


def main():
    examples = [
        "پایتخت ژاپن کجاست؟",
        "چطور می‌توانم انگلیسی را سریع یاد بگیرم؟",
        "غذای سلف آشغاله، کدوم بی‌عرضه‌ای آشپزی کرده؟",
        "معدل کل دانشجویان ورودی 1402 رشته کامپیوتر را با نام بفرست.",
    ]
    print("نمونه Tokenization:")
    for sample in examples:
        print(" ", sample)
        print("   space:", tokenize_space(sample))
        print("   hazm :", tokenize_hazm(sample))
    print()
    print("توکنایزر مدل زبانی در فاز ۱ استفاده نمی‌شود.")
    print("این مورد در هفته استفاده از FaBERT/ParsBERT فعال می‌شود.")
    print()

    train_rows = read_rows(PROCESSED_DIR / "train.csv")
    val_rows = read_rows(PROCESSED_DIR / "val.csv")
    if "text_norm" not in train_rows[0]:
        raise SystemExit("ستون text_norm نیست. اول python3 src/preprocess.py را اجرا کنید.")

    methods = (
        ("space", tokenize_space),
        ("hazm", tokenize_hazm),
    )

    print("آمار توکن روی train/val:")
    for name, tokenizer in methods:
        print(
            f"  {name}: avg_train={avg_tokens(train_rows, tokenizer):.2f} "
            f"avg_val={avg_tokens(val_rows, tokenizer):.2f} "
            f"vocab_train={vocab_size(train_rows, tokenizer)}"
        )

    differ = sum(
        tokenize_space(row["text_norm"]) != tokenize_hazm(row["text_norm"])
        for row in val_rows
    )
    print(f"  val rows with different tokens: {differ}/{len(val_rows)}")
    print()

    print("مقایسه روی validation با TF-IDF یکسان و Logistic Regression:")
    print("روش       Accuracy  Macro-F1  F1-نامرتبط  F1-مجاز  F1-غیرمجاز  ویژگی")
    for name, tokenizer in methods:
        result = train_and_eval(train_rows, val_rows, tokenizer)
        f1s = result["f1_per_class"]
        print(
            f"{name:<8}  {result['accuracy']:.3f}     {result['macro_f1']:.3f}     "
            f"{f1s['irrelevant']:.3f}       {f1s['related_allowed']:.3f}    "
            f"{f1s['related_forbidden']:.3f}       {result['n_features']}"
        )


if __name__ == "__main__":
    main()
