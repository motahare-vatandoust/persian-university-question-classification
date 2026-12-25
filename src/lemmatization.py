#!/usr/bin/env python3

import csv
from pathlib import Path

from hazm import Lemmatizer, Stemmer, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")

lemmatizer = Lemmatizer()
stemmer = Stemmer()


def tokenize_none(text):
    return word_tokenize(text)


def tokenize_lemma(text):
    return [lemmatizer.lemmatize(token) for token in word_tokenize(text)]


def tokenize_stem(text):
    return [stemmer.stem(token) for token in word_tokenize(text)]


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
        "y_val": y_val,
        "pred": pred,
        "ids": [row["id"] for row in val_rows],
        "texts": [row["text_norm"] for row in val_rows],
    }


def changed_tokens(rows, tokenizer):
    mapping = {}
    for row in rows:
        for token in word_tokenize(row["text_norm"]):
            new = tokenizer(token)
            if new != token:
                mapping[token] = new
    return mapping


def print_pair_examples():
    pairs = (
        ("می‌توانم", "میتوانم", "بتونم"),
        ("دروس", "درس"),
        ("اساتید", "استاد"),
        ("رفته‌ام", "رفتم"),
    )
    print("مثال‌های صورت تمرین:")
    for group in pairs:
        print(" ", " / ".join(group))
        for word in group:
            print(
                f"    {word}: lemma={lemmatizer.lemmatize(word)}  "
                f"stem={stemmer.stem(word)}"
            )
    print()


def main():
    print_pair_examples()

    sentences = [
        "چطور می‌توانم انگلیسی را سریع یاد بگیرم؟",
        "استاد ساختمان داده را کجا میتونم پیدا کنم؟",
        "کدوم خری این قوانین رو نوشته؟",
        "چرا نمی‌توانم در سامانه آموزشی وارد شوم؟",
        "ساعت ورود و خروج خوابگاه دختران چیست؟",
    ]
    print("نمونه توکن روی چند پرسش:")
    for sample in sentences:
        tokens = tokenize_none(sample)
        print(" ", sample)
        print("   none :", tokens)
        print("   lemma:", tokenize_lemma(sample))
        print("   stem :", tokenize_stem(sample))
    print()

    train_rows = read_rows(PROCESSED_DIR / "train.csv")
    val_rows = read_rows(PROCESSED_DIR / "val.csv")
    if "text_norm" not in train_rows[0]:
        raise SystemExit("ستون text_norm نیست. اول python3 src/preprocess.py را اجرا کنید.")

    methods = (
        ("none", tokenize_none),
        ("lemma", tokenize_lemma),
        ("stem", tokenize_stem),
    )

    print("آمار توکن روی train/val:")
    for name, tokenizer in methods:
        print(
            f"  {name}: avg_train={avg_tokens(train_rows, tokenizer):.2f} "
            f"avg_val={avg_tokens(val_rows, tokenizer):.2f} "
            f"vocab_train={vocab_size(train_rows, tokenizer)}"
        )
    print()

    lemma_changes = changed_tokens(train_rows + val_rows, lemmatizer.lemmatize)
    stem_changes = changed_tokens(train_rows + val_rows, stemmer.stem)
    print(f"توکن‌های یکتای تغییرکرده در train+val: lemma={len(lemma_changes)} stem={len(stem_changes)}")
    print("نمونه تغییر lemma:")
    for token, new in list(sorted(lemma_changes.items()))[:12]:
        print(f"  {token} -> {new}")
    print()

    print("چند توکن که lemma برای این داده مشکوک است:")
    suspicious = ("خری", "نفهمی", "دختران", "نمی‌دهد", "ندارد", "نتواند", "نمی‌توانم")
    for token in suspicious:
        print(
            f"  {token}: lemma={lemmatizer.lemmatize(token)}  "
            f"stem={stemmer.stem(token)}"
        )
    print()

    print("مقایسه روی validation با TF-IDF یکسان و Logistic Regression:")
    print("پیکربندی  Accuracy  Macro-F1  F1-نامرتبط  F1-مجاز  F1-غیرمجاز  ویژگی")
    results = {}
    for name, tokenizer in methods:
        result = train_and_eval(train_rows, val_rows, tokenizer)
        results[name] = result
        f1s = result["f1_per_class"]
        print(
            f"{name:<8}  {result['accuracy']:.3f}     {result['macro_f1']:.3f}     "
            f"{f1s['irrelevant']:.3f}       {f1s['related_allowed']:.3f}    "
            f"{f1s['related_forbidden']:.3f}       {result['n_features']}"
        )

    best = max(
        results,
        key=lambda name: (results[name]["macro_f1"], results[name]["accuracy"]),
    )
    print()
    print("بهترین پیکربندی بر اساس Macro-F1 روی validation:", best)

    print()
    print("نمونه‌هایی که پیش‌بینی none و lemma فرق دارد:")
    diffs = 0
    for i, sample_id in enumerate(results["none"]["ids"]):
        p0 = results["none"]["pred"][i]
        p1 = results["lemma"]["pred"][i]
        gold = results["none"]["y_val"][i]
        if p0 != p1:
            diffs += 1
            print(f"  {sample_id} gold={gold} none={p0} lemma={p1}")
            print("   ", results["none"]["texts"][i])
    if diffs == 0:
        print("  هیچ اختلافی روی validation دیده نشد.")


if __name__ == "__main__":
    main()
