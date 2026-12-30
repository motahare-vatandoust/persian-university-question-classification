#!/usr/bin/env python3

import csv
import json
from functools import partial
import sys
from pathlib import Path

from hazm import Lemmatizer, word_tokenize
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ner import feature_matrix
from stopwords import load_word_list, remove_stopwords

PROCESSED_DIR = ROOT / "data" / "processed"
STOPWORD_DIR = ROOT / "data" / "stopwords"
SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")
lemmatizer = Lemmatizer()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def tokenize_p1(text):
    return text.split()


def analyze(text, fa_stopwords, question_words, negation_words, lemma=False):
    kept = remove_stopwords(word_tokenize(text), 'S1', fa_stopwords, question_words, negation_words)
    return [lemmatizer.lemmatize(t) for t in kept] if lemma else kept


def make_p2_analyzer(fa_stopwords, question_words, negation_words):
    return partial(analyze, fa_stopwords=fa_stopwords, question_words=question_words, negation_words=negation_words)


def make_p3_analyzer(fa_stopwords, question_words, negation_words):
    return partial(analyze, fa_stopwords=fa_stopwords, question_words=question_words, negation_words=negation_words, lemma=True)


def get_configs():
    words = [load_word_list(STOPWORD_DIR / name) for name in ('fa_stopwords.txt', 'question_words.txt', 'negation_words.txt')]
    return [('P1', tokenize_p1, False), ('P2', make_p2_analyzer(*words), False), ('P3', make_p3_analyzer(*words), True)]


def train_and_eval(train_rows, val_rows, analyzer, use_ner):
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=(1, 1),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform([row["text_norm"] for row in train_rows])
    x_val = vectorizer.transform([row["text_norm"] for row in val_rows])
    if use_ner:
        x_train = hstack([x_train, feature_matrix(train_rows)])
        x_val = hstack([x_val, feature_matrix(val_rows)])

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
        "n_features": x_train.shape[1],
    }


def main():
    train_rows = read_rows(PROCESSED_DIR / "train.csv")
    val_rows = read_rows(PROCESSED_DIR / "val.csv")
    if "text_norm" not in train_rows[0]:
        raise SystemExit("ستون text_norm نیست. اول python3 src/preprocess.py را اجرا کنید.")
    if not (STOPWORD_DIR / "fa_stopwords.txt").exists():
        raise SystemExit("لیست ایست‌واژه نیست. اول python src/stopwords.py را اجرا کنید.")

    fa_stopwords = load_word_list(STOPWORD_DIR / "fa_stopwords.txt")
    question_words = load_word_list(STOPWORD_DIR / "question_words.txt")
    negation_words = load_word_list(STOPWORD_DIR / "negation_words.txt")

    configs = (
        ("P1", tokenize_p1, False),
        ("P2", make_p2_analyzer(fa_stopwords, question_words, negation_words), False),
        ("P3", make_p3_analyzer(fa_stopwords, question_words, negation_words), True),
    )

    print("مقایسه کنترل‌شده P1 / P2 / P3 روی validation:")
    print("داده، split، TF-IDF و Logistic Regression ثابت است.")
    print("پیکربندی  Accuracy  Macro-F1  F1-نامرتبط  F1-مجاز  F1-غیرمجاز  ویژگی")
    results = {}
    for name, analyzer, use_ner in configs:
        result = train_and_eval(train_rows, val_rows, analyzer, use_ner)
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
    model_dir = ROOT / 'models'
    model_dir.mkdir(exist_ok=True)
    (model_dir / 'selected_preprocess.json').write_text(json.dumps({'best': best, 'results': results}, ensure_ascii=False, indent=2) + '\n')
    print("فایل ۱۰ درصد تست تحویل در این مقایسه استفاده نشد.")


if __name__ == "__main__":
    main()
