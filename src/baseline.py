#!/usr/bin/env python3

import csv
import json
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from configs import get_configs
from ner import feature_matrix
from scipy.sparse import hstack

PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")

def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def level1(label):
    if label == "irrelevant":
        return "irrelevant"
    return "related"


def main():
    selected = json.loads((MODEL_DIR / 'selected_preprocess.json').read_text())['best']
    analyzer, use_ner = next((a, n) for name, a, n in get_configs() if name == selected)
    train_rows = read_rows(PROCESSED_DIR / "train.csv")
    val_rows = read_rows(PROCESSED_DIR / "val.csv")
    if "text_norm" not in train_rows[0]:
        raise SystemExit("ستون text_norm نیست. اول python3 src/preprocess.py را اجرا کنید.")

    print("Baseline فاز ۱")
    print("پیش‌پردازش منتخب:", selected)
    print("آموزش:", len(train_rows), "| validation:", len(val_rows))
    print("فایل ۱۰ درصد تست تحویل خوانده نشد.")
    print()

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

    acc = accuracy_score(y_val, pred)
    macro_f1 = f1_score(y_val, pred, average="macro")
    f1s = f1_score(y_val, pred, labels=list(LABELS), average=None)

    print("نتیجه روی validation:")
    print(f"  Accuracy: {acc:.3f}")
    print(f"  Macro-F1: {macro_f1:.3f}")
    print(
        f"  F1 نامرتبط / مجاز / غیرمجاز: "
        f"{f1s[0]:.3f} / {f1s[1]:.3f} / {f1s[2]:.3f}"
    )
    print(f"  تعداد ویژگی TF-IDF: {len(vectorizer.vocabulary_)}")

    y_val_l1 = [level1(lab) for lab in y_val]
    pred_l1 = [level1(lab) for lab in pred]
    level1_ok = sum(a == b for a, b in zip(y_val_l1, pred_l1))
    print(f"  درستی سطح اول مرتبط/نامرتبط: {level1_ok}/{len(val_rows)}")
    print()

    print("چند پیش‌بینی validation:")
    shown = 0
    for row, gold, hat in zip(val_rows, y_val, pred):
        mark = "درست" if gold == hat else "خطا"
        print(f"  {row['id']} {mark} gold={gold} pred={hat}")
        print("   ", row["text_norm"])
        shown += 1
        if shown >= 5:
            break

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, MODEL_DIR / "baseline_tfidf.joblib")
    joblib.dump(clf, MODEL_DIR / "baseline_logreg.joblib")
    config = {
        "preprocess": selected,
        "text_column": "text_norm",
        "tokenizer": "space" if selected == 'P1' else 'hazm',
        "stopword": selected != 'P1',
        "lemma": selected == 'P3',
        "ner": use_ner,
        "tfidf": {
            "analyzer": selected,
            "ngram_range": [1, 1],
            "min_df": 1,
            "max_df": 0.95,
            "sublinear_tf": True,
        },
        "logreg": {
            "max_iter": 1000,
            "random_state": SEED,
            "class_weight": None,
        },
        "labels": list(LABELS),
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "val_accuracy": round(float(acc), 4),
        "val_macro_f1": round(float(macro_f1), 4),
    }
    config_path = MODEL_DIR / "baseline_config.json"
    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print()
    print("ذخیره شد:")
    print(" ", MODEL_DIR / "baseline_tfidf.joblib")
    print(" ", MODEL_DIR / "baseline_logreg.joblib")
    print(" ", config_path)


if __name__ == "__main__":
    main()
