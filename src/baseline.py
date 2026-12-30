#!/usr/bin/env python3
import json

import joblib
from sklearn.metrics import accuracy_score, f1_score

from common import ROOT, PROCESSED, SEED, LABELS, read_rows, texts, labels
from configs import get_configs
from ner import feature_matrix
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

MODEL = ROOT / "models"


def main():
    selected = json.loads((MODEL / "selected_preprocess.json").read_text())["best"]
    analyzer, use_ner = next((a, n) for name, a, n in get_configs() if name == selected)
    train, val = read_rows(PROCESSED / "train.csv"), read_rows(PROCESSED / "val.csv")

    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=(1, 1), min_df=1, max_df=0.95, sublinear_tf=True)
    x_train, x_val = vec.fit_transform(texts(train)), vec.transform(texts(val))
    if use_ner:
        x_train, x_val = hstack([x_train, feature_matrix(train)]), hstack([x_val, feature_matrix(val)])
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(x_train, labels(train))
    pred = clf.predict(x_val)
    y_val = labels(val)
    acc, macro = accuracy_score(y_val, pred), f1_score(y_val, pred, average="macro")
    f1s = f1_score(y_val, pred, labels=list(LABELS), average=None)

    print("پیش‌پردازش منتخب:", selected)
    print(f"Accuracy={acc:.3f}  Macro-F1={macro:.3f}")
    print(f"F1 نامرتبط/مجاز/غیرمجاز: {f1s[0]:.3f} / {f1s[1]:.3f} / {f1s[2]:.3f}")

    MODEL.mkdir(parents=True, exist_ok=True)
    joblib.dump(vec, MODEL / "baseline_tfidf.joblib")
    joblib.dump(clf, MODEL / "baseline_logreg.joblib")
    config = {
        "preprocess": selected, "text_column": "text_norm",
        "tokenizer": "space" if selected == "P1" else "hazm",
        "stopword": selected != "P1", "lemma": selected == "P3", "ner": use_ner,
        "tfidf": {"analyzer": selected, "ngram_range": [1, 1], "min_df": 1, "max_df": 0.95, "sublinear_tf": True},
        "logreg": {"max_iter": 1000, "random_state": SEED, "class_weight": None},
        "labels": list(LABELS), "n_train": len(train), "n_val": len(val),
        "val_accuracy": round(float(acc), 4), "val_macro_f1": round(float(macro), 4),
    }
    (MODEL / "baseline_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print("مدل در models/ ذخیره شد.")


if __name__ == "__main__":
    main()
