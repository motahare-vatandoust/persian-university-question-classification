#!/usr/bin/env python3
import json
from functools import partial

from hazm import word_tokenize

from common import ROOT, PROCESSED, read_rows, fit_eval
from lemmatization import lemmatize
from ner import feature_matrix
from stopwords import load_word_list, remove_stopwords

STOP = ROOT / "data" / "stopwords"


def tokenize_p1(text):
    return text.split()


def analyze(text, fa_stopwords, question_words, negation_words, lemma=False):
    kept = remove_stopwords(word_tokenize(text), "S1", fa_stopwords, question_words, negation_words)
    return [lemmatize(t) for t in kept] if lemma else kept


def make_p2_analyzer(fa_stopwords, question_words, negation_words):
    return partial(analyze, fa_stopwords=fa_stopwords, question_words=question_words, negation_words=negation_words)


def make_p3_analyzer(fa_stopwords, question_words, negation_words):
    return partial(
        analyze, fa_stopwords=fa_stopwords, question_words=question_words, negation_words=negation_words, lemma=True
    )


def get_configs():
    words = [load_word_list(STOP / name) for name in ("fa_stopwords.txt", "question_words.txt", "negation_words.txt")]
    return [("P1", tokenize_p1, False), ("P2", make_p2_analyzer(*words), False), ("P3", make_p3_analyzer(*words), True)]


def train_and_eval(train_rows, val_rows, analyzer, use_ner):
    extra = (feature_matrix(train_rows), feature_matrix(val_rows)) if use_ner else None
    return fit_eval(train_rows, val_rows, analyzer, extra)


def main():
    train, val = read_rows(PROCESSED / "train.csv"), read_rows(PROCESSED / "val.csv")
    print("پیکربندی  Accuracy  Macro-F1  ویژگی")
    results = {}
    for name, analyzer, use_ner in get_configs():
        results[name] = train_and_eval(train, val, analyzer, use_ner)
        out = results[name]
        print(f"{name:<8}  {out['accuracy']:.3f}     {out['macro_f1']:.3f}     {out['n_features']}")
    best = max(results, key=lambda n: (results[n]["macro_f1"], results[n]["accuracy"]))
    serial = {n: {k: results[n][k] for k in ("accuracy", "macro_f1", "f1_per_class", "n_features")} for n in results}
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "selected_preprocess.json").write_text(
        json.dumps({"best": best, "results": serial}, ensure_ascii=False, indent=2) + "\n"
    )
    print("بهترین پیکربندی:", best)


if __name__ == "__main__":
    main()
