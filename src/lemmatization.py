#!/usr/bin/env python3
from hazm import word_tokenize

from common import PROCESSED, read_rows, train_and_eval

# جدول کوچک برای شکل‌های محاوره‌ای و جمع‌های بی‌قاعده.
LEMMA = {
    "میتوانم": "توان", "میتواند": "توان", "میتوانیم": "توان", "میتوانید": "توان",
    "میتونم": "توان", "میتونه": "توان", "بتونم": "توان", "بتونه": "توان",
    "میخواهم": "خواه", "میخوام": "خواه", "میخواهد": "خواه", "میخواد": "خواه",
    "میشود": "شود", "میشه": "شود",
    "دروس": "درس", "اساتید": "استاد",
    "دانشجویان": "دانشجو", "دانشجوها": "دانشجو", "دانشجوی": "دانشجو",
    "رفتهام": "رفت", "رفتم": "رفت", "رفته": "رفت",
    "چیه": "چیست", "چنده": "چند", "کدوم": "کدام",
}
LONG_SUFFIXES = ("هایی", "های", "ها", "ترین")
SHORT_SUFFIXES = ("تر", "ام", "ات", "اش")


def compact(token):
    return token.replace("\u200c", "")


def stem(token):
    word = compact(token)
    for suf in LONG_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    for suf in SHORT_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            return word[: -len(suf)]
    return word


def lemmatize(token):
    word = compact(token)
    if word in LEMMA:
        return LEMMA[word]
    for suf in ("هایی", "های", "ها"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


def tokenize_none(text):
    return word_tokenize(text)


def tokenize_lemma(text):
    return [lemmatize(t) for t in word_tokenize(text)]


def tokenize_stem(text):
    return [stem(t) for t in word_tokenize(text)]


def main():
    print("نمونه کاهش صرفی:")
    for group in (("می‌توانم", "میتوانم", "بتونم"), ("دروس", "درس"), ("اساتید", "استاد"), ("رفته‌ام", "رفتم"), ("دانشجوها", "دانشجویان")):
        for word in group:
            print(f"  {word}: lemma={lemmatize(word)} stem={stem(word)}")

    train, val = read_rows(PROCESSED / "train.csv"), read_rows(PROCESSED / "val.csv")
    print("روش     Accuracy  Macro-F1  ویژگی")
    for name, tok in (("none", tokenize_none), ("lemma", tokenize_lemma), ("stem", tokenize_stem)):
        out = train_and_eval(train, val, tok)
        print(f"{name:<6}  {out['accuracy']:.3f}     {out['macro_f1']:.3f}     {out['n_features']}")


if __name__ == "__main__":
    main()
