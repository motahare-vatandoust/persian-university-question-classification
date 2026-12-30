#!/usr/bin/env python3
import re

from hazm import word_tokenize
from scipy.sparse import csr_matrix

from common import ROOT, PROCESSED, LABELS, read_rows, fit_eval
from preprocess import normalize

NER = ROOT / "data" / "ner"
COURSES = (
    "پردازش زبان طبیعی", "هوش مصنوعی", "ساختمان داده", "یادگیری ماشین",
    "سیستم عامل", "سیستم‌عامل", "پایگاه داده", "داده کاوی", "داده‌کاوی",
    "شبکه های کامپیوتری", "شبکه‌های کامپیوتری", "ریاضی مهندسی", "معرفی به استاد",
)
SHORT_COURSES = ("آمار", "ریاضی", "شبکه")
FACULTIES = (
    "دانشکده فنی", "دانشکده برق", "دانشکده کامپیوتر", "دانشکده",
    "مهندسی کامپیوتر", "مهندسی برق", "رشته کامپیوتر", "مدیر گروه کامپیوتر",
)
DEGREES = ("کارشناسی ارشد", "تحصیلات تکمیلی", "کارشناسی", "کاردانی", "دکتری", "مقطع ارشد", "ارشد")
PROFESSOR_RE = re.compile(r"دکتر\s+\S+|استاد|مدرس|اساتید")
DATE_RE = re.compile(
    r"\d{4}/\d{1,2}/\d{1,2}|\b1[34]\d{2}\b|نیمسال(?:\s+\S+)?"
    r"|این ترم|ترم جاری|ترم قبلم|ترم قبل|ترم اول|ترم تابستان|تاریخ(?!چه)"
)


def write_list(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned, seen = [], set()
    for item in items:
        word = normalize(item)
        if word and word not in seen:
            seen.add(word)
            cleaned.append(word)
    path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")


def find_phrases(text, phrases):
    hits, work = [], text
    for phrase in sorted({normalize(p) for p in phrases}, key=len, reverse=True):
        while phrase and phrase in work:
            hits.append(phrase)
            work = work.replace(phrase, " ", 1)
    return hits


def extract_entities(text):
    text = normalize(text)
    courses = find_phrases(text, COURSES)
    if "درس" in text:
        courses.extend(find_phrases(text, SHORT_COURSES))
    return {
        "course": courses,
        "faculty": find_phrases(text, FACULTIES),
        "degree": find_phrases(text, DEGREES),
        "professor": PROFESSOR_RE.findall(text),
        "date": DATE_RE.findall(text),
    }


def extract_features(text):
    ents = extract_entities(text)
    return [int(bool(ents[k])) for k in ("course", "faculty", "degree", "professor", "date")] + [
        sum(len(v) for v in ents.values())
    ]


def feature_matrix(rows):
    return csr_matrix([extract_features(row["text_norm"]) for row in rows], dtype=float)


def train_and_eval(train_rows, val_rows, use_ner):
    extra = (feature_matrix(train_rows), feature_matrix(val_rows)) if use_ner else None
    out = fit_eval(train_rows, val_rows, word_tokenize, extra)
    out["level1"] = [row["label_level1"] for row in val_rows]
    return out


def main():
    write_list(NER / "courses.txt", list(COURSES) + list(SHORT_COURSES))
    write_list(NER / "faculties.txt", FACULTIES)
    write_list(NER / "degrees.txt", DEGREES)

    print("نمونه NER:")
    for sample in (
        "پیش‌نیاز درس پردازش زبان طبیعی چیست؟",
        "دفتر کار دکتر احمدی در کدام ساختمان است؟",
        "مدارک لازم برای ثبت‌نام ترم اول کارشناسی ارشد چیست؟",
        "پایتخت ژاپن کجاست؟",
    ):
        ents = extract_entities(sample)
        print(sample, {k: v for k, v in ents.items() if v}, extract_features(sample))

    train, val = read_rows(PROCESSED / "train.csv"), read_rows(PROCESSED / "val.csv")
    print("ویژگی         نامرتبط  مجاز   غیرمجاز")
    for i, name in enumerate(("has_course", "has_faculty", "has_degree", "has_professor", "has_date")):
        rates = []
        for lab in LABELS:
            part = [r for r in train if r["label_final"] == lab]
            rates.append(sum(extract_features(r["text_norm"])[i] > 0 for r in part) / len(part))
        print(f"{name:<13} {rates[0]:.2f}     {rates[1]:.2f}   {rates[2]:.2f}")

    print("حالت     Accuracy  Macro-F1  ویژگی")
    for name, use in (("no_ner", False), ("ner", True)):
        out = train_and_eval(train, val, use)
        print(f"{name:<8} {out['accuracy']:.3f}     {out['macro_f1']:.3f}     {out['n_features']}")


if __name__ == "__main__":
    main()
