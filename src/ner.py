#!/usr/bin/env python3

import csv
import re
import sys
from pathlib import Path

from hazm import word_tokenize
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import normalize

PROCESSED_DIR = ROOT / "data" / "processed"
NER_DIR = ROOT / "data" / "ner"
SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")

# فهرست کوتاه از روی برنامه درسی و نام دانشکده‌های همین داده.
COURSES = (
    "پردازش زبان طبیعی",
    "هوش مصنوعی",
    "ساختمان داده",
    "یادگیری ماشین",
    "سیستم عامل",
    "سیستم‌عامل",
    "پایگاه داده",
    "داده کاوی",
    "داده‌کاوی",
    "شبکه های کامپیوتری",
    "شبکه‌های کامپیوتری",
    "ریاضی مهندسی",
    "معرفی به استاد",
)
# نام‌های کوتاه فقط وقتی درس/استاد درس آمده باشد حساب می‌شوند.
SHORT_COURSES = ("آمار", "ریاضی", "شبکه")

FACULTIES = (
    "دانشکده فنی",
    "دانشکده برق",
    "دانشکده کامپیوتر",
    "دانشکده",
    "مهندسی کامپیوتر",
    "مهندسی برق",
    "رشته کامپیوتر",
    "مدیر گروه کامپیوتر",
)

DEGREES = (
    "کارشناسی ارشد",
    "تحصیلات تکمیلی",
    "کارشناسی",
    "کاردانی",
    "دکتری",
    "مقطع ارشد",
    "ارشد",
)

PROFESSOR_RE = re.compile(r"دکتر\s+\S+|استاد|مدرس|اساتید")
DATE_RE = re.compile(
    r"\d{4}/\d{1,2}/\d{1,2}"
    r"|\b1[34]\d{2}\b"
    r"|نیمسال(?:\s+\S+)?"
    r"|این ترم|ترم جاری|ترم قبلم|ترم قبل|ترم اول|ترم تابستان"
    r"|تاریخ(?!چه)"
)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_list(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = []
    seen = set()
    for item in items:
        word = normalize(item)
        if word and word not in seen:
            seen.add(word)
            cleaned.append(word)
    path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
    return cleaned


def save_gazetteers():
    write_list(NER_DIR / "courses.txt", list(COURSES) + list(SHORT_COURSES))
    write_list(NER_DIR / "faculties.txt", FACULTIES)
    write_list(NER_DIR / "degrees.txt", DEGREES)


def find_phrases(text, phrases):
    hits = []
    work = text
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
    faculties = find_phrases(text, FACULTIES)
    degrees = find_phrases(text, DEGREES)
    professors = PROFESSOR_RE.findall(text)
    dates = DATE_RE.findall(text)
    return {
        "course": courses,
        "faculty": faculties,
        "degree": degrees,
        "professor": professors,
        "date": dates,
    }


def extract_features(text):
    ents = extract_entities(text)
    n_entities = sum(len(vals) for vals in ents.values())
    return [
        int(bool(ents["course"])),
        int(bool(ents["faculty"])),
        int(bool(ents["degree"])),
        int(bool(ents["professor"])),
        int(bool(ents["date"])),
        n_entities,
    ]


def feature_matrix(rows):
    return csr_matrix([extract_features(row["text_norm"]) for row in rows], dtype=float)


def train_and_eval(train_rows, val_rows, use_ner):
    vectorizer = TfidfVectorizer(
        analyzer=word_tokenize,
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
        "y_val": y_val,
        "pred": pred,
        "ids": [row["id"] for row in val_rows],
        "texts": [row["text_norm"] for row in val_rows],
        "level1": [row["label_level1"] for row in val_rows],
    }


def class_feature_rate(rows, index):
    rates = {}
    for lab in LABELS:
        part = [row for row in rows if row["label_final"] == lab]
        hits = sum(extract_features(row["text_norm"])[index] > 0 for row in part)
        rates[lab] = hits / len(part) if part else 0.0
    return rates


def main():
    save_gazetteers()
    print("فهرست NER در data/ner/ ذخیره شد.")
    print(f"  courses.txt / faculties.txt / degrees.txt")
    print()

    examples = [
        "پیش‌نیاز درس پردازش زبان طبیعی چیست؟",
        "دفتر کار دکتر احمدی در کدام ساختمان است؟",
        "مدارک لازم برای ثبت‌نام ترم اول کارشناسی ارشد چیست؟",
        "شماره داخلی دفتر آموزش دانشکده برق چند است؟",
        "ظرفیت درس یادگیری ماشین این ترم چند نفر است؟",
        "آیا هوش مصنوعی جای برنامه‌نویس‌ها را می‌گیرد؟",
        "پایتخت ژاپن کجاست؟",
    ]
    print("نمونه استخراج موجودیت:")
    for sample in examples:
        ents = extract_entities(sample)
        feats = extract_features(sample)
        print(" ", sample)
        print("   entities:", {k: v for k, v in ents.items() if v})
        print("   features:", feats)
    print()

    train_rows = read_rows(PROCESSED_DIR / "train.csv")
    val_rows = read_rows(PROCESSED_DIR / "val.csv")
    if "text_norm" not in train_rows[0]:
        raise SystemExit("ستون text_norm نیست. اول python3 src/preprocess.py را اجرا کنید.")

    names = (
        "has_course",
        "has_faculty",
        "has_degree",
        "has_professor",
        "has_date",
    )
    print("نرخ وجود هر ویژگی روی train:")
    print("ویژگی         نامرتبط  مجاز   غیرمجاز")
    for i, name in enumerate(names):
        rates = class_feature_rate(train_rows, i)
        print(
            f"{name:<13} {rates['irrelevant']:.2f}     "
            f"{rates['related_allowed']:.2f}   {rates['related_forbidden']:.2f}"
        )
    print()

    print("مقایسه روی validation با TF-IDF یکسان و Logistic Regression:")
    print("حالت     Accuracy  Macro-F1  F1-نامرتبط  F1-مجاز  F1-غیرمجاز  ویژگی")
    results = {}
    for name, use_ner in (("no_ner", False), ("ner", True)):
        result = train_and_eval(train_rows, val_rows, use_ner)
        results[name] = result
        f1s = result["f1_per_class"]
        print(
            f"{name:<8} {result['accuracy']:.3f}     {result['macro_f1']:.3f}     "
            f"{f1s['irrelevant']:.3f}       {f1s['related_allowed']:.3f}    "
            f"{f1s['related_forbidden']:.3f}       {result['n_features']}"
        )

    print()
    print("نمونه‌هایی که پیش‌بینی با و بدون NER فرق دارد:")
    diffs = 0
    for i, sample_id in enumerate(results["no_ner"]["ids"]):
        p0 = results["no_ner"]["pred"][i]
        p1 = results["ner"]["pred"][i]
        gold = results["no_ner"]["y_val"][i]
        if p0 != p1:
            diffs += 1
            print(f"  {sample_id} gold={gold} no_ner={p0} ner={p1}")
            print("   ", results["no_ner"]["texts"][i])
            print("    features:", extract_features(results["no_ner"]["texts"][i]))
    if diffs == 0:
        print("  هیچ اختلافی روی validation دیده نشد.")

    # سطح اول مرتبط/نامرتبط؛ NER معمولاً همین مرز را بیشتر جابه‌جا می‌کند.
    print()
    for name in ("no_ner", "ner"):
        ok = 0
        for gold, pred in zip(results[name]["level1"], results[name]["pred"]):
            pred_l1 = "irrelevant" if pred == "irrelevant" else "related"
            ok += gold == pred_l1
        print(f"درستی سطح اول مرتبط/نامرتبط برای {name}: {ok}/{len(val_rows)}")


if __name__ == "__main__":
    main()
