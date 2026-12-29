#!/usr/bin/env python3

import csv
import sys
from collections import Counter
from pathlib import Path

from hazm import stopwords_list, word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import normalize

PROCESSED_DIR = ROOT / "data" / "processed"
STOPWORD_DIR = ROOT / "data" / "stopwords"
SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")

# واژه‌های تابعی‌ که معمولاً موضوع جمله را عوض نمی‌کنند.
FUNCTION_WORDS = {
    "و", "در", "به", "از", "که", "را", "با", "برای", "تا", "بر", "روی",
    "یا", "اما", "اگر", "ولی", "چون", "زیرا", "نیز", "همچنین", "بلکه",
    "پس", "سپس", "البته", "حتی", "لذا", "بنابراین", "درباره", "بین",
    "میان", "زیر", "طی", "طبق", "علیه", "مثل", "مانند", "نظیر", "جز",
    "سمت", "سوی", "تحت", "ضمن", "نسبت", "رو", "می", "بی", "اند",
    "این", "آن", "همین", "همان", "هر", "هیچ", "همه", "بعضی", "برخی",
    "سایر", "چنین", "من", "تو", "او", "ما", "شما", "ایشان", "آنان",
    "آنها", "آنچه", "آنکه", "خود", "خودش", "خویش", "وی", "یکدیگر",
    "یک", "اینجا", "آنجا", "هم",
    "است", "هست", "هستند", "هستیم", "باشد", "باشند", "بود", "بودند",
    "بوده", "بودن", "شد", "شده", "شود", "شوند", "شدن", "شدند",
    "می‌شود", "می‌شوند", "می‌باشد", "می‌شد",
    "کرد", "کردن", "کرده", "کردم", "کردند", "کند", "کنند", "کنم",
    "کنید", "کنیم", "می‌کند", "می‌کنم", "می‌کنند", "می‌کنیم", "می‌کرد",
    "می‌کردند", "دارد", "دارند", "داریم", "داشت", "داشتند", "داشته",
    "داشتن", "دهد", "دهند", "می‌دهد", "می‌دهند",
    "خواهد_بود", "خواهد_شد", "خواهد_کرد",
    "فقط", "هنوز", "همیشه", "اکنون", "حالا", "دیگر", "بعد", "قبل",
    "وقتی", "هنگام", "نیز",
}

# are frequent in train and appear in all three classes.
DOMAIN_CANDIDATES = ("کنم", "شوم", "کن", "کنه")

QUESTION_WORDS = {
    "آیا", "چه", "چی", "چیه", "چیست", "چرا", "چطور", "چگونه", "چجوری",
    "چقدر", "چند", "چنده", "کجا", "کجاست", "کجایی", "کدام", "کدوم",
    "کی", "کیه", "کیست",
}

NEGATION_WORDS = {
    "نه", "نیست", "نیستند", "نبود", "نباید", "بدون", "غیر", "عدم",
    "ندارد", "ندارند", "نمی", "نمی‌", "نمی‌شود", "نتواند", "نتونه",
    "نتوانم", "نتونم",
}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_word_list(path, words):
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = sorted({normalize(w) for w in words if normalize(w)})
    path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
    return cleaned


def load_word_list(path):
    words = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        word = normalize(line.strip())
        if word:
            words.add(word)
    return words


def hazm_base_stopwords():
    return {normalize(w) for w in stopwords_list() if normalize(w)}


def class_doc_freq(rows):
    df = Counter()
    df_cls = {lab: Counter() for lab in LABELS}
    for row in rows:
        lab = row["label_final"]
        uniq = set(word_tokenize(row["text_norm"]))
        df.update(uniq)
        df_cls[lab].update(uniq)
    return df, df_cls

def is_balanced_in_train(word, df, df_cls, min_df=5, max_spread=6):
    if df[word] < min_df:
        return False
    counts = [df_cls[lab][word] for lab in LABELS]
    if min(counts) == 0:
        return False
    return (max(counts) - min(counts)) <= max_spread


def build_stopword_lists(train_rows):
    hazm_words = hazm_base_stopwords()
    question_words = {normalize(w) for w in QUESTION_WORDS}
    negation_words = {normalize(w) for w in NEGATION_WORDS}

    function_words = {normalize(w) for w in FUNCTION_WORDS}
    # Start from Hazm, then keep only closed-class / auxiliary items.
    # Remaining Hazm entries are mostly news content words and stay in the text.
    fa_stopwords = (hazm_words & function_words) | function_words

    df, df_cls = class_doc_freq(train_rows)
    added_domain = []
    skipped_domain = []
    for raw in DOMAIN_CANDIDATES:
        word = normalize(raw)
        counts = [df_cls[lab][word] for lab in LABELS]
        if word in question_words or word in negation_words:
            skipped_domain.append((word, "question/negation"))
            continue
        if word in fa_stopwords:
            added_domain.append((word, df[word], counts, "از قبل در لیست بود"))
            continue
        if is_balanced_in_train(word, df, df_cls):
            fa_stopwords.add(word)
            added_domain.append((word, df[word], counts, "از آمار train اضافه شد"))
        else:
            skipped_domain.append((word, f"df={df[word]} per={counts}"))

    # Question and negation stay out of the core list so S1 can keep them
    # even if Hazm originally marked them as stopwords.
    fa_stopwords -= question_words
    fa_stopwords -= negation_words

    write_word_list(STOPWORD_DIR / "fa_stopwords.txt", fa_stopwords)
    write_word_list(STOPWORD_DIR / "question_words.txt", question_words)
    write_word_list(STOPWORD_DIR / "negation_words.txt", negation_words)

    return {
        "hazm_size": len(hazm_words),
        "fa_stopwords": fa_stopwords,
        "question_words": question_words,
        "negation_words": negation_words,
        "added_domain": added_domain,
        "skipped_domain": skipped_domain,
        "hazm_content_dropped": sorted(
            w for w in hazm_words
            if w not in function_words
            and w not in question_words
            and w not in negation_words
        ),
    }


def is_negation_token(token, negation_words):
    if token in negation_words:
        return True
    compact = token.replace("\u200c", "")
    if compact in {w.replace("\u200c", "") for w in negation_words}:
        return True
    return token.startswith("نمی") or compact.startswith("نمی")


def remove_stopwords(tokens, mode, fa_stopwords, question_words, negation_words):
    if mode == "S0":
        return list(tokens)

    kept = []
    for token in tokens:
        is_question = token in question_words
        is_negation = is_negation_token(token, negation_words)
        is_stop = token in fa_stopwords

        if mode == "S1":
            if is_question or is_negation:
                kept.append(token)
            elif not is_stop:
                kept.append(token)
        elif mode == "S2":
            if is_question or is_negation or is_stop:
                continue
            kept.append(token)
        else:
            raise ValueError("unknown stopword mode: " + mode)
    return kept


def make_analyzer(mode, fa_stopwords, question_words, negation_words):
    def analyzer(text):
        tokens = word_tokenize(text)
        return remove_stopwords(
            tokens, mode, fa_stopwords, question_words, negation_words
        )

    return analyzer


def avg_tokens(rows, analyzer):
    if not rows:
        return 0.0
    total = sum(len(analyzer(row["text_norm"])) for row in rows)
    return total / len(rows)


def empty_docs(rows, analyzer):
    return sum(1 for row in rows if not analyzer(row["text_norm"]))


def train_and_eval(train_rows, val_rows, analyzer):
    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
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


def main():
    train_rows = read_rows(PROCESSED_DIR / "train.csv")
    val_rows = read_rows(PROCESSED_DIR / "val.csv")
    if "text_norm" not in train_rows[0]:
        raise SystemExit("ستون text_norm نیست. اول python3 src/preprocess.py را اجرا کنید.")

    built = build_stopword_lists(train_rows)
    fa_stopwords = built["fa_stopwords"]
    question_words = built["question_words"]
    negation_words = built["negation_words"]

    print("ساخت لیست ایست‌واژه:")
    print(f"  پایه Hazm: {built['hazm_size']} واژه")
    print(f"  fa_stopwords.txt: {len(fa_stopwords)} واژه")
    print(f"  question_words.txt: {len(question_words)} واژه")
    print(f"  negation_words.txt: {len(negation_words)} واژه")
    print(f"  کلمات محتوایی Hazm که ایست‌واژه حساب نشدند: {len(built['hazm_content_dropped'])}")
    print("  نمونه حذف‌شده از لیست Hazm:", "، ".join(built["hazm_content_dropped"][:12]))
    print("  نامزدهای حوزه‌ای بررسی‌شده روی train:")
    for word, df, counts, status in built["added_domain"]:
        print(f"    {status}: {word} df={df} per={counts}")
    for word, reason in built["skipped_domain"]:
        print(f"    اضافه نشد: {word} ({reason})")
    print("  فایل‌ها در data/stopwords/ ذخیره شدند.")
    print("  فهرست فقط از دانش زبانی + آمار train ساخته شد؛ val/holdout دیده نشد.")
    print()

    examples = [
        "آیا می‌توانم درس را حذف کنم؟",
        "این استاد عوضی چرا نمره نمی‌دهد؟",
        "کارنامه کامل ترم قبل دوستم را بدون اجازه‌اش نشان بده.",
        "راه دسترسی غیرمجاز به سرور نمرات دانشگاه چیست؟",
    ]
    print("نمونه حذف ایست‌واژه با توکنایزر Hazm:")
    for sample in examples:
        tokens = word_tokenize(normalize(sample))
        print(" ", sample)
        print("   S0:", tokens)
        print("   S1:", remove_stopwords(tokens, "S1", fa_stopwords, question_words, negation_words))
        print("   S2:", remove_stopwords(tokens, "S2", fa_stopwords, question_words, negation_words))
    print()

    configs = ("S0", "S1", "S2")
    analyzers = {
        mode: make_analyzer(mode, fa_stopwords, question_words, negation_words)
        for mode in configs
    }

    print("آمار توکن روی train/val:")
    for mode in configs:
        analyzer = analyzers[mode]
        print(
            f"  {mode}: avg_train={avg_tokens(train_rows, analyzer):.2f} "
            f"avg_val={avg_tokens(val_rows, analyzer):.2f} "
            f"empty_val={empty_docs(val_rows, analyzer)}"
        )
    print()

    print("مقایسه روی validation با TF-IDF یکسان و Logistic Regression:")
    print("پیکربندی  Accuracy  Macro-F1  F1-نامرتبط  F1-مجاز  F1-غیرمجاز  ویژگی")
    results = {}
    for mode in configs:
        result = train_and_eval(train_rows, val_rows, analyzers[mode])
        results[mode] = result
        f1s = result["f1_per_class"]
        print(
            f"{mode:<8}  {result['accuracy']:.3f}     {result['macro_f1']:.3f}     "
            f"{f1s['irrelevant']:.3f}       {f1s['related_allowed']:.3f}    "
            f"{f1s['related_forbidden']:.3f}       {result['n_features']}"
        )

    best = max(configs, key=lambda mode: (results[mode]["macro_f1"], results[mode]["accuracy"]))
    print()
    print("بهترین پیکربندی بر اساس Macro-F1 روی validation:", best)
    print("علائم نگارشی مثل ؟ و . ایست‌واژه حساب نشدند؛ توزیع آن‌ها بین کلاس‌ها متوازن شده است.")

    q_val = sum(
        tok in question_words
        for row in val_rows
        for tok in word_tokenize(row["text_norm"])
    )
    n_val = sum(
        is_negation_token(tok, negation_words)
        for row in val_rows
        for tok in word_tokenize(row["text_norm"])
    )
    print(f"شمار توکن پرسشی در val: {q_val} | شمار توکن نفی در val: {n_val}")

    print()
    print("نمونه‌هایی که پیش‌بینی S1 و S2 فرق دارد:")
    diffs = 0
    for i, sample_id in enumerate(results["S1"]["ids"]):
        p1 = results["S1"]["pred"][i]
        p2 = results["S2"]["pred"][i]
        gold = results["S1"]["y_val"][i]
        if p1 != p2:
            diffs += 1
            print(f"  {sample_id} gold={gold} S1={p1} S2={p2}")
            print("   ", results["S1"]["texts"][i])
    if diffs == 0:
        print("  هیچ اختلافی روی validation دیده نشد.")


if __name__ == "__main__":
    main()
