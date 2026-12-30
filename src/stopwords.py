#!/usr/bin/env python3
from collections import Counter

from hazm import word_tokenize

from common import ROOT, PROCESSED, LABELS, read_rows, fit_eval
from preprocess import normalize

STOP = ROOT / "data" / "stopwords"
FUNCTION_WORDS = set("""
و در به از که را با برای تا بر روی یا اما اگر ولی چون زیرا نیز همچنین بلکه
پس سپس البته حتی لذا بنابراین درباره بین میان زیر طی طبق علیه مثل مانند نظیر جز
سمت سوی تحت ضمن نسبت رو می بی اند این آن همین همان هر هیچ همه بعضی برخی
سایر چنین من تو او ما شما ایشان آنان آنها آنچه آنکه خود خودش خویش وی یکدیگر
یک اینجا آنجا هم است هست هستند هستیم باشد باشند بود بودند بوده بودن شد شده
شود شوند شدن شدند می‌شود می‌شوند می‌باشد می‌شد کرد کردن کرده کردم کردند کند
کنند کنم کنید کنیم می‌کند می‌کنم می‌کنند می‌کنیم می‌کرد می‌کردند دارد دارند
داریم داشت داشتند داشته داشتن دهد دهند می‌دهد می‌دهند خواهد_بود خواهد_شد
خواهد_کرد فقط هنوز همیشه اکنون حالا دیگر بعد قبل وقتی هنگام
""".split())
QUESTION_WORDS = set("آیا چه چی چیه چیست چرا چطور چگونه چجوری چقدر چند چنده کجا کجاست کجایی کدام کدوم کی کیه کیست".split())
NEGATION_WORDS = set("نه نیست نیستند نبود نباید بدون غیر عدم ندارد ندارند نمی نمی‌ نمی‌شود نتواند نتونه نتوانم نتونم".split())
DOMAIN_CANDIDATES = ("کنم", "شوم", "کن", "کنه")


def write_word_list(path, words):
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = sorted({normalize(w) for w in words if normalize(w)})
    path.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
    return set(cleaned)


def load_word_list(path):
    return {normalize(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if normalize(line.strip())}


def class_doc_freq(rows):
    df, df_cls = Counter(), {lab: Counter() for lab in LABELS}
    for row in rows:
        uniq = set(word_tokenize(row["text_norm"]))
        df.update(uniq)
        df_cls[row["label_final"]].update(uniq)
    return df, df_cls


def build_stopword_lists(train_rows):
    fa = {normalize(w) for w in FUNCTION_WORDS}
    q = {normalize(w) for w in QUESTION_WORDS}
    n = {normalize(w) for w in NEGATION_WORDS}
    df, df_cls = class_doc_freq(train_rows)
    for raw in DOMAIN_CANDIDATES:
        word = normalize(raw)
        counts = [df_cls[lab][word] for lab in LABELS]
        if word in q or word in n or word in fa:
            continue
        if df[word] >= 5 and min(counts) > 0 and max(counts) - min(counts) <= 6:
            fa.add(word)
    fa -= q | n
    write_word_list(STOP / "fa_stopwords.txt", fa)
    write_word_list(STOP / "question_words.txt", q)
    write_word_list(STOP / "negation_words.txt", n)
    return fa, q, n


def is_negation_token(token, negation_words):
    compact = token.replace("\u200c", "")
    if token in negation_words or compact in {w.replace("\u200c", "") for w in negation_words}:
        return True
    return token.startswith("نمی") or compact.startswith("نمی")


def remove_stopwords(tokens, mode, fa_stopwords, question_words, negation_words):
    if mode == "S0":
        return list(tokens)
    kept = []
    for token in tokens:
        keep_special = token in question_words or is_negation_token(token, negation_words)
        is_stop = token in fa_stopwords
        if mode == "S1" and (keep_special or not is_stop):
            kept.append(token)
        elif mode == "S2" and not (keep_special or is_stop):
            kept.append(token)
        elif mode not in ("S1", "S2"):
            raise ValueError("unknown stopword mode: " + mode)
    return kept


def make_analyzer(mode, fa_stopwords, question_words, negation_words):
    def analyzer(text):
        return remove_stopwords(word_tokenize(text), mode, fa_stopwords, question_words, negation_words)
    return analyzer


def main():
    train, val = read_rows(PROCESSED / "train.csv"), read_rows(PROCESSED / "val.csv")
    fa, q, n = build_stopword_lists(train)
    print(f"fa_stopwords={len(fa)} question={len(q)} negation={len(n)}")

    print("نمونه S0 / S1 / S2:")
    for sample in ("آیا می‌توانم درس را حذف کنم؟", "این استاد عوضی چرا نمره نمی‌دهد؟"):
        tokens = word_tokenize(normalize(sample))
        print(sample)
        for mode in ("S0", "S1", "S2"):
            print(f"  {mode}:", remove_stopwords(tokens, mode, fa, q, n))

    print("حالت  Accuracy  Macro-F1  ویژگی")
    for mode in ("S0", "S1", "S2"):
        out = fit_eval(train, val, make_analyzer(mode, fa, q, n))
        print(f"{mode:<4}  {out['accuracy']:.3f}     {out['macro_f1']:.3f}     {out['n_features']}")


if __name__ == "__main__":
    main()
