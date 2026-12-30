#!/usr/bin/env python3

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from configs import make_p2_analyzer, make_p3_analyzer, tokenize_p1
from ner import feature_matrix
from stopwords import load_word_list

PROCESSED_DIR = ROOT / "data" / "processed"
STOPWORD_DIR = ROOT / "data" / "stopwords"
REPORT_DIR = ROOT / "reports"
SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")
FA_LABELS = {
    "irrelevant": "نامرتبط",
    "related_allowed": "مرتبط-مجاز",
    "related_forbidden": "مرتبط-غیرمجاز",
}
FONT_PATHS = (
    "/System/Library/Fonts/Supplemental/Tahoma.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fa_plot(text):
    # حروف فارسی را جدا و از راست می‌چینیم تا در matplotlib خوانا باشد.
    forms = {
        "ا": ("ا", "ا", "ﺎ", "ﺎ"),
        "آ": ("آ", "آ", "ﺂ", "ﺂ"),
        "أ": ("أ", "أ", "ﺄ", "ﺄ"),
        "ب": ("ب", "ﺑ", "ﺒ", "ﺐ"),
        "پ": ("پ", "ﭘ", "ﭙ", "ﭗ"),
        "ت": ("ت", "ﺗ", "ﺘ", "ﺖ"),
        "ث": ("ث", "ﺛ", "ﺜ", "ﺚ"),
        "ج": ("ج", "ﺟ", "ﺠ", "ﺞ"),
        "چ": ("چ", "ﭼ", "ﭽ", "ﭻ"),
        "ح": ("ح", "ﺣ", "ﺤ", "ﺢ"),
        "خ": ("خ", "ﺧ", "ﺨ", "ﺦ"),
        "د": ("د", "د", "ﺪ", "ﺪ"),
        "ذ": ("ذ", "ذ", "ﺬ", "ﺬ"),
        "ر": ("ر", "ر", "ﺮ", "ﺮ"),
        "ز": ("ز", "ز", "ﺰ", "ﺰ"),
        "ژ": ("ژ", "ژ", "ﮋ", "ﮋ"),
        "س": ("س", "ﺳ", "ﺴ", "ﺲ"),
        "ش": ("ش", "ﺷ", "ﺸ", "ﺶ"),
        "ص": ("ص", "ﺻ", "ﺼ", "ﺺ"),
        "ض": ("ض", "ﺿ", "ﻀ", "ﺾ"),
        "ط": ("ط", "ﻃ", "ﻄ", "ﻂ"),
        "ظ": ("ظ", "ﻇ", "ﻈ", "ﻆ"),
        "ع": ("ع", "ﻋ", "ﻌ", "ﻊ"),
        "غ": ("غ", "ﻏ", "ﻐ", "ﻎ"),
        "ف": ("ف", "ﻓ", "ﻔ", "ﻒ"),
        "ق": ("ق", "ﻗ", "ﻘ", "ﻖ"),
        "ک": ("ک", "ﮐ", "ﮑ", "ﮏ"),
        "گ": ("گ", "ﮔ", "ﮕ", "ﮓ"),
        "ل": ("ل", "ﻟ", "ﻠ", "ﻞ"),
        "م": ("م", "ﻣ", "ﻤ", "ﻢ"),
        "ن": ("ن", "ﻧ", "ﻨ", "ﻦ"),
        "و": ("و", "و", "ﻮ", "ﻮ"),
        "ه": ("ه", "ﻫ", "ﻬ", "ﻪ"),
        "ی": ("ی", "ﯾ", "ﯿ", "ﯽ"),
        "ئ": ("ئ", "ﺋ", "ﺌ", "ﺊ"),
        "ة": ("ة", "ة", "ﺔ", "ﺔ"),
    }
    join_next = set("بتثجچحخسشصضطظعغفقکگلمنهیپ")

    def shape_word(word):
        chars = list(word)
        out = []
        for i, ch in enumerate(chars):
            if ch not in forms:
                out.append(ch)
                continue
            prev_joins = i > 0 and chars[i - 1] in join_next
            next_joins = i + 1 < len(chars) and ch in join_next and chars[i + 1] in forms
            iso, ini, med, fin = forms[ch]
            if prev_joins and next_joins:
                out.append(med)
            elif prev_joins:
                out.append(fin)
            elif next_joins:
                out.append(ini)
            else:
                out.append(iso)
        return "".join(out)

    shaped = " ".join(shape_word(part) for part in text.split(" "))
    return shaped[::-1]


def persian_font():
    for path in FONT_PATHS:
        if Path(path).exists():
            return font_manager.FontProperties(fname=path)
    return None


def summarize(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, labels=list(LABELS), average="macro")
    macro_r = recall_score(y_true, y_pred, labels=list(LABELS), average="macro")
    macro_f1 = f1_score(y_true, y_pred, labels=list(LABELS), average="macro")
    per_p = precision_score(y_true, y_pred, labels=list(LABELS), average=None)
    per_r = recall_score(y_true, y_pred, labels=list(LABELS), average=None)
    per_f1 = f1_score(y_true, y_pred, labels=list(LABELS), average=None)
    support = [sum(1 for lab in y_true if lab == name) for name in LABELS]
    return {
        "accuracy": acc,
        "macro_p": macro_p,
        "macro_r": macro_r,
        "macro_f1": macro_f1,
        "per_p": dict(zip(LABELS, per_p)),
        "per_r": dict(zip(LABELS, per_r)),
        "per_f1": dict(zip(LABELS, per_f1)),
        "support": dict(zip(LABELS, support)),
        "pred": y_pred,
    }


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
    pred = list(clf.predict(x_val))
    result = summarize(y_val, pred)
    result["cm"] = confusion_matrix(y_val, pred, labels=list(LABELS))
    return result


def error_kind(gold, pred):
    if gold == pred:
        return "درست"
    if "irrelevant" in (gold, pred):
        return "نامرتبط/مرتبط"
    return "مجاز/غیرمجاز"


def plot_cm(cm, path):
    font = persian_font()
    labels = [fa_plot(FA_LABELS[name]) for name in LABELS]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(LABELS)))
    ax.set_yticks(range(len(LABELS)))
    ax.set_xticklabels(labels, fontproperties=font)
    ax.set_yticklabels(labels, fontproperties=font)
    ax.set_xlabel(fa_plot("پیش‌بینی"), fontproperties=font)
    ax.set_ylabel(fa_plot("واقعی"), fontproperties=font)
    ax.set_title(
        fa_plot("ماتریس درهم‌ریختگی روی داده اعتبارسنجی"),
        fontproperties=font,
    )
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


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

    print("ارزیابی حداقلی فاز ۱ روی validation")
    print("آموزش فقط روی train است. فایل ۱۰ درصد تست تحویل خوانده نشد.")
    print()
    print("مدل              Accuracy  Macro-P  Macro-R  Macro-F1")
    results = {}
    for name, analyzer, use_ner in configs:
        result = train_and_eval(train_rows, val_rows, analyzer, use_ner)
        results[name] = result
        print(
            f"Baseline {name:<6}  {result['accuracy']:.3f}     "
            f"{result['macro_p']:.3f}    {result['macro_r']:.3f}    "
            f"{result['macro_f1']:.3f}"
        )

    best = max(
        results,
        key=lambda name: (results[name]["macro_f1"], results[name]["accuracy"]),
    )
    best_result = results[best]
    print()
    print("بهترین پیکربندی بر اساس Macro-F1 روی validation:", best)
    print()
    print("Precision / Recall / F1 هر کلاس برای", best)
    print("کلاس              Precision  Recall  F1     Support")
    for name in LABELS:
        print(
            f"{FA_LABELS[name]:<16}  {best_result['per_p'][name]:.3f}      "
            f"{best_result['per_r'][name]:.3f}   {best_result['per_f1'][name]:.3f}  "
            f"{best_result['support'][name]}"
        )

    print()
    print("ماتریس درهم‌ریختگی", best, "(سطر=واقعی، ستون=پیش‌بینی)")
    print("            نامرتبط  مجاز  غیرمجاز")
    cm = best_result["cm"]
    row_names = ("نامرتبط", "مجاز", "غیرمجاز")
    for i, row_name in enumerate(row_names):
        print(f"{row_name:<10}  {cm[i, 0]:^7}  {cm[i, 1]:^4}  {cm[i, 2]:^7}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = REPORT_DIR / "confusion_matrix.png"
    plot_cm(cm, fig_path)
    print()
    print("شکل ذخیره شد:", fig_path)

    y_val = [row["label_final"] for row in val_rows]
    pred = best_result["pred"]
    errors = []
    n_level1 = 0
    n_level2 = 0
    for row, gold, hat in zip(val_rows, y_val, pred):
        kind = error_kind(gold, hat)
        if kind == "نامرتبط/مرتبط":
            n_level1 += 1
            errors.append((row, gold, hat, kind))
        elif kind == "مجاز/غیرمجاز":
            n_level2 += 1
            errors.append((row, gold, hat, kind))

    hard = min(LABELS, key=lambda name: best_result["per_f1"][name])
    print()
    print("تحلیل کوتاه روی validation:")
    print(
        "1. سخت‌ترین کلاس از روی F1:",
        FA_LABELS[hard],
        f"(F1={best_result['per_f1'][hard]:.3f})",
    )
    print(
        f"2. خطا بین نامرتبط و مرتبط: {n_level1} | خطا بین مجاز و غیرمجاز: {n_level2}"
    )
    if n_level2 > n_level1:
        print("   بیشتر خطاها بین مجاز و غیرمجاز است.")
    elif n_level1 > n_level2:
        print("   بیشتر خطاها بین نامرتبط و مرتبط است.")
    else:
        print("   تعداد دو نوع خطا برابر است.")
    print(
        "3. Macro-F1  P1 / P2 / P3: "
        f"{results['P1']['macro_f1']:.3f} / "
        f"{results['P2']['macro_f1']:.3f} / "
        f"{results['P3']['macro_f1']:.3f}"
    )
    if results["P3"]["macro_f1"] > results["P1"]["macro_f1"]:
        print("   پیش‌پردازش کامل‌تر Macro-F1 را بهتر کرد.")
    else:
        print("   پیش‌پردازش کامل‌تر Macro-F1 را بهتر نکرد.")

    print()
    print("نمونه خطاهای validation:")
    shown = errors[:5] if len(errors) >= 3 else errors
    if len(shown) < 3:
        print("تعداد خطا کمتر از ۳ بود؛ همه خطاها چاپ شد.")
    for row, gold, hat, kind in shown:
        print(f"  {row['id']}  واقعی={FA_LABELS[gold]}  پیش‌بینی={FA_LABELS[hat]}  ({kind})")
        print("   ", row["text_norm"])

    serial = {name: {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in result.items()} for name, result in results.items()}
    (REPORT_DIR / 'evaluation.json').write_text(json.dumps({'best': best, 'results': serial}, ensure_ascii=False, indent=2) + '\n')
    with (REPORT_DIR / 'validation_predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'text', 'gold', 'prediction', 'error_kind'])
        writer.writerows((r['id'], r['text'], gold, hat, error_kind(gold, hat)) for r, gold, hat in zip(val_rows, y_val, pred))


if __name__ == "__main__":
    main()
