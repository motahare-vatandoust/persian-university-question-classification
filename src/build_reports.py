#!/usr/bin/env python3
import csv
import json

from common import ROOT, read_rows, train_and_eval
from tokenization import tokenize_space, tokenize_hazm
from lemmatization import tokenize_lemma, tokenize_stem
from stopwords import load_word_list, make_analyzer
from ner import train_and_eval as eval_ner

REPORTS = ROOT / "reports"


def main():
    train, val = read_rows(ROOT / "data/processed/train.csv"), read_rows(ROOT / "data/processed/val.csv")
    evaluation = json.loads((REPORTS / "evaluation.json").read_text())
    words = [load_word_list(ROOT / "data/stopwords" / n) for n in ("fa_stopwords.txt", "question_words.txt", "negation_words.txt")]
    analyzers = [("space", tokenize_space), ("hazm", tokenize_hazm)]
    analyzers += [(m, make_analyzer(m, *words)) for m in ("S0", "S1", "S2")]
    analyzers += [("lemma", tokenize_lemma), ("stem", tokenize_stem)]
    experiments = {name: train_and_eval(train, val, analyzer) for name, analyzer in analyzers}
    experiments = {k: {kk: vv for kk, vv in row.items() if kk in ("accuracy", "macro_f1", "f1_per_class", "n_features")} for k, row in experiments.items()}
    for name, use in (("no_ner", False), ("ner", True)):
        out = eval_ner(train, val, use)
        experiments[name] = {k: out[k] for k in ("accuracy", "macro_f1", "f1_per_class", "n_features")}
    raw_train = [dict(r, text_norm=r["text"]) for r in read_rows(ROOT / "data/splits/train.csv")]
    raw_val = [dict(r, text_norm=r["text"]) for r in read_rows(ROOT / "data/splits/val.csv")]
    experiments["no_normalization"] = {
        k: train_and_eval(raw_train, raw_val, tokenize_space)[k]
        for k in ("accuracy", "macro_f1", "f1_per_class", "n_features")
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "preprocessing_results.json").write_text(json.dumps(experiments, ensure_ascii=False, indent=2) + "\n")
    with (REPORTS / "preprocessing_results.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "accuracy", "macro_f1", "n_features"])
        w.writerows((n, r["accuracy"], r["macro_f1"], r["n_features"]) for n, r in experiments.items())

    best = evaluation["best"]
    result = evaluation["results"][best]
    (ROOT / "README.md").write_text(
        f"""# فاز ۱ — گروه ب

۲۱۰ پرسش فارسی خام و برچسب‌خورده؛ ۷۰ نمونه در هر کلاس.

## نصب و اجرای کامل
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/run_all.py
```
ترتیب اجرا: split_data، preprocess، tokenization، stopwords، lemmatization، ner، configs، baseline، evaluate، build_reports.

## داده تحویلی خام
- data/raw/questions_group_b.csv: مجموعه کامل ۲۱۰تایی.
- تحویل_فاز1_گروه_ب/questions_development_90pct.csv: ۱۸۹ نمونه توسعه.
- تحویل_فاز1_گروه_ب/test_holdout_10pct.csv: ۲۱ نمونه تست، ۷ مورد از هر کلاس.
- data/processed/: نسخه داخلی دارای text_norm.

ستون‌ها: id، text، label_final، label_level1، label_level2، group_id، forbidden_subtype، topic، notes.
تست در data/dataset_selection.json قفل شده و در آموزش استفاده نمی‌شود. تقسیم گروه‌محور با seed=42 است.

## نتایج فعلی validation
- train / val / holdout: {len(train)} / {len(val)} / 21
- بهترین پیکربندی از P1/P2/P3: {best}
- Accuracy: {result['accuracy']:.3f}
- Macro-F1: {result['macro_f1']:.3f}

P1: فاصله؛ P2: Hazm و S1؛ P3: P2 همراه Lemma و NER.

## خروجی‌ها
- reports/evaluation.json
- reports/preprocessing_results.csv
- reports/validation_predictions.csv
- reports/confusion_matrix.png
- models/: بردارساز، مدل و تنظیمات منتخب
""",
        encoding="utf-8",
    )
    print("نتایج پیش‌پردازش ذخیره شد:", best)


if __name__ == "__main__":
    main()
