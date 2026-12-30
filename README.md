# فاز ۱ — گروه ب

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
- train / val / holdout: 162 / 27 / 21
- بهترین پیکربندی از P1/P2/P3: P3
- Accuracy: 0.741
- Macro-F1: 0.738

P1: فاصله؛ P2: Hazm و S1؛ P3: P2 همراه Lemma و NER.

## خروجی‌ها
- reports/evaluation.json
- reports/preprocessing_results.csv
- reports/validation_predictions.csv
- reports/confusion_matrix.png
- models/: بردارساز، مدل و تنظیمات منتخب
