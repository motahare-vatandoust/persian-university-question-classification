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
configs بهترین P1/P2/P3 را انتخاب می‌کند؛ baseline همان انتخاب را آموزش می‌دهد. گزارش‌ها نیز از خروجی جدید ساخته می‌شوند.

## داده تحویلی خام
- data/raw/questions_group_b.csv: مجموعه کامل ۲۱۰تایی.
- تحویل_فاز1_گروه_ب/questions_development_90pct.csv: ۱۸۹ نمونه توسعه.
- تحویل_فاز1_گروه_ب/test_holdout_10pct.csv: ۲۱ نمونه تست، ۷ مورد از هر کلاس.
- data/processed/: نسخه داخلی دارای text_norm؛ جزو داده خام تحویلی نیست.

ستون‌ها: id، text، label_final، label_level1، label_level2، group_id، forbidden_subtype، topic، notes. فایل‌ها UTF-8 هستند؛ متن اصلی و شناسه‌ها حفظ شده‌اند.
تست زیرمجموعه holdout قبلی و در data/dataset_selection.json قفل شده است؛ در آموزش و انتخاب مدل استفاده نمی‌شود. تقسیم گروه‌محور با seed=42 است. جزئیات کاهش داده و شناسه‌های حذف‌شده در همان manifest ثبت شده‌اند.

## نتایج فعلی validation
- train / val / holdout: 162 / 27 / 21
- بهترین پیکربندی از P1/P2/P3: P3
- Accuracy: 0.741
- Macro-F1: 0.723

P1: فاصله؛ P2: Hazm و S1؛ P3: P2 همراه Lemma و NER. همه با Normalization و TF-IDF تک‌گرامی + Logistic Regression مقایسه می‌شوند.

## گزارش‌ها و خروجی‌ها
- reports/فاز1_گزارش.md و فاز1_گروه_ب.md: گزارش کامل فعلی.
- گزارش_بخش_داده_گروه_ب.docx: گزارش Word کامل.
- گزارش_فاز1_خلاصه_گروه_ب.docx و reports/فاز1_خلاصه.md: گزارش خلاصه.
- reports/evaluation.json: معیارها و ماتریس هر پیکربندی.
- reports/preprocessing_results.csv: آزمایش‌های مستقل پیش‌پردازش.
- reports/validation_predictions.csv: پیش‌بینی‌های validation.
- reports/confusion_matrix.png: نمودار منتخب.
- models/: بردارساز، مدل و تنظیمات منتخب.

برای استفاده از مدل ذخیره‌شده، src را در PYTHONPATH قرار دهید تا توابع analyzer هنگام joblib.load قابل دسترسی باشند. اگر ner در baseline_config.json فعال است، شش ویژگی feature_matrix نیز باید به خروجی بردارساز افزوده شوند.
