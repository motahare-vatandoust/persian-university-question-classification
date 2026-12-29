# فاز ۱ — گروه ب

رده‌بندی پرسش‌های دانشگاهی: نامرتبط / مرتبط-مجاز / مرتبط-غیرمجاز.

گزارش فاز ۱: `گزارش_بخش_داده_گروه_ب.docx`

فایل ۱۰ درصد تست تحویل جداگانه: `data/splits/test_holdout_10pct.csv`

این فایل در آموزش، انتخاب پیش‌پردازش و ارزیابی validation استفاده نمی‌شود.

## نصب

از ریشه پروژه:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

بعد از فعال کردن محیط، دستورها را با `python` اجرا کنید. `python3` سیستم ممکن است `hazm` نداشته باشد.

## اجرای کامل از صفر

یک دستور برای کل مسیر فاز ۱:

```bash
python src/run_all.py
```

همین مراحل را می‌توان جدا هم اجرا کرد. ترتیب زیر را رعایت کنید. خروجی هر مرحله ورودی مرحله بعد است.

```bash
python src/split_data.py
python src/preprocess.py
python src/tokenization.py
python src/stopwords.py
python src/lemmatization.py
python src/ner.py
python src/configs.py
python src/baseline.py
python src/evaluate.py
```

اگر فقط baseline و ارزیابی لازم است و فایل‌های میانی از قبل ساخته شده‌اند:

```bash
python src/split_data.py
python src/preprocess.py
python src/stopwords.py
python src/baseline.py
python src/evaluate.py
```

`src/stopwords.py` فهرست ایست‌واژه را می‌سازد. `src/evaluate.py` برای مقایسه P2 و P3 به همان فهرست نیاز دارد.

خروجی مورد انتظار روی validation بعد از اجرای کامل:

| مورد | مقدار |
|---|---|
| train / val / holdout | ۱۹۵ / ۳۶ / ۲۷ |
| بهترین پیکربندی | P1 |
| Accuracy | ۰٫۷۵۰ |
| Macro-F1 | ۰٫۷۵۶ |

مدل در `models/` و ماتریس درهم‌ریختگی در `reports/confusion_matrix_p1.png` ذخیره می‌شود.

## نقش فایل‌ها

| مسیر | نقش |
|---|---|
| `data/raw/questions_group_b.csv` | ۲۵۸ پرسش برچسب‌خورده |
| `data/splits/train.csv` | آموزش؛ ۱۹۵ نمونه |
| `data/splits/val.csv` | اعتبارسنجی و انتخاب پیکربندی؛ ۳۶ نمونه |
| `data/splits/test_holdout_10pct.csv` | ۱۰٪ هر کلاس برای تحویل؛ ۲۷ نمونه |
| `data/processed/` | همان فایل‌ها با ستون `text_norm` |
| `data/stopwords/` | ایست‌واژه، کلمات پرسشی و نفی |
| `data/ner/` | فهرست درس، دانشکده و مقطع |
| `models/baseline_tfidf.joblib` | بردارساز آموزش‌دیده روی train |
| `models/baseline_logreg.joblib` | Logistic Regression |
| `models/baseline_config.json` | پیش‌پردازش قفل‌شده P1 و تنظیمات ثابت |
| `reports/confusion_matrix_p1.png` | ماتریس درهم‌ریختگی baseline روی validation |
| `گزارش_بخش_داده_گروه_ب.docx` | گزارش فاز ۱ برای تحویل |

تقسیم روی `group_id` و جدا برای هر کلاس است. `random_state` برابر ۴۲ است.

## ستون‌های داده

| ستون | توضیح |
|---|---|
| `id` | شناسه یکتا مثل `B0001` |
| `text` | متن اصلی پرسش |
| `text_norm` | متن بعد از Normalization؛ ورودی مدل |
| `label_final` | `irrelevant` یا `related_allowed` یا `related_forbidden` |
| `label_level1` | `irrelevant` یا `related` |
| `label_level2` | برای نامرتبط خالی؛ برای مرتبط `allowed` یا `forbidden` |
| `group_id` | خوشه سؤال اصلی و بازنویسی آن |
| `forbidden_subtype` | فقط برای غیرمجاز: `insult` یا `private` یا `harm` |
| `topic` | موضوع تقریبی |
| `notes` | توضیح مورد مرزی یا منبع نمونه |

در هر کلاس حدود نیمی از نمونه‌ها محاوره‌ای‌اند. پایان جمله‌ها هم در هر سه کلاس یکسان پخش شده است: ۱۳ نمونه با نقطه، ۶۷ نمونه با علامت سؤال و ۶ نمونه بدون علامت.

برای آموزش از `text_norm` و `label_final` استفاده کنید. فایل‌ها را با UTF-8 بخوانید.

## مراحل

### تقسیم داده

```bash
python src/split_data.py
```

اول ۱۰٪ هر کلاس برای تست تحویل جدا می‌شود. باقی‌مانده به train و validation تقسیم می‌شود.

### Normalization

```bash
python src/preprocess.py
```

خروجی در `data/processed/` با ستون `text_norm` ذخیره می‌شود.

### Tokenization

```bash
python src/tokenization.py
```

توکنایز فاصله و Hazm روی validation مقایسه می‌شوند. فایل تست تحویل خوانده نمی‌شود.

### Stopword

```bash
python src/stopwords.py
```

سه پیکربندی مقایسه می‌شوند: S0 بدون حذف، S1 حذف ایست‌واژه با حفظ پرسشی/نفی، S2 حذف هر سه گروه.

### Lemma / Stem

```bash
python src/lemmatization.py
```

بدون ریشه‌یابی، `Lemmatizer` هضم و `Stemmer` هضم مقایسه می‌شوند.

### NER

```bash
python src/ner.py
```

ویژگی‌های قاعده‌محور درس، دانشکده، مقطع، استاد و تاریخ به TF-IDF اضافه می‌شوند و با حالت بدون NER مقایسه می‌شوند.

### پیکربندی P1 / P2 / P3

```bash
python src/configs.py
```

معیار انتخاب Macro-F1 روی validation است. P1 توکنایز فاصله است. P2 توکنایز Hazm با S1 است. P3 همان P2 به‌علاوه lemmatization و NER است.

### Baseline

```bash
python src/baseline.py
```

پیش‌پردازش روی بهترین پیکربندی قفل می‌شود: P1. بازنمایی TF-IDF تک‌گرامی است و طبقه‌بند Logistic Regression چندکلاسه. آموزش فقط روی train است.

تنظیمات TF-IDF: `ngram_range=(1, 1)`، `min_df=1`، `max_df=0.95`، `sublinear_tf=True`.

تنظیمات Logistic Regression: `max_iter=1000`، `random_state=42`. `class_weight` استفاده نشده است.

### ارزیابی

```bash
python src/evaluate.py
```

روی validation این معیارها چاپ می‌شوند: Accuracy، Precision و Recall ماکرو و هر کلاس، Macro-F1، F1 هر کلاس و Confusion Matrix. سه پیکربندی P1/P2/P3 هم مقایسه می‌شوند. ماتریس بهترین پیکربندی در `reports/confusion_matrix_p1.png` ذخیره می‌شود.
