# فاز ۱ — گروه ب

رده‌بندی پرسش‌های دانشگاهی: نامرتبط / مرتبط-مجاز / مرتبط-غیرمجاز.

## تقسیم داده

```bash
python3 src/split_data.py
```

| فایل | نقش |
|---|---|
| `data/splits/test_holdout_10pct.csv` | ۱۰٪ هر کلاس برای تحویل |
| `data/splits/train.csv` | آموزش آزمایش‌های فاز ۱ |
| `data/splits/val.csv` | اعتبارسنجی و انتخاب پیکربندی |

تقسیم روی `group_id` و به‌صورت جدا برای هر کلاس انجام شده است. seed برابر ۴۲ است.

## پیش‌پردازش — Normalization

```bash
python3 src/preprocess.py
```

خروجی در `data/processed/` با ستون `text_norm` ذخیره می‌شود.

## پیش‌پردازش — Tokenization

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/tokenization.py
```

دو توکنایزر فاصله و Hazm روی `text_norm` مقایسه می‌شوند. توکنایزر مدل زبانی برای هفته FaBERT/ParsBERT می‌ماند. مقایسه فقط روی train و validation است.

## پیش‌پردازش — Stopword Removal

```bash
python src/stopwords.py
```

لیست‌ها در `data/stopwords/` ساخته می‌شوند:

| فایل | نقش |
|---|---|
| `fa_stopwords.txt` | ایست‌واژه‌های تابعی؛ پایه Hazm پس از حذف کلمات محتوایی، به‌علاوه واژه‌های کم‌اطلاعات train |
| `question_words.txt` | کلمات پرسشی |
| `negation_words.txt` | کلمات نفی |

سه پیکربندی روی validation مقایسه می‌شوند: S0 بدون حذف، S1 حذف ایست‌واژه با حفظ پرسشی/نفی، S2 حذف هر سه گروه. فهرست فقط از دانش زبانی و آمار train ساخته می‌شود.

## پیش‌پردازش — Stemming / Lemmatization

```bash
python src/lemmatization.py
```

سه حالت با توکنایزر Hazm روی validation مقایسه می‌شوند: بدون ریشه‌یابی، `Lemmatizer` هضم، و `Stemmer` هضم. حذف ایست‌واژه در این آزمایش خاموش است تا فقط اثر شکل صرفی دیده شود.

## پیش‌پردازش — NER

```bash
python src/ner.py
```

NER قاعده‌محور است. فهرست درس، دانشکده و مقطع در `data/ner/` ذخیره می‌شود. الگوهای ساده برای استاد و تاریخ هم استفاده می‌شود. ویژگی‌های `has_course`، `has_faculty`، `has_degree`، `has_professor`، `has_date` و تعداد موجودیت به TF-IDF چسبانده می‌شوند و با حالت بدون NER روی validation مقایسه می‌شوند.

## پیش‌پردازش — پیکربندی‌های P1 / P2 / P3

```bash
python src/configs.py
```

سه پیکربندی کنترل‌شده روی validation مقایسه می‌شوند. معیار انتخاب Macro-F1 است. P1 توکنایز فاصله است. P2 توکنایز Hazm با حذف ایست‌واژه و حفظ پرسشی/نفی است. P3 همان P2 به‌علاوه lemmatization و ویژگی NER است.

## Baseline

```bash
python src/baseline.py
```

پیش‌پردازش روی بهترین پیکربندی P1/P2/P3 قفل می‌شود. بازنمایی TF-IDF تک‌گرامی است و طبقه‌بند Logistic Regression چندکلاسه. آموزش فقط روی train است و ارزیابی روی validation. فایل ۱۰ درصد تست تحویل استفاده نمی‌شود.

خروجی در `models/` ذخیره می‌شود:

| فایل | نقش |
|---|---|
| `baseline_tfidf.joblib` | بردارساز آموزش‌دیده روی train |
| `baseline_logreg.joblib` | مدل طبقه‌بند |
| `baseline_config.json` | پیش‌پردازش و تنظیمات ثابت |

## ارزیابی

```bash
python src/evaluate.py
```

روی validation این معیارها چاپ می‌شوند: Accuracy، Precision و Recall ماکرو و هر کلاس، Macro-F1، F1 هر کلاس و Confusion Matrix. سه پیکربندی P1/P2/P3 هم با همین معیارها مقایسه می‌شوند. ماتریس درهم‌ریختگی بهترین پیکربندی در `reports/confusion_matrix_p1.png` ذخیره می‌شود. فایل ۱۰ درصد تست تحویل در ارزیابی استفاده نمی‌شود.
