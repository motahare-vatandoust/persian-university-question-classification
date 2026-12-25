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
