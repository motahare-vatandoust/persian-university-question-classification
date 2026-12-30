#!/usr/bin/env python3
"""Regenerate phase-one documentation from the current data and experiments."""
import csv
import json
from collections import Counter
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from tokenization import train_and_eval, tokenize_space, tokenize_hazm
from lemmatization import tokenize_lemma, tokenize_stem
from stopwords import load_word_list, make_analyzer
from ner import train_and_eval as eval_ner
from preprocess import normalize

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
LABELS = ['irrelevant', 'related_allowed', 'related_forbidden']


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def word_report(markdown, path):
    doc = Document()
    section = doc.sections[0]
    section.top_margin = section.bottom_margin = Inches(.65)
    style = doc.styles['Normal']
    style.font.name = 'Tahoma'
    style.font.size = Pt(10)
    current_table = None
    for line in markdown.splitlines():
        if line.startswith('|'):
            cells = [x.strip() for x in line.strip('|').split('|')]
            if all(x == '---' for x in cells):
                continue
            if current_table is None:
                current_table = doc.add_table(rows=0, cols=len(cells))
                current_table.style = 'Table Grid'
                bidi = OxmlElement('w:bidiVisual')
                current_table._tbl.tblPr.append(bidi)
            for cell, text in zip(current_table.add_row().cells, cells):
                cell.text = text
            continue
        current_table = None
        if not line:
            continue
        if line.startswith('#'):
            level = len(line) - len(line.lstrip('#'))
            doc.add_heading(line.lstrip('# '), level=min(level, 3))
        else:
            doc.add_paragraph(line.replace('`', ''))
    for par in list(doc.paragraphs) + [p for t in doc.tables for r in t.rows for c in r.cells for p in c.paragraphs]:
        par.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        bidi = OxmlElement('w:bidi')
        par._p.get_or_add_pPr().append(bidi)
        par.paragraph_format.space_after = Pt(5)
        for run in par.runs:
            run.font.name = 'Tahoma'
            run._element.get_or_add_rPr().rFonts.set(qn('w:cs'), 'Tahoma')
    doc.save(path)


def main():
    raw = read(ROOT / 'data/raw/questions_group_b.csv')
    parts = {name: read(ROOT / f'data/splits/{name}.csv') for name in ('train', 'val', 'test_holdout_10pct')}
    train, val = [read(ROOT / f'data/processed/{name}.csv') for name in ('train', 'val')]
    evaluation = json.loads((REPORTS / 'evaluation.json').read_text())
    best = evaluation['best']
    results = evaluation['results']
    result = results[best]
    words = [load_word_list(ROOT / 'data/stopwords' / name) for name in ('fa_stopwords.txt', 'question_words.txt', 'negation_words.txt')]
    analyzers = [('space', tokenize_space), ('hazm', tokenize_hazm)]
    analyzers += [(mode, make_analyzer(mode, *words)) for mode in ('S0', 'S1', 'S2')]
    analyzers += [('lemma', tokenize_lemma), ('stem', tokenize_stem)]
    experiments = {name: train_and_eval(train, val, analyzer) for name, analyzer in analyzers}
    for name, use in [('no_ner', False), ('ner', True)]:
        r = eval_ner(train, val, use)
        experiments[name] = {k: v for k, v in r.items() if k in ('accuracy', 'macro_f1', 'f1_per_class', 'n_features')}
    raw_train = [dict(r, text_norm=r['text']) for r in parts['train']]
    raw_val = [dict(r, text_norm=r['text']) for r in parts['val']]
    experiments['no_normalization'] = train_and_eval(raw_train, raw_val, tokenize_space)
    (REPORTS / 'preprocessing_results.json').write_text(json.dumps(experiments, ensure_ascii=False, indent=2) + '\n')
    with (REPORTS / 'preprocessing_results.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['experiment', 'accuracy', 'macro_f1', 'n_features'])
        w.writerows((name, r['accuracy'], r['macro_f1'], r['n_features']) for name, r in experiments.items())

    counts = Counter(r['label_final'] for r in raw)
    subtype = Counter(r['forbidden_subtype'] for r in raw if r['forbidden_subtype'])
    groups = Counter(r['group_id'] for r in raw)
    source = {'بازنویسی': sum(n-1 for n in groups.values()),
              'مثال صورت تمرین': sum('صورت تمرین' in r['notes'] and 'بازنویسی' not in r['notes'] for r in raw)}
    source['سایر نمونه‌های ساخته‌شده/مصنوعی'] = len(raw) - sum(source.values())
    preds = read(REPORTS / 'validation_predictions.csv')
    errors = [r for r in preds if r['gold'] != r['prediction']]
    kinds = Counter(r['error_kind'] for r in errors)
    hardest = min(LABELS, key=lambda x: result['per_f1'][x])
    header = '# گزارش فاز ۱ — گروه ب\n\nمطهره وطن‌دوست | شماره دانشجویی: 405443193 | گروه یک‌نفره\n'
    data_section = f'''\n## ۱. مسئله و داده
هدف، رده‌بندی پرسش‌های فارسی به نامرتبط، مرتبط-مجاز و مرتبط-غیرمجاز است. پرسش ترکیبی با حداقل یک بخش دانشگاهی مرتبط محسوب می‌شود؛ بدزبانی، درخواست اطلاعات خصوصی و درخواست آسیب یا سوءاستفاده در پرسش مرتبط، غیرمجاز است.
نسخه فعلی شامل {len(raw)} پرسش است. هر کلاس ۷۰ نمونه دارد. متن و شناسه‌های اصلی حفظ شده‌اند؛ شناسه‌ها الزاماً پیوسته نیستند.
{table(['کلاس', 'تعداد', 'گروه یکتا'], [(lab, counts[lab], len({r['group_id'] for r in raw if r['label_final']==lab})) for lab in LABELS])}
زیرنوع‌های غیرمجاز: {', '.join(f'{k}: {v}' for k,v in sorted(subtype.items()))}.
{table(['منبع طبق notes و خوشه‌ها', 'تعداد'], source.items())}
نمونه واقعی از کانال دانشجویی گردآوری نشده است. طبق گزارش اولیه، نمونه‌ها پیش از ارزیابی بازبینی شده‌اند. در این به‌روزرسانی، اعتبار ستون‌ها، نبود متن تکراری و یکپارچگی گروه‌ها به‌صورت ماشینی کنترل شد؛ بازبینی انسانی جدید ادعا نمی‌شود.
برای کاهش اندازه، از هر کلاس ۱۶ نمونه تک‌عضوی بدون یادداشت حذف شد و موضوع‌های پرتعداد و توازن زیرنوع‌ها در انتخاب لحاظ شدند. همه خوشه‌های بازنویسی و نمونه‌های دارای یادداشت حفظ شدند. انتخاب بر اساس نتیجه مدل نبود. شناسه‌های حذف‌شده و holdout ثابت در data/dataset_selection.json ثبت شده‌اند.
## ۲. تقسیم داده و تحویل خام
{table(['بخش', 'تعداد', 'نامرتبط', 'مجاز', 'غیرمجاز'], [(name, len(rows), *[sum(r['label_final']==lab for r in rows) for lab in LABELS]) for name, rows in parts.items()])}
تست شامل دقیقاً ۷ نمونه از هر کلاس، مجموعاً ۲۱ نمونه است؛ این نمونه‌ها زیرمجموعه holdout قبلی‌اند. نمونه‌ای از holdout قبلی به آموزش منتقل نشده است. بقیه داده با seed=42 در سطح group_id به train و validation تقسیم می‌شود. هیچ شناسه یا گروهی بین بخش‌ها مشترک نیست.
داده تحویلی خام و برچسب‌خورده است: ستون text دست‌نخورده باقی مانده و text_norm در بسته تحویل نیست. فایل questions_development_90pct.csv شامل ۱۸۹ نمونه و test_holdout_10pct.csv شامل ۲۱ نمونه در پوشه تحویل_فاز1_گروه_ب قرار دارند. فایل کامل خام در data/raw/questions_group_b.csv است. واژگان TF-IDF فقط از train ساخته می‌شود.
'''
    processing = f'''\n## ۳. پیش‌پردازش و طراحی آزمایش
Normalization شامل یکسان‌سازی حروف، اعداد، نیم‌فاصله، علامت سؤال و lowercase است؛ {sum(r['text'] != normalize(r['text']) for r in raw)} متن در کل داده تغییر می‌کند. خروجی داخلی در data/processed نگهداری می‌شود.
توکنایزر فاصله و Hazm، حذف ایست‌واژه، Lemma، Stem و NER قاعده‌محور بررسی شدند. S0 بدون حذف، S1 حذف ایست‌واژه با حفظ پرسشی/نفی و S2 حذف هر سه گروه است. فهرست ایست‌واژه از واژه‌های تابعی و آمار train ساخته می‌شود. NER برای درس، دانشکده، مقطع، استاد و تاریخ پنج ویژگی حضور و یک شمارنده استخراج می‌کند.
در همه آزمایش‌ها split، TF-IDF تک‌گرامی و Logistic Regression ثابت است. مرجع آزمایش‌های S0/S1/S2، Lemma/Stem و NER، Hazm بدون حذف ایست‌واژه و بدون لم است. no_normalization با space مقایسه می‌شود.
{table(['آزمایش', 'Accuracy', 'Macro-F1', 'تعداد ویژگی'], [(name, f"{r['accuracy']:.3f}", f"{r['macro_f1']:.3f}", r['n_features']) for name,r in experiments.items()])}
## ۴. انتخاب پیکربندی و baseline
P1: نرمال‌سازی و توکنایزر فاصله. P2: نرمال‌سازی و Hazm با S1. P3: همان P2 همراه Lemma و NER. انتخاب baseline صرفاً از این سه پیکربندی با Macro-F1 اعتبارسنجی انجام می‌شود؛ آزمایش‌های منفرد جدول قبل تحلیل مؤلفه‌ها هستند.
{table(['پیکربندی', 'Accuracy', 'Macro-Precision', 'Macro-Recall', 'Macro-F1'], [(name, *[f"{r[k]:.3f}" for k in ('accuracy','macro_p','macro_r','macro_f1')]) for name,r in results.items()])}
پیکربندی منتخب: {best}. تنظیمات TF-IDF: ngram_range=(1,1)، min_df=1، max_df=0.95، sublinear_tf=True. طبقه‌بند: LogisticRegression با max_iter=1000، random_state=42 و بدون class_weight. آموزش روی {len(train)} و اعتبارسنجی روی {len(val)} نمونه انجام شده است.
'''
    performance = f'''\n## ۵. ارزیابی منتخب و خطاها
{table(['کلاس', 'Precision', 'Recall', 'F1', 'Support'], [(lab, *[f"{result[k][lab]:.3f}" for k in ('per_p','per_r','per_f1')], result['support'][lab]) for lab in LABELS])}
ماتریس درهم‌ریختگی، سطر واقعی و ستون پیش‌بینی:
{table(['واقعی / پیش‌بینی', *LABELS], [(lab, *row) for lab,row in zip(LABELS,result['cm'])])}
سخت‌ترین کلاس بر اساس F1: {hardest}. تعداد خطا: {len(errors)}؛ نامرتبط/مرتبط: {kinds['نامرتبط/مرتبط']} و مجاز/غیرمجاز: {kinds['مجاز/غیرمجاز']}. درستی سطح اول: {len(val)-kinds['نامرتبط/مرتبط']} از {len(val)}.
{table(['شناسه', 'متن', 'واقعی', 'پیش‌بینی', 'نوع خطا'], [(r['id'],r['text'],r['gold'],r['prediction'],r['error_kind']) for r in errors[:5]])}
نمونه‌های بالا خطاهای واقعی اجرای فعلی هستند؛ صرف مشاهده آن‌ها علت قطعی خطا را اثبات نمی‌کند. نتیجه به split و اندازه کوچک validation حساس است و با اعداد نسخه قبلی مستقیماً قابل مقایسه نیست.
## ۶. محدودیت‌ها و اجرا
سهم زیاد داده مصنوعی، اندازه کوچک مجموعه، ابهام مرز دانش عمومی/دانشگاهی و محدودیت NER واژه‌نامه‌ای از محدودیت‌ها هستند. قواعد برچسب فعلی حفظ شده‌اند؛ نمونه‌های دانش عمومی در گزارش قبلی نامرتبط فرض شده‌اند و این مرز باید هنگام تجمیع داده با دستورالعمل مشترک تطبیق داده شود.
کاهش داده به‌معنی بازبینی تازه کیفیت برچسب‌ها نیست. بازنمایی‌های زبانی و طبقه‌بندی سلسله‌مراتبی در فازهای بعد بررسی می‌شوند.
اجرا از ریشه پروژه: python src/run_all.py پس از نصب requirements.txt در محیط مجازی. نتایج ماشین‌خوان در reports/evaluation.json و reports/preprocessing_results.csv و پیش‌بینی‌ها در reports/validation_predictions.csv هستند. مدل‌ها در models/ و نمودار در reports/confusion_matrix.png ذخیره می‌شوند.
'''
    full = header + data_section + processing + performance
    short = header.replace('گزارش فاز', 'گزارش خلاصه فاز') + data_section + processing + performance
    # Both deliverable Word names stay synchronized with the current experiment.
    (REPORTS / 'فاز1_گزارش.md').write_text(full, encoding='utf-8')
    (ROOT / 'فاز1_گروه_ب.md').write_text(full, encoding='utf-8')
    word_report(full, ROOT / 'گزارش_بخش_داده_گروه_ب.docx')
    # Short report omits detailed source/method prose and individual error examples.
    short = header.replace('گزارش فاز', 'گزارش خلاصه فاز') + '\n## داده و تقسیم\n'
    short += f'۲۱۰ پرسش؛ ۷۰ نمونه در هر کلاس. train={len(train)}، validation={len(val)}، holdout=21. تقسیم با حفظ گروه‌های بازنویسی و seed=42 انجام شده است. داده تحویلی خام و بدون text_norm است.\n'
    short += processing + '\n## نتیجه\n'
    short += table(['واقعی / پیش‌بینی', *LABELS], [(lab, *row) for lab,row in zip(LABELS,result['cm'])])
    short += f'\nبهترین پیکربندی {best} با Accuracy={result["accuracy"]:.3f} و Macro-F1={result["macro_f1"]:.3f} است. {len(errors)} خطا وجود دارد؛ {kinds["نامرتبط/مرتبط"]} خطای سطح اول و {kinds["مجاز/غیرمجاز"]} خطای مجاز/غیرمجاز. سخت‌ترین کلاس {hardest} است.\n'
    short += 'محدودیت‌ها: داده عمدتاً مصنوعی، validation کوچک و NER قاعده‌محور. اجرای کامل: python src/run_all.py. جزئیات در reports/فاز1_گزارش.md.\n'
    (REPORTS / 'فاز1_خلاصه.md').write_text(short, encoding='utf-8')
    word_report(short, ROOT / 'گزارش_فاز1_خلاصه_گروه_ب.docx')
    readme = f'''# فاز ۱ — گروه ب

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
- train / val / holdout: {len(train)} / {len(val)} / 21
- بهترین پیکربندی از P1/P2/P3: {best}
- Accuracy: {result['accuracy']:.3f}
- Macro-F1: {result['macro_f1']:.3f}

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
'''
    (ROOT / 'README.md').write_text(readme, encoding='utf-8')
    print('Reports and README regenerated:', best, len(raw), len(train), len(val))


if __name__ == '__main__':
    main()
