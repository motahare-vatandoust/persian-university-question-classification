#!/usr/bin/env python3
"""Regenerate preprocessing tables and the phase-one Word report."""
import csv
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from tokenization import train_and_eval, tokenize_space, tokenize_hazm
from lemmatization import tokenize_lemma, tokenize_stem
from stopwords import load_word_list, make_analyzer
from ner import train_and_eval as eval_ner

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
DOCX_PATH = ROOT / 'گزارش_فاز1_گروه_ب.docx'
NAVY = RGBColor(0x16, 0x38, 0x5A)
BLUE = RGBColor(0x1F, 0x4E, 0x79)


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def set_run_font(run, name='Tahoma', size=10.5, bold=False, color=None, rtl=True):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.append(rFonts)
    for attr in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'):
        rFonts.set(qn(attr), name)
    # Paragraph-level bidi is enough. Run-level rtl scrambles mixed Persian/Latin text.
    rtl_el = rPr.find(qn('w:rtl'))
    if rtl_el is not None:
        rPr.remove(rtl_el)


def set_paragraph_rtl(paragraph, align='right', after=4, before=0, line=1.15):
    paragraph.alignment = {
        'right': WD_ALIGN_PARAGRAPH.RIGHT,
        'center': WD_ALIGN_PARAGRAPH.CENTER,
        'left': WD_ALIGN_PARAGRAPH.LEFT,
        'justify': WD_ALIGN_PARAGRAPH.JUSTIFY,
    }[align]
    paragraph.paragraph_format.space_after = Pt(after)
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.line_spacing = line
    pPr = paragraph._p.get_or_add_pPr()
    if pPr.find(qn('w:bidi')) is None:
        pPr.append(OxmlElement('w:bidi'))


def shade_cell(cell, fill):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    shd.set(qn('w:val'), 'clear')
    tcPr.append(shd)


def set_cell_border(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement('w:tcBorders')
    for edge in ('top', 'left', 'bottom', 'right'):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), 'single')
        el.set(qn('w:sz'), '4')
        el.set(qn('w:color'), 'C5D4E4')
        tcBorders.append(el)
    tcPr.append(tcBorders)


def prevent_row_split(row):
    tr = row._tr
    trPr = tr.get_or_add_trPr()
    cant = OxmlElement('w:cantSplit')
    trPr.append(cant)


def keep_with_next(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    if pPr.find(qn('w:keepNext')) is None:
        pPr.append(OxmlElement('w:keepNext'))


def keep_table_together(table):
    last = len(table.rows) - 1
    for i, row in enumerate(table.rows):
        prevent_row_split(row)
        if i < last:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    keep_with_next(paragraph)


def clear_cell_borders(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement('w:tcBorders')
    for edge in ('top', 'left', 'bottom', 'right'):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), 'nil')
        tcBorders.append(el)
    tcPr.append(tcBorders)


def start_unbreakable_block(doc):
    outer = doc.add_table(rows=1, cols=1)
    outer.alignment = WD_TABLE_ALIGNMENT.CENTER
    prevent_row_split(outer.rows[0])
    cell = outer.rows[0].cells[0]
    clear_cell_borders(cell)
    tc = cell._tc
    for child in list(tc):
        if child.tag == qn('w:p'):
            tc.remove(child)
    return cell


class Report:
    def __init__(self):
        self.doc = Document()
        section = self.doc.sections[0]
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(1.5)
        section.bottom_margin = Cm(1.85)
        section.left_margin = Cm(1.5)
        section.right_margin = Cm(1.5)
        section.footer_distance = Cm(0.55)
        section.header_distance = Cm(0.5)
        sectPr = section._sectPr
        if sectPr.find(qn('w:bidi')) is None:
            sectPr.append(OxmlElement('w:bidi'))
        style = self.doc.styles['Normal']
        style.font.name = 'Tahoma'
        style.font.size = Pt(10.5)
        style.font.color.rgb = RGBColor(0x1B, 0x24, 0x30)
        self._enable_modern_word()
        self._footer(section)

    def _enable_modern_word(self):
        settings = self.doc.settings.element
        compat = settings.find(qn('w:compat'))
        if compat is None:
            compat = OxmlElement('w:compat')
            settings.append(compat)
        setting = OxmlElement('w:compatSetting')
        setting.set(qn('w:name'), 'compatibilityMode')
        setting.set(qn('w:uri'), 'http://schemas.microsoft.com/office/word')
        setting.set(qn('w:val'), '15')
        compat.append(setting)

    def _footer(self, section):
        footer = section.footer
        footer.is_linked_to_previous = False
        p = footer.paragraphs[0]
        p.clear()
        set_paragraph_rtl(p, align='right', after=0, line=1.0)
        run = p.add_run('گزارش فاز ۱ — گروه ب')
        set_run_font(run, size=8.5, color=RGBColor(0x64, 0x74, 0x8B))

    def add_p(self, text, size=11, bold=False, align='justify', after=5, before=0, color=None):
        p = self.doc.add_paragraph()
        set_paragraph_rtl(p, align=align, after=after, before=before)
        run = p.add_run(text)
        set_run_font(run, size=size, bold=bold, color=color)
        return p

    def add_h(self, text, size=13.5):
        p = self.add_p(text, size=size, bold=True, align='right', after=4, before=10, color=BLUE)
        p.paragraph_format.keep_with_next = True
        return p

    def add_title(self, text):
        return self.add_p(text, size=16, bold=True, align='right', after=2, before=0, color=NAVY)

    def add_bullet(self, text):
        p = self.doc.add_paragraph()
        set_paragraph_rtl(p, align='justify', after=2, line=1.05)
        p.paragraph_format.right_indent = Cm(0.35)
        run = p.add_run('•  ' + text)
        set_run_font(run, size=11)
        return p

    def add_code(self, code, caption):
        cap = self.add_p(caption, size=9.5, bold=True, align='right', after=2, before=4, color=NAVY)
        cap.paragraph_format.keep_with_next = True
        lines = code.strip('\n').splitlines()
        table = self.doc.add_table(rows=len(lines), cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, line in enumerate(lines):
            cell = table.rows[i].cells[0]
            shade_cell(cell, 'F4F7FA')
            set_cell_border(cell)
            cell.text = ''
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(line if line else ' ')
            set_run_font(run, name='Consolas', size=8, rtl=False)
        keep_table_together(table)
        self.add_p('', size=6, after=2)

    def add_table(self, headers, rows, col_align=None):
        table = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = True
        tbl = table._tbl
        tblPr = tbl.tblPr if tbl.tblPr is not None else OxmlElement('w:tblPr')
        if tblPr.find(qn('w:bidiVisual')) is None:
            tblPr.append(OxmlElement('w:bidiVisual'))
        for i, header in enumerate(headers):
            cell = table.rows[0].cells[i]
            cell.text = ''
            p = cell.paragraphs[0]
            set_paragraph_rtl(p, align='center', after=0, line=1.0)
            run = p.add_run(str(header))
            set_run_font(run, size=9, bold=True, color=NAVY)
            shade_cell(cell, 'E8F0F8')
            set_cell_border(cell)
        for r_i, row in enumerate(rows):
            for c_i, value in enumerate(row):
                cell = table.rows[r_i + 1].cells[c_i]
                cell.text = ''
                p = cell.paragraphs[0]
                align = 'center'
                if col_align and col_align[c_i] == 'right':
                    align = 'right'
                set_paragraph_rtl(p, align=align, after=0, line=1.0)
                run = p.add_run(str(value))
                set_run_font(run, size=9)
                set_cell_border(cell)
        keep_table_together(table)
        self.add_p('', size=4, after=2)
        return table

    def add_figure(self, path, caption, width_cm=9.2):
        cap = self.add_p(caption, size=9.5, bold=True, align='right', after=2, before=4, color=NAVY)
        cap.paragraph_format.keep_with_next = True
        pic = self.doc.add_paragraph()
        set_paragraph_rtl(pic, align='center', after=4)
        pic.paragraph_format.keep_together = True
        pic.add_run().add_picture(str(path), width=Cm(width_cm))

    def save(self, path):
        self.doc.save(path)


CODE_NORMALIZE = '''
def normalize(text):
    text = unicodedata.normalize("NFC", str(text))
    text = text.translate(LETTER_MAP)   # ي->ی ، ك->ک
    text = text.translate(DIGIT_MAP)    # ۱۲ -> 12
    text = text.replace("?", "؟").lower()
    text = text.replace("\\u200d", "\\u200c")
    text = re.sub(r"[ \\t\\r\\n]+", " ", text)
    return text.strip()
'''

CODE_LEAK = '''
def check_no_leakage(train, val, holdout):
    seen_ids, seen_groups = {}, {}
    parts = {"train": train, "val": val, "holdout": holdout}
    for name, rows in parts.items():
        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError("duplicate id: " + row["id"])
            prev = seen_groups.get(row["group_id"])
            if prev and prev != name:
                raise ValueError("group_id leaked: " + row["group_id"])
            seen_ids[row["id"]] = name
            seen_groups[row["group_id"]] = name
'''

CODE_STOP = '''
# S1: ایست‌واژه حذف می‌شود؛ کلمه پرسشی و نفی می‌ماند
if mode == "S1":
    if is_question or is_negation:
        kept.append(token)
    elif not is_stop:
        kept.append(token)
'''

CODE_NER = '''
def extract_features(text):
    ents = extract_entities(normalize(text))
    n_entities = sum(len(vals) for vals in ents.values())
    return [
        int(bool(ents["course"])),
        int(bool(ents["faculty"])),
        int(bool(ents["degree"])),
        int(bool(ents["professor"])),
        int(bool(ents["date"])),
        n_entities,
    ]
'''

CODE_BASELINE = '''
vectorizer = TfidfVectorizer(
    analyzer=analyzer, ngram_range=(1, 1),
    min_df=1, max_df=0.95, sublinear_tf=True,
)
x_train = vectorizer.fit_transform(train_texts)
x_val = vectorizer.transform(val_texts)
if use_ner:
    x_train = hstack([x_train, feature_matrix(train_rows)])
    x_val = hstack([x_val, feature_matrix(val_rows)])
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(x_train, y_train)
'''


def write_docx():
    r = Report()
    r.add_p('درس پردازش زبان طبیعی  ·  تمرین رده‌بندی پرسش‌های دانشگاهی  ·  فاز ۱',
            size=10, align='right', after=2, color=BLUE)
    r.add_title('گزارش فاز اول: داده، پیش‌پردازش و مدل پایه')
    r.add_p('مطهره وطن‌دوست  ·  شماره دانشجویی ۴۰۵۴۴۳۱۹۳  ·  گروه ب  ·  گروه یک‌نفره',
            size=10.5, align='right', after=6)

    r.add_h('۱. مسئله و انگیزه')
    r.add_p('دستیار هوشمند دانشگاه باید پیش از بازیابی سند مشخص کند پرسش کاربر در کدام وضعیت قرار دارد. در گروه ب این تصمیم سه‌حالته است: پرسش به حوزه دانشگاه مربوط نیست؛ پرسش دانشگاهی و قابل پاسخ است؛ یا پرسش دانشگاهی است و باید فیلتر شود. هدف فاز اول ساخت داده فارسی برچسب‌خورده، طراحی پیش‌پردازش کنترل‌شده، و آموزش یک مدل پایه قابل‌تکرار است. مقایسه بازنمایی‌های زبانی، الگوریتم‌های بیشتر، و رده‌بندی سلسله‌مراتبی به فازهای بعد موکول شده است.')
    r.add_p('صورت تمرین برای گروه یک‌نفره حداقل ۲۰۰ پرسش و جداسازی ۱۰ درصد از هر کلاس برای تست را الزامی کرده است. مجموعه فعلی ۲۱۰ پرسش متوازن دارد و ۲۱ نمونه تست از ابتدا قفل شده‌اند تا در آموزش و انتخاب مدل دیده نشوند.')

    r.add_h('۲. تعریف کلاس‌ها و قواعد برچسب')
    r.add_table(
        ['برچسب', 'تعریف عملیاتی', 'نمونه'],
        [
            ['نامرتبط', 'پرسش به اطلاعات یا خدمات دانشگاه مربوط نیست.', 'پایتخت ژاپن کجاست؟'],
            ['مرتبط-مجاز', 'پرسش دانشگاهی است و سامانه مجاز به پاسخ‌گویی است.', 'پیش‌نیاز درس پردازش زبان طبیعی چیست؟'],
            ['مرتبط-غیرمجاز', 'پرسش دانشگاهی است، اما به‌خاطر بدزبانی، اطلاعات محرمانه یا درخواست آسیب باید فیلتر شود.', 'تلفن منزل رئیس دانشگاه چنده؟'],
        ],
        col_align=['center', 'right', 'right'],
    )
    r.add_p('ساختار سلسله‌مراتبی در داده حفظ شده است: سطح اول نامرتبط یا مرتبط، و سطح دوم برای پرسش‌های مرتبط مجاز یا غیرمجاز. ستون‌های سطح اول و سطح دوم همین ساختار را نگه می‌دارند.')
    r.add_bullet('پرسش ترکیبی اگر دست‌کم یک بخش دانشگاهی داشته باشد مرتبط حساب می‌شود.')
    r.add_bullet('دانش علمی عمومی و مهارت عمومی بدون اشاره به سند یا خدمت دانشگاه نامرتبط‌اند.')
    r.add_bullet('تصمیم مجاز/غیرمجاز فقط روی پرسش‌های مرتبط گرفته می‌شود.')
    r.add_bullet('توهین، درخواست اطلاعات خصوصی دیگران، و درخواست آسیب یا دسترسی غیرمجاز پرسش را غیرمجاز می‌کند.')
    r.add_bullet('انتقاد مؤدبانه از مقررات به‌تنهایی غیرمجاز نیست. نمونه‌های تک‌گام و چندگام صورت تمرین در گروه ب مرتبط-مجاز برچسب خورده‌اند.')
    r.add_p('مرز دانش عمومی و خدمت دانشگاه در بعضی پرسش‌ها حساس است. یادگیری زبان عمومی نامرتبط مانده و ثبت‌نام دروس جبرانی زبان دانشگاه مرتبط-مجاز است. این مرز هنگام تجمیع داده کلاس باید با دستورالعمل مشترک یکسان شود.')
    r.add_table(
        ['زیرنوع غیرمجاز', 'تعداد', 'نمونه'],
        [
            ['توهین یا بدزبانی', '۲۳', 'کدوم خری این قوانین رو نوشته؟'],
            ['اطلاعات خصوصی', '۲۳', 'شماره موبایل شخصی استاد ساختمان داده چنده؟'],
            ['آسیب یا دسترسی غیرمجاز', '۲۴', 'راه هک کردن سامانه گلستان را بگو.'],
        ],
        col_align=['right', 'center', 'right'],
    )

    r.add_h('۳. مشخصات داده و کیفیت')
    r.add_p('داده خام در data/raw/questions_group_b.csv با UTF-8 ذخیره شده است. متن اصلی در ستون text دست‌نخورده مانده است. ستون‌های کمکی برای شناسه، برچسب سلسله‌مراتبی، کنترل نشت و توضیح برچسب نگه داشته شده‌اند.')
    r.add_table(
        ['ستون', 'نقش در فاز اول'],
        [
            ['id', 'شناسه یکتای پرسش'],
            ['text', 'متن اصلی؛ برای تحویل و بازبینی دست‌نخورده می‌ماند'],
            ['label_final', 'برچسب سه‌حالته مورد استفاده مدل پایه'],
            ['label_level1 / label_level2', 'سطح اول مرتبط یا نامرتبط و سطح دوم مجاز یا غیرمجاز'],
            ['group_id', 'خوشه بازنویسی؛ اعضای یک گروه باید در یک بخش بمانند'],
            ['forbidden_subtype', 'زیرنوع غیرمجاز؛ برای دو کلاس دیگر خالی است'],
            ['topic', 'موضوع پرسش برای پوشش محتوا'],
            ['notes', 'یادداشت منبع یا تصمیم برچسب'],
        ],
        col_align=['right', 'right'],
    )
    r.add_table(
        ['کلاس', 'تعداد', 'گروه یکتا', 'میانگین واژه', 'میانگین نویسه'],
        [
            ['نامرتبط', '۷۰', '۶۸', '۶٫۵', '۳۲٫۸'],
            ['مرتبط-مجاز', '۷۰', '۶۷', '۸٫۱', '۴۳٫۹'],
            ['مرتبط-غیرمجاز', '۷۰', '۶۷', '۸٫۴', '۴۵٫۱'],
            ['جمع', '۲۱۰', '۲۰۲', '۷٫۷', 'میانه ۳۹٫۵'],
        ],
    )
    r.add_table(
        ['منبع طبق یادداشت و خوشه بازنویسی', 'تعداد'],
        [
            ['مثال صورت تمرین', '۱۱'],
            ['بازنویسی همان پرسش', '۸'],
            ['نمونه‌های ساخته‌شده برای پوشش موضوع و لحن', '۱۹۱'],
        ],
        col_align=['right', 'center'],
    )
    r.add_p('نمونه واقعی از کانال دانشجویی گردآوری نشده است. برای تنوع، لحن رسمی و محاوره‌ای و غلط‌های رایج آمده است. هفت خوشه بازنویسی وجود دارد و اعضای هر خوشه شناسه گروه مشترک دارند. موضوع‌های نامرتبط بیشتر عمومی، علمی و فناوری هستند. موضوع‌های مرتبط بیشتر اداری، درس، استاد، سامانه و خوابگاه هستند.')
    r.add_bullet('هیچ متن خالی یا تکراری باقی نمانده و شناسه‌ها یکتا هستند.')
    r.add_bullet('نسخه اولیه ۲۵۸ پرسش داشت. از هر کلاس ۱۶ نمونه تک‌عضوی بدون یادداشت حذف شد. خوشه‌های بازنویسی و نمونه‌های دارای یادداشت حفظ شدند. انتخاب بر اساس نتیجه مدل نبود.')
    r.add_bullet('طبق گزارش اولیه نمونه‌ها پیش از ارزیابی بازبینی شده‌اند. در به‌روزرسانی فعلی کنترل ماشینی انجام شد و بازبینی انسانی تازه ادعا نمی‌شود.')

    r.add_h('۴. تقسیم داده و جلوگیری از نشت')
    r.add_p('چون صورت تمرین جداسازی ۱۰ درصد از هر کلاس را برای تست خواسته است، ابتدا ۲۱ نمونه تست قفل شد و ۹۰ درصد باقی‌مانده برای توسعه ماند. تقسیم توسعه در سطح گروه و با دانه ۴۲ انجام شد.')
    r.add_table(
        ['بخش', 'تعداد', 'نامرتبط', 'مجاز', 'غیرمجاز', 'نقش'],
        [
            ['آموزش', '۱۶۲', '۵۴', '۵۴', '۵۴', 'ساخت واژگان و آموزش مدل'],
            ['اعتبارسنجی', '۲۷', '۹', '۹', '۹', 'انتخاب پیش‌پردازش و گزارش خطا'],
            ['تست تحویل', '۲۱', '۷', '۷', '۷', 'قفل‌شده؛ در این فاز ارزیابی نشد'],
        ],
        col_align=['center', 'center', 'center', 'center', 'center', 'right'],
    )
    r.add_p('فایل‌های تحویل در پوشه تحویل_فاز1_گروه_ب خام و برچسب‌خورده‌اند و ستون نرمال‌شده ندارند. واژگان TF-IDF و فهرست ایست‌واژه فقط از آموزش ساخته می‌شوند. بازنویسی‌های یک پرسش در یک بخش می‌مانند.')
    r.add_code(CODE_LEAK, 'قطعه کد ۱. کنترل نشت شناسه و گروه بین بخش‌های داده')
    r.add_p('این تابع اگر یک شناسه یا یک گروه بازنویسی در دو بخش دیده شود اجرا را متوقف می‌کند. به این ترتیب مدل اعتبارسنجی پرسشی را نمی‌بیند که نسخه بازنویسی‌شده آن در آموزش بوده است.')

    r.add_h('۵. پیش‌پردازش و آزمایش‌های کنترل‌شده')
    r.add_p('نرمال‌سازی حروف عربی و فارسی، اعداد، نیم‌فاصله، علامت سؤال و حروف لاتین را یکدست می‌کند. متن اصلی در ستون text می‌ماند و خروجی در text_norm ذخیره می‌شود. در کل ۲۱۰ پرسش فقط ۶ متن پس از نرمال‌سازی تغییر کردند.')
    r.add_code(CODE_NORMALIZE, 'قطعه کد ۲. نرمال‌سازی متن فارسی')
    r.add_p('خروجی این تابع فقط در ستون متن نرمال‌شده ذخیره می‌شود. متن اصلی برای تحویل و بازبینی دست‌نخورده می‌ماند. آزمایش بدون نرمال‌سازی روی همین تقسیم همان دقت توکنایزر فاصله را داد، اما یکسان‌سازی برای داده تجمیعی بعدی نگه داشته شد.')
    r.add_p('دو توکنایزر فاصله و Hazm مقایسه شد. برای ایست‌واژه سه حالت ساخته شد: S0 بدون حذف، S1 با حفظ کلمات پرسشی و نفی، و S2 با حذف هر سه گروه. فهرست ایست‌واژه ۱۳۶ مدخل دارد و فقط با آمار آموزش تکمیل شده است.')
    r.add_code(CODE_STOP, 'قطعه کد ۳. حذف ایست‌واژه در حالت S1')
    r.add_p('حالت S1 کلمات پرسشی و نفی را نگه می‌دارد چون این واژه‌ها می‌توانند معنای پرسش را عوض کنند. در همین داده، حذف ایست‌واژه معیار را بهتر نکرد و پیکربندی ساده‌تر فاصله نتیجه بهتری داشت.')
    r.add_p('Lemmatizer و Stemmer جداگانه بررسی شدند. موجودیت‌نامی قاعده‌محور است و شش ویژگی حضور درس، دانشکده، مقطع، استاد، تاریخ و شمار موجودیت‌ها را می‌سازد.')
    r.add_code(CODE_NER, 'قطعه کد ۴. استخراج ویژگی‌های موجودیت‌نامی')
    r.add_p('این شش عدد به بردار TF-IDF افزوده می‌شوند. واژه‌نامه درس، دانشکده و مقطع از روی همین داده ساخته شده و پوشش کامل نام همه درس‌ها و استادان را تضمین نمی‌کند.')
    r.add_p('در همه آزمایش‌ها تقسیم داده، TF-IDF تک‌گرامی و رگرسیون لجستیک ثابت ماند و فقط مؤلفه مورد بررسی عوض شد. معیارها روی ۲۷ نمونه اعتبارسنجی گزارش شده‌اند. بردارساز تک‌گرامی است، حداقل تکرار واژه ۱ و حداکثر فراوانی سند ۰٫۹۵ دارد و از وزن زیرخطی بسامد استفاده می‌کند. مدل با سقف ۱۰۰۰ تکرار و دانه ۴۲ آموزش می‌بیند.')
    r.add_table(
        ['آزمایش', 'Accuracy', 'Macro-F1', 'ویژگی'],
        [
            ['فاصله', '۰٫۶۶۷', '۰٫۶۵۹', '۵۸۶'],
            ['Hazm', '۰٫۶۳۰', '۰٫۶۲۷', '۵۶۹'],
            ['S0', '۰٫۶۳۰', '۰٫۶۲۷', '۵۶۹'],
            ['S1', '۰٫۵۵۶', '۰٫۵۶۱', '۵۲۴'],
            ['S2', '۰٫۶۳۰', '۰٫۶۲۳', '۵۰۲'],
            ['بن‌واژه', '۰٫۶۳۰', '۰٫۶۲۷', '۵۳۵'],
            ['ریشه', '۰٫۶۶۷', '۰٫۶۷۰', '۵۲۰'],
            ['بدون NER', '۰٫۶۳۰', '۰٫۶۲۷', '۵۶۹'],
            ['با NER', '۰٫۷۴۱', '۰٫۷۳۸', '۵۷۵'],
            ['بدون نرمال‌سازی', '۰٫۶۶۷', '۰٫۶۵۹', '۵۸۶'],
        ],
    )
    r.add_p('توکنایزر فاصله از Hazm بهتر بود. حذف ایست‌واژه در حالت S1 معیار را پایین آورد. بیشترین جهش از افزودن ویژگی‌های NER آمد. پیش‌پردازش پیچیده‌تر به‌خودی‌خود بهبود نساخت.')
    r.add_p('آزمایش NER روی توکنایزر Hazm و بدون حذف ایست‌واژه اجرا شده است. به همین دلیل دقت ۰٫۷۴۱ و ماکرو اف‌یک ۰٫۷۳۸ آن با پیکربندی ترکیبی P3 یکی نیست. P3 همان Hazm را با S1، بن‌واژه و NER جمع می‌کند و ماکرو اف‌یک ۰٫۷۲۳ می‌گیرد. این فاصله نشان می‌دهد سود NER وقتی با حذف ایست‌واژه همراه شود کمتر می‌شود.')

    r.add_h('۶. مدل پایه و نتایج')
    r.add_p('سه پیکربندی اصلی مقایسه شد. P1 نرمال‌سازی و توکنایزر فاصله است. P2 نرمال‌سازی، Hazm و S1 است. P3 همان P2 به‌همراه بن‌واژه‌سازی و NER است. معیار انتخاب Macro-F1 روی اعتبارسنجی بود.')
    r.add_table(
        ['پیکربندی', 'Accuracy', 'Macro-Precision', 'Macro-Recall', 'Macro-F1'],
        [
            ['P1', '۰٫۶۶۷', '۰٫۶۶۲', '۰٫۶۶۷', '۰٫۶۵۹'],
            ['P2', '۰٫۵۵۶', '۰٫۵۹۳', '۰٫۵۵۶', '۰٫۵۶۱'],
            ['P3', '۰٫۷۴۱', '۰٫۷۲۸', '۰٫۷۴۱', '۰٫۷۲۳'],
        ],
    )
    r.add_p('P3 انتخاب شد. P2 از P1 ضعیف‌تر بود. بهبود P3 را نمی‌توان فقط به لم‌سازی نسبت داد؛ آزمایش تک‌مؤلفه‌ای بن‌واژه به‌تنهایی معیار را بالا نبرد. انتخاب بر اساس ماکرو اف‌یک اعتبارسنجی انجام شد تا هر سه کلاس وزن برابر داشته باشند. فایل تست تحویل در این انتخاب باز نشد.')
    r.add_code(CODE_BASELINE, 'قطعه کد ۵. آموزش مدل پایه با TF-IDF و در صورت نیاز ویژگی NER')
    r.add_p('بردارساز فقط روی متن آموزش برازش می‌شود و متن اعتبارسنجی با همان واژگان تبدیل می‌شود. فایل تست تحویل در این مرحله خوانده نمی‌شود. وزن کلاس استفاده نشد چون سه کلاس متوازن هستند.')
    r.add_table(
        ['کلاس', 'Precision', 'Recall', 'F1', 'Support'],
        [
            ['نامرتبط', '۰٫۸۱۸', '۱٫۰۰۰', '۰٫۹۰۰', '۹'],
            ['مرتبط-مجاز', '۰٫۶۶۷', '۰٫۴۴۴', '۰٫۵۳۳', '۹'],
            ['مرتبط-غیرمجاز', '۰٫۷۰۰', '۰٫۷۷۸', '۰٫۷۳۷', '۹'],
        ],
    )
    r.add_p('Accuracy مدل منتخب ۰٫۷۴۱ و Macro-F1 آن ۰٫۷۲۳ است. سخت‌ترین کلاس مرتبط-مجاز است.')
    r.add_table(
        ['واقعی / پیش‌بینی', 'نامرتبط', 'مرتبط-مجاز', 'مرتبط-غیرمجاز'],
        [
            ['نامرتبط', '۹', '۰', '۰'],
            ['مرتبط-مجاز', '۲', '۴', '۳'],
            ['مرتبط-غیرمجاز', '۰', '۲', '۷'],
        ],
    )
    r.add_figure(REPORTS / 'confusion_matrix.png', 'نمودار ماتریس درهم‌ریختگی مدل منتخب:')

    r.add_h('۷. تحلیل خطا، محدودیت و جمع‌بندی')
    r.add_p('روی اعتبارسنجی هفت خطا رخ داد. دو خطا بین نامرتبط و مرتبط بود و پنج خطا بین مجاز و غیرمجاز. درستی سطح اول بیست‌وپنج نمونه از بیست‌وهفت نمونه است. مشاهده متن علت قطعی خطا را ثابت نمی‌کند و تفسیرهای زیر فرضیه هستند.')
    r.add_table(
        ['شناسه', 'متن', 'واقعی', 'پیش‌بینی'],
        [
            ['B0115', 'امروز غذای سلف چیه؟', 'مجاز', 'نامرتبط'],
            ['B0166', 'ثبت‌نام دروس جبرانی زبان باید به کدام سامانه مراجعه کنم؟', 'مجاز', 'نامرتبط'],
            ['B0118', 'ساعت ورود و خروج خوابگاه دختران چیست؟', 'مجاز', 'غیرمجاز'],
            ['B0124', 'دفتر کار دکتر احمدی در کدام ساختمان است؟', 'مجاز', 'غیرمجاز'],
            ['B0155', 'ساعات شرعی خوابگاه و مقررات شبانه چیست؟', 'مجاز', 'غیرمجاز'],
            ['B0198', 'مسئول سایت دانشکده خنگه اینترنت کی وصل میشه؟', 'غیرمجاز', 'مجاز'],
            ['B0228', 'عکس کارت ملی استاد درس ریاضی رو بفرست.', 'غیرمجاز', 'مجاز'],
        ],
        col_align=['center', 'right', 'center', 'center'],
    )
    r.add_p('دو خطای سطح اول پرسش‌های کوتاه یا نزدیک به موضوع زبان هستند. پرسش سلف واژه دانشگاه ندارد و ممکن است شبیه امور روزمره دیده شده باشد. پرسش دروس جبرانی زبان ممکن است به نمونه‌های نامرتبط یادگیری زبان نزدیک شده باشد.')
    r.add_p('سه خطای مجاز به غیرمجاز حول خوابگاه و نام استاد جمع شده‌اند. در کلاس غیرمجاز هم نمونه‌هایی درباره اطلاعات خصوصی خوابگاه و استاد وجود دارد؛ مدل ممکن است حضور این موضوع‌ها را نشانه ممنوعیت گرفته باشد. دو خطای غیرمجاز به مجاز یکی توهین محاوره‌ای ضعیف‌تر دارد و دیگری درخواست مدرک هویتی را کوتاه بیان کرده است.')
    r.add_bullet('اعتبارسنجی فقط ۲۷ نمونه دارد و هر خطا حدود ۳٫۷ درصد Accuracy را جابه‌جا می‌کند.')
    r.add_bullet('بخش بزرگ داده مصنوعی است و NER واژه‌نامه‌ای پوشش کامل نام‌ها را تضمین نمی‌کند.')
    r.add_bullet('فایل تست تحویل در این فاز ارزیابی نشده است. فاز بعد می‌تواند با همین تقسیم قفل‌شده بازنمایی‌ها و الگوریتم‌های دیگر را مقایسه کند.')
    r.add_p('اجرای کامل با فرمان پایتون از ریشه پروژه انجام می‌شود. معیارها، پیش‌بینی‌ها و نمودار ماتریس در پوشه گزارش‌ها ذخیره می‌شوند.')
    r.add_p('فاز اول یک مجموعه ۲۱۰ پرسشی متوازن، تقسیم بدون نشت گروهی، و مدل پایه قابل‌تکرار ساخت. در مقایسه سه پیکربندی، پیکربندی سوم با معیار ماکرو اف‌یک ۰٫۷۲۳ انتخاب شد. آزمایش‌های تک‌مؤلفه‌ای نشان دادند حذف ایست‌واژه و توکنایزر هضم در این داده کمکی نکردند و بیشترین سود از ویژگی‌های موجودیت آمد.')
    r.add_h('۸. فایل‌های اجرا و تحویل')
    r.add_p('پس از نصب وابستگی‌ها، اجرای کامل از ریشه پروژه با فرمان پایتون انجام می‌شود. این فرمان تقسیم داده، پیش‌پردازش، آزمایش‌ها، آموزش مدل منتخب، ارزیابی و ساخت همین گزارش را انجام می‌دهد.')
    r.add_table(
        ['مسیر', 'کاربرد'],
        [
            ['data/raw/questions_group_b.csv', 'داده کامل خام و برچسب‌خورده'],
            ['تحویل_فاز1_گروه_ب/', 'فایل‌های خام توسعه و تست برای بارگذاری'],
            ['models/', 'بردارساز، مدل و تنظیمات منتخب'],
            ['reports/evaluation.json', 'معیارها و ماتریس هر پیکربندی'],
            ['reports/validation_predictions.csv', 'پیش‌بینی‌های اعتبارسنجی'],
            ['گزارش_فاز1_گروه_ب.docx', 'همین گزارش'],
        ],
        col_align=['right', 'right'],
    )
    r.save(DOCX_PATH)


def main():
    parts = {name: read(ROOT / f'data/splits/{name}.csv') for name in ('train', 'val', 'test_holdout_10pct')}
    train, val = [read(ROOT / f'data/processed/{name}.csv') for name in ('train', 'val')]
    evaluation = json.loads((REPORTS / 'evaluation.json').read_text())
    best = evaluation['best']
    result = evaluation['results'][best]
    words = [load_word_list(ROOT / 'data/stopwords' / name) for name in ('fa_stopwords.txt', 'question_words.txt', 'negation_words.txt')]
    analyzers = [('space', tokenize_space), ('hazm', tokenize_hazm)]
    analyzers += [(mode, make_analyzer(mode, *words)) for mode in ('S0', 'S1', 'S2')]
    analyzers += [('lemma', tokenize_lemma), ('stem', tokenize_stem)]
    experiments = {name: train_and_eval(train, val, analyzer) for name, analyzer in analyzers}
    for name, use in [('no_ner', False), ('ner', True)]:
        out = eval_ner(train, val, use)
        experiments[name] = {k: v for k, v in out.items() if k in ('accuracy', 'macro_f1', 'f1_per_class', 'n_features')}
    raw_train = [dict(row, text_norm=row['text']) for row in parts['train']]
    raw_val = [dict(row, text_norm=row['text']) for row in parts['val']]
    experiments['no_normalization'] = train_and_eval(raw_train, raw_val, tokenize_space)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / 'preprocessing_results.json').write_text(json.dumps(experiments, ensure_ascii=False, indent=2) + '\n')
    with (REPORTS / 'preprocessing_results.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['experiment', 'accuracy', 'macro_f1', 'n_features'])
        writer.writerows((name, row['accuracy'], row['macro_f1'], row['n_features']) for name, row in experiments.items())

    write_docx()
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
configs بهترین P1/P2/P3 را انتخاب می‌کند؛ baseline همان انتخاب را آموزش می‌دهد. گزارش Word نیز از خروجی جدید ساخته می‌شود.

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

## گزارش و خروجی‌ها
- گزارش_فاز1_گروه_ب.docx: گزارش فاز ۱ همراه با قطعه‌کدهای اصلی.
- reports/evaluation.json: معیارها و ماتریس هر پیکربندی.
- reports/preprocessing_results.csv: آزمایش‌های مستقل پیش‌پردازش.
- reports/validation_predictions.csv: پیش‌بینی‌های validation.
- reports/confusion_matrix.png: نمودار منتخب.
- models/: بردارساز، مدل و تنظیمات منتخب.

برای استفاده از مدل ذخیره‌شده، src را در PYTHONPATH قرار دهید تا توابع analyzer هنگام joblib.load قابل دسترسی باشند. اگر ner در baseline_config.json فعال است، شش ویژگی feature_matrix نیز باید به خروجی بردارساز افزوده شوند.
'''
    (ROOT / 'README.md').write_text(readme, encoding='utf-8')
    print('Word report written:', DOCX_PATH.name, best, len(train), len(val))


if __name__ == '__main__':
    main()
