#!/usr/bin/env python3
"""Check data integrity and saved-model/report agreement without evaluating holdout."""
import csv
import json
from collections import Counter
from pathlib import Path
import joblib
from scipy.sparse import hstack
from ner import feature_matrix
from preprocess import normalize
from split_data import check_no_leakage

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def main():
    raw = read(ROOT / 'data/raw/questions_group_b.csv')
    assert len(raw) == 210
    assert Counter(r['label_final'] for r in raw) == dict.fromkeys(('irrelevant', 'related_allowed', 'related_forbidden'), 70)
    assert len({r['text'] for r in raw}) == len(raw)
    assert len({r['id'] for r in raw}) == len(raw)
    assert all(r['text'].strip() for r in raw)
    for r in raw:
        assert r['label_level1'] == ('irrelevant' if r['label_final'] == 'irrelevant' else 'related')
        assert r['label_level2'] == {'irrelevant': '', 'related_allowed': 'allowed', 'related_forbidden': 'forbidden'}[r['label_final']]
        assert bool(r['forbidden_subtype']) == (r['label_final'] == 'related_forbidden')
    parts = [read(ROOT / f'data/splits/{n}.csv') for n in ('train', 'val', 'test_holdout_10pct')]
    assert [len(p) for p in parts] == [162, 27, 21]
    check_no_leakage(*parts)
    assert sorted(r['id'] for part in parts for r in part) == sorted(r['id'] for r in raw)
    lookup = {r['id']: r for r in raw}
    assert all(r == lookup[r['id']] for part in parts for r in part)
    for name in ('questions_group_b', 'train', 'val', 'test_holdout_10pct'):
        for r in read(ROOT / f'data/processed/{name}.csv'):
            assert r['text_norm'] == normalize(lookup[r['id']]['text'])
    delivered = read(ROOT / 'تحویل_فاز1_گروه_ب/questions_development_90pct.csv')
    assert len(delivered) == 189 and 'text_norm' not in delivered[0]
    assert {r['id'] for r in delivered} == {r['id'] for part in parts[:2] for r in part}
    assert (ROOT / 'تحویل_فاز1_گروه_ب/test_holdout_10pct.csv').read_bytes() == (ROOT / 'data/splits/test_holdout_10pct.csv').read_bytes()
    config = json.loads((ROOT / 'models/baseline_config.json').read_text())
    evaluation = json.loads((ROOT / 'reports/evaluation.json').read_text())
    assert config['preprocess'] == evaluation['best']
    val = read(ROOT / 'data/processed/val.csv')
    vectorizer = joblib.load(ROOT / 'models/baseline_tfidf.joblib')
    model = joblib.load(ROOT / 'models/baseline_logreg.joblib')
    x = vectorizer.transform([r['text_norm'] for r in val])
    if config['ner']:
        x = hstack([x, feature_matrix(val)])
    assert list(model.predict(x)) == evaluation['results'][evaluation['best']]['pred']
    for name in ('گزارش_بخش_داده_گروه_ب.docx', 'گزارش_فاز1_خلاصه_گروه_ب.docx'):
        from zipfile import ZipFile
        with ZipFile(ROOT / name) as z:
            assert z.testzip() is None
    print('PASS: 210 raw samples, balanced classes, disjoint groups, raw delivery, normalized copies, saved model and reports.')


if __name__ == '__main__':
    main()
