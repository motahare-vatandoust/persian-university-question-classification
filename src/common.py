import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")
PROCESSED = ROOT / "data" / "processed"


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.chmod(path.stat().st_mode | 0o200)
    fields = fields or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def texts(rows, col="text_norm"):
    return [row[col] for row in rows]


def labels(rows):
    return [row["label_final"] for row in rows]


def fit_eval(train_rows, val_rows, analyzer, extra=None, col="text_norm"):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score

    vec = TfidfVectorizer(
        analyzer=analyzer, ngram_range=(1, 1), min_df=1, max_df=0.95, sublinear_tf=True
    )
    x_train = vec.fit_transform(texts(train_rows, col))
    x_val = vec.transform(texts(val_rows, col))
    if extra is not None:
        from scipy.sparse import hstack
        x_train = hstack([x_train, extra[0]])
        x_val = hstack([x_val, extra[1]])
    y_train, y_val = labels(train_rows), labels(val_rows)
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(x_train, y_train)
    pred = list(clf.predict(x_val))
    return {
        "accuracy": accuracy_score(y_val, pred),
        "macro_f1": f1_score(y_val, pred, average="macro"),
        "f1_per_class": dict(zip(LABELS, f1_score(y_val, pred, labels=list(LABELS), average=None))),
        "n_features": x_train.shape[1],
        "y_val": y_val,
        "pred": pred,
        "ids": [row["id"] for row in val_rows],
        "texts": texts(val_rows, col),
        "vectorizer": vec,
        "clf": clf,
    }


def train_and_eval(train_rows, val_rows, analyzer):
    return fit_eval(train_rows, val_rows, analyzer)
