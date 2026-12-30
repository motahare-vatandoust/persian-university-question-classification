#!/usr/bin/env python3
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from common import ROOT, PROCESSED, LABELS, read_rows, fit_eval
from configs import get_configs
from ner import feature_matrix

REPORTS = ROOT / "reports"
FA = {"irrelevant": "نامرتبط", "related_allowed": "مجاز", "related_forbidden": "غیرمجاز"}
PLOT = {"irrelevant": "irrelevant", "related_allowed": "allowed", "related_forbidden": "forbidden"}


def summarize(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_p": precision_score(y_true, y_pred, labels=list(LABELS), average="macro"),
        "macro_r": recall_score(y_true, y_pred, labels=list(LABELS), average="macro"),
        "macro_f1": f1_score(y_true, y_pred, labels=list(LABELS), average="macro"),
        "per_p": dict(zip(LABELS, precision_score(y_true, y_pred, labels=list(LABELS), average=None))),
        "per_r": dict(zip(LABELS, recall_score(y_true, y_pred, labels=list(LABELS), average=None))),
        "per_f1": dict(zip(LABELS, f1_score(y_true, y_pred, labels=list(LABELS), average=None))),
        "support": {lab: y_true.count(lab) for lab in LABELS},
        "pred": y_pred,
        "cm": confusion_matrix(y_true, y_pred, labels=list(LABELS)),
    }


def error_kind(gold, pred):
    if gold == pred:
        return "درست"
    return "نامرتبط/مرتبط" if "irrelevant" in (gold, pred) else "مجاز/غیرمجاز"


def plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    names = [PLOT[x] for x in LABELS]
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.set_xlabel("prediction")
    ax.set_ylabel("gold")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    train, val = read_rows(PROCESSED / "train.csv"), read_rows(PROCESSED / "val.csv")
    print("مدل        Accuracy  Macro-P  Macro-R  Macro-F1")
    results = {}
    for name, analyzer, use_ner in get_configs():
        extra = (feature_matrix(train), feature_matrix(val)) if use_ner else None
        raw = fit_eval(train, val, analyzer, extra)
        results[name] = summarize(raw["y_val"], raw["pred"])
        r = results[name]
        print(f"{name:<8}  {r['accuracy']:.3f}     {r['macro_p']:.3f}    {r['macro_r']:.3f}    {r['macro_f1']:.3f}")

    best = max(results, key=lambda n: (results[n]["macro_f1"], results[n]["accuracy"]))
    best_r = results[best]
    print("بهترین پیکربندی:", best)
    print("کلاس        Precision  Recall  F1")
    for lab in LABELS:
        print(f"{FA[lab]:<10}  {best_r['per_p'][lab]:.3f}      {best_r['per_r'][lab]:.3f}   {best_r['per_f1'][lab]:.3f}")
    print("ماتریس:\n", best_r["cm"])

    REPORTS.mkdir(parents=True, exist_ok=True)
    plot_cm(best_r["cm"], REPORTS / "confusion_matrix.png")

    y_val, pred = [r["label_final"] for r in val], best_r["pred"]
    errors = [(row, g, p, error_kind(g, p)) for row, g, p in zip(val, y_val, pred) if g != p]
    n1 = sum(k == "نامرتبط/مرتبط" for *_, k in errors)
    n2 = sum(k == "مجاز/غیرمجاز" for *_, k in errors)
    hard = min(LABELS, key=lambda n: best_r["per_f1"][n])
    print(f"سخت‌ترین کلاس: {FA[hard]} | خطای سطح۱={n1} سطح۲={n2}")
    print("نمونه خطا:")
    for row, gold, hat, kind in errors[:5]:
        print(f"  {row['id']} {FA[gold]} -> {FA[hat]} ({kind})")
        print("   ", row["text_norm"])

    serial = {n: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} for n, r in results.items()}
    (REPORTS / "evaluation.json").write_text(json.dumps({"best": best, "results": serial}, ensure_ascii=False, indent=2) + "\n")
    with (REPORTS / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "gold", "prediction", "error_kind"])
        w.writerows((r["id"], r["text"], g, p, error_kind(g, p)) for r, g, p in zip(val, y_val, pred))


if __name__ == "__main__":
    main()
