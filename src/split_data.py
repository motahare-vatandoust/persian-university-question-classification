#!/usr/bin/env python3

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
LABELS = ("irrelevant", "related_allowed", "related_forbidden")
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "questions_group_b.csv"
SPLIT_DIR = ROOT / "data" / "splits"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    if path.exists():
        path.chmod(path.stat().st_mode | 0o200)
    rows = sorted(rows, key=lambda row: row["id"])
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group_by_label(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["label_final"]][row["group_id"]].append(row)
    return grouped


def pick_groups(group_ids, sizes, target, rng):
    ids = sorted(group_ids)
    rng.shuffle(ids)

    picked = []
    count = 0
    best = []
    best_count = 0
    best_distance = target

    for group_id in ids:
        picked.append(group_id)
        count += sizes[group_id]
        distance = abs(count - target)
        if distance < best_distance or (
            distance == best_distance and count >= target and best_count < target
        ):
            best = list(picked)
            best_count = count
            best_distance = distance
        if count > target and distance > best_distance:
            break

    return best or ids[:1]


def rows_from_groups(group_map, group_ids):
    rows = []
    for group_id in group_ids:
        rows.extend(group_map[group_id])
    return rows


def split_one_class(group_map, holdout_rng, val_rng):
    sizes = {group_id: len(items) for group_id, items in group_map.items()}
    n_rows = sum(sizes.values())

    holdout_ids = pick_groups(group_map, sizes, round(n_rows * 0.10), holdout_rng)
    holdout_set = set(holdout_ids)
    remain_ids = [group_id for group_id in group_map if group_id not in holdout_set]
    remain_n = sum(sizes[group_id] for group_id in remain_ids)

    val_ids = pick_groups(remain_ids, sizes, round(remain_n * 0.15), val_rng)
    val_set = set(val_ids)
    train_ids = [group_id for group_id in remain_ids if group_id not in val_set]

    return (
        rows_from_groups(group_map, train_ids),
        rows_from_groups(group_map, val_ids),
        rows_from_groups(group_map, holdout_ids),
    )


def check_no_leakage(train, val, holdout):
    parts = {"train": train, "val": val, "holdout": holdout}
    seen_ids = {}
    seen_groups = {}
    for name, rows in parts.items():
        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError("duplicate id across splits: " + row["id"])
            seen_ids[row["id"]] = name
            previous = seen_groups.get(row["group_id"])
            if previous and previous != name:
                raise ValueError("group_id leaked: " + row["group_id"])
            seen_groups[row["group_id"]] = name


def main():
    rows = read_rows(RAW_PATH)
    manifest = json.loads((ROOT / 'data/dataset_selection.json').read_text())
    locked_ids = set(manifest['holdout_ids'])
    locked = [r for r in rows if r['id'] in locked_ids]
    assert len(locked) == len(locked_ids)
    locked_groups = {r['group_id'] for r in locked}
    assert all(r['id'] in locked_ids for r in rows if r['group_id'] in locked_groups)
    grouped = group_by_label([r for r in rows if r['id'] not in locked_ids])
    val_rng = random.Random(SEED)

    train, val, holdout = [], [], locked
    for label in LABELS:
        group_map = grouped[label]
        sizes = {gid: len(items) for gid, items in group_map.items()}
        val_ids = pick_groups(group_map, sizes, round(sum(sizes.values()) * .15), val_rng)
        class_val = rows_from_groups(group_map, val_ids)
        class_train = rows_from_groups(group_map, [gid for gid in group_map if gid not in val_ids])
        train.extend(class_train)
        val.extend(class_val)

    check_no_leakage(train, val, holdout)
    if len(train) + len(val) + len(holdout) != len(rows):
        raise ValueError("split does not cover all rows")

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    write_rows(SPLIT_DIR / "train.csv", train)
    write_rows(SPLIT_DIR / "val.csv", val)
    write_rows(SPLIT_DIR / "test_holdout_10pct.csv", holdout)
    delivery = ROOT / 'تحویل_فاز1_گروه_ب'
    delivery.mkdir(exist_ok=True)
    write_rows(delivery / 'test_holdout_10pct.csv', holdout)
    write_rows(delivery / 'questions_development_90pct.csv', train + val)

    print("seed =", SEED)
    for name, part in (("train", train), ("val", val), ("holdout", holdout)):
        counts = Counter(row["label_final"] for row in part)
        print(name, len(part), dict(counts))


if __name__ == "__main__":
    main()
