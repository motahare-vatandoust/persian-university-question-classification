#!/usr/bin/env python3
import json
import random
from collections import Counter, defaultdict

from common import ROOT, SEED, LABELS, read_rows, write_rows

RAW = ROOT / "data" / "raw" / "questions_group_b.csv"
SPLIT = ROOT / "data" / "splits"


def pick_groups(group_ids, sizes, target, rng):
    ids = sorted(group_ids)
    rng.shuffle(ids)
    picked, count, best, best_count, best_dist = [], 0, [], 0, target
    for gid in ids:
        picked.append(gid)
        count += sizes[gid]
        dist = abs(count - target)
        if dist < best_dist or (dist == best_dist and count >= target and best_count < target):
            best, best_count, best_dist = list(picked), count, dist
        if count > target and dist > best_dist:
            break
    return best or ids[:1]


def rows_of(group_map, ids):
    return [row for gid in ids for row in group_map[gid]]


def check_no_leakage(train, val, holdout):
    seen_ids, seen_groups = {}, {}
    for name, rows in (("train", train), ("val", val), ("holdout", holdout)):
        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError("duplicate id: " + row["id"])
            prev = seen_groups.get(row["group_id"])
            if prev and prev != name:
                raise ValueError("group_id leaked: " + row["group_id"])
            seen_ids[row["id"]] = name
            seen_groups[row["group_id"]] = name


def main():
    rows = read_rows(RAW)
    locked_ids = set(json.loads((ROOT / "data/dataset_selection.json").read_text())["holdout_ids"])
    holdout = [r for r in rows if r["id"] in locked_ids]
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["id"] not in locked_ids:
            grouped[row["label_final"]][row["group_id"]].append(row)

    rng = random.Random(SEED)
    train, val = [], []
    for label in LABELS:
        gmap = grouped[label]
        sizes = {gid: len(items) for gid, items in gmap.items()}
        val_ids = pick_groups(gmap, sizes, round(sum(sizes.values()) * 0.15), rng)
        val.extend(rows_of(gmap, val_ids))
        train.extend(rows_of(gmap, [gid for gid in gmap if gid not in val_ids]))

    check_no_leakage(train, val, holdout)
    for path, part in (
        (SPLIT / "train.csv", train),
        (SPLIT / "val.csv", val),
        (SPLIT / "test_holdout_10pct.csv", holdout),
    ):
        write_rows(path, sorted(part, key=lambda r: r["id"]))
    delivery = ROOT / "تحویل_فاز1_گروه_ب"
    write_rows(delivery / "test_holdout_10pct.csv", sorted(holdout, key=lambda r: r["id"]))
    write_rows(delivery / "questions_development_90pct.csv", sorted(train + val, key=lambda r: r["id"]))

    print("seed =", SEED)
    for name, part in (("train", train), ("val", val), ("holdout", holdout)):
        print(name, len(part), dict(Counter(r["label_final"] for r in part)))


if __name__ == "__main__":
    main()
