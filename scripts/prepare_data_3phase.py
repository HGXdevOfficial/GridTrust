# -*- coding: utf-8 -*-
"""
三相拼接：每个工况一行，A/B/C 三相特征横向合并为 144 维
输出 data/processed/*_3ph.csv，并按 (locLabel, faultLabel, resistance) 分组切分
"""
import csv
import json
import os
import random
from collections import Counter, defaultdict

ROOT = r"D:\GridModel"
FD = os.path.join(ROOT, "FeatureData")
OUT = os.path.join(ROOT, "data", "processed")
os.makedirs(OUT, exist_ok=True)

FAULTY = {p: os.path.join(FD, "Features_faultySignal", f"features_voltage_phase{p}.csv") for p in "ABC"}
HEALTHY = {p: os.path.join(FD, "Features_healthySignal", f"features_voltage_phase{p}_healthy.csv") for p in "ABC"}
SEED = 42


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def merge_phases(files, label_cols):
    headers, data = {}, {}
    for p in "ABC":
        h, rows = read_csv(files[p])
        headers[p], data[p] = h, rows
        assert h == headers["A"], f"表头不一致: phase{p}"
        assert len(rows) == len(data["A"]), f"行数不一致: phase{p}"

    feats = headers["A"][:48]
    out_header = ["case_id"] + [f"{c}_{p}" for p in "ABC" for c in feats] + label_cols
    out_rows = []
    for i in range(len(data["A"])):
        ref = data["A"][i]
        for p in "ABC":
            assert data[p][i][48:] == ref[48:], f"第 {i} 行标签在 phase{p} 不一致"
        row = [str(i)]
        for p in "ABC":
            row += data[p][i][:48]
        row += ref[48:]
        out_rows.append(row)
    return out_header, out_rows


def group_split(rows, header, group_cols, strat_cols=None, seed=SEED):
    idx = {c: i for i, c in enumerate(header)}
    groups, gstrat = defaultdict(list), {}
    for r in rows:
        g = "|".join(r[idx[c]] for c in group_cols)
        groups[g].append(r)
        gstrat[g] = "|".join(r[idx[c]] for c in strat_cols) if strat_cols else "all"

    by_strat = defaultdict(list)
    for g, s in gstrat.items():
        by_strat[s].append(g)

    rng = random.Random(seed)
    train, val, test = [], [], []
    for s in sorted(by_strat):
        gs = sorted(by_strat[s])
        rng.shuffle(gs)
        n = len(gs)
        n_test = max(1, round(n * 0.1))
        n_val = max(1, round(n * 0.1))
        test += gs[:n_test]
        val += gs[n_test:n_test + n_val]
        train += gs[n_test + n_val:]

    def collect(gs):
        out = []
        for g in gs:
            out.extend(groups[g])
        return out

    return collect(train), collect(val), collect(test), len(groups)


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    summary = {}

    fh, frows = merge_phases(FAULTY, ["locLabel", "measloc", "resistance", "faultLabel"])
    write_csv(os.path.join(OUT, "faulty_3ph.csv"), fh, frows)
    tr, va, te, ng = group_split(frows, fh, ["locLabel", "faultLabel", "resistance"], ["locLabel", "faultLabel"])
    write_csv(os.path.join(OUT, "faulty_3ph_train.csv"), fh, tr)
    write_csv(os.path.join(OUT, "faulty_3ph_val.csv"), fh, va)
    write_csv(os.path.join(OUT, "faulty_3ph_test.csv"), fh, te)
    summary["faulty_3ph"] = {
        "total_rows": len(frows), "n_features": len(fh) - 5, "groups": ng,
        "train": len(tr), "val": len(va), "test": len(te),
        "train_types": dict(Counter(r[-1] for r in tr)),
        "test_types": dict(Counter(r[-1] for r in te)),
        "train_zones": dict(Counter(r[-4] for r in tr)),
        "test_zones": dict(Counter(r[-4] for r in te)),
    }

    hh, hrows = merge_phases(HEALTHY, ["measloc", "lineLength"])
    write_csv(os.path.join(OUT, "healthy_3ph.csv"), hh, hrows)
    htr, hva, hte, hng = group_split(hrows, hh, ["measloc", "lineLength"])
    write_csv(os.path.join(OUT, "healthy_3ph_train.csv"), hh, htr)
    write_csv(os.path.join(OUT, "healthy_3ph_val.csv"), hh, hva)
    write_csv(os.path.join(OUT, "healthy_3ph_test.csv"), hh, hte)
    summary["healthy_3ph"] = {
        "total_rows": len(hrows), "n_features": len(hh) - 3, "groups": hng,
        "train": len(htr), "val": len(hva), "test": len(hte),
    }

    key = ("locLabel", "faultLabel", "resistance")
    idx = {c: i for i, c in enumerate(fh)}

    def keys(rows):
        return {tuple(r[idx[c]] for c in key) for r in rows}

    assert not (keys(tr) & keys(va)), "训练/验证组泄漏"
    assert not (keys(tr) & keys(te)), "训练/测试组泄漏"
    assert not (keys(va) & keys(te)), "验证/测试组泄漏"
    summary["leakage_check"] = "PASS"

    with open(os.path.join(OUT, "split_summary_3ph.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
