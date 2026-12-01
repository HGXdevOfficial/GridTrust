# -*- coding: utf-8 -*-
"""
第 1-4 步：合并 FeatureData -> 加上 case_id -> 定义标签 -> 按工况分组切分 8:1:1
仅使用 Python 标准库，无需 pandas / sklearn。
"""
import csv
import os
import random
import json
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


def build_faulty():
    headers, data = {}, {}
    for p in "ABC":
        h, rows = read_csv(FAULTY[p])
        headers[p], data[p] = h, rows

    base_h = headers["A"]
    for p in "ABC":
        assert headers[p] == base_h, f"表头不一致: phase{p}"
    n = len(data["A"])
    for p in "ABC":
        assert len(data[p]) == n, f"行数不一致: phase{p}"

    feats = base_h[:48]
    labels = base_h[48:]
    assert labels == ["locLabel", "measloc", "resistance", "faultLabel"], labels

    out = []
    for i in range(n):
        ref = data["A"][i]
        for p in "ABC":
            r = data[p][i]
            # 三个相文件逐行必须是同一工况
            assert r[48:] == ref[48:], f"第 {i} 行标签在 phase{p} 不一致"
            out.append([str(i), p] + r[:48] + ref[48:])
    return ["case_id", "phase"] + feats + labels, out


def build_healthy():
    headers, data = {}, {}
    for p in "ABC":
        h, rows = read_csv(HEALTHY[p])
        headers[p], data[p] = h, rows

    base_h = headers["A"]
    for p in "ABC":
        assert headers[p] == base_h, f"表头不一致: healthy phase{p}"
    n = len(data["A"])
    for p in "ABC":
        assert len(data[p]) == n, f"行数不一致: healthy phase{p}"

    feats = base_h[:48]
    labels = base_h[48:]
    assert labels == ["measloc", "lineLength"], labels

    out = []
    for i in range(n):
        ref = data["A"][i]
        for p in "ABC":
            r = data[p][i]
            assert r[48:] == ref[48:], f"健康样本第 {i} 行标签在 phase{p} 不一致"
            out.append([str(i), p] + r[:48] + ref[48:])
    return ["case_id", "phase"] + feats + labels, out


def group_split(rows, header, group_cols, strat_cols=None, seed=SEED):
    """按 group_cols 分组切分，保证同一工况不跨集合；strat_cols 给定时按组合类别分层。"""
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

    # ---------- 故障样本 ----------
    fh, frows = build_faulty()
    write_csv(os.path.join(OUT, "faulty.csv"), fh, frows)
    tr, va, te, ng = group_split(frows, fh, ["locLabel", "faultLabel", "resistance"], strat_cols=["locLabel", "faultLabel"])
    write_csv(os.path.join(OUT, "faulty_train.csv"), fh, tr)
    write_csv(os.path.join(OUT, "faulty_val.csv"), fh, va)
    write_csv(os.path.join(OUT, "faulty_test.csv"), fh, te)
    summary["faulty"] = {
        "total_rows": len(frows), "unique_cases": len({r[0] for r in frows}),
        "groups": ng, "train": len(tr), "val": len(va), "test": len(te),
        "train_types": dict(Counter(r[-1] for r in tr)),
        "val_types": dict(Counter(r[-1] for r in va)),
        "test_types": dict(Counter(r[-1] for r in te)),
        "train_zones": dict(Counter(r[-4] for r in tr)),
        "val_zones": dict(Counter(r[-4] for r in va)),
        "test_zones": dict(Counter(r[-4] for r in te)),
    }

    # ---------- 健康样本 ----------
    hh, hrows = build_healthy()
    write_csv(os.path.join(OUT, "healthy.csv"), hh, hrows)
    htr, hva, hte, hng = group_split(hrows, hh, ["measloc", "lineLength"])
    write_csv(os.path.join(OUT, "healthy_train.csv"), hh, htr)
    write_csv(os.path.join(OUT, "healthy_val.csv"), hh, hva)
    write_csv(os.path.join(OUT, "healthy_test.csv"), hh, hte)
    summary["healthy"] = {
        "total_rows": len(hrows), "unique_cases": len({r[0] for r in hrows}),
        "groups": hng, "train": len(htr), "val": len(hva), "test": len(hte),
    }

    # ---------- 泄漏自检 ----------
    def group_keys(rows, cols, header):
        idx = {c: i for i, c in enumerate(header)}
        return {tuple(r[idx[c]] for c in cols) for r in rows}

    key = ("locLabel", "faultLabel", "resistance")
    assert not (group_keys(tr, key, fh) & group_keys(va, key, fh)), "训练/验证组泄漏"
    assert not (group_keys(tr, key, fh) & group_keys(te, key, fh)), "训练/测试组泄漏"
    assert not (group_keys(va, key, fh) & group_keys(te, key, fh)), "验证/测试组泄漏"
    summary["leakage_check"] = "PASS"

    with open(os.path.join(OUT, "split_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
