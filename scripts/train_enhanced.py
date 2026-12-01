# -*- coding: utf-8 -*-
"""
增强实验：三相派生特征（相和≈零序、相间差≈不平衡度）+ HistGradientBoosting
对比：RF-144 / HGB-144 / HGB-派生
输出：指标表、混淆矩阵、results json
"""
import os
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\GridModel\data\processed"
LABELS = ["locLabel", "measloc", "resistance", "faultLabel"]

# 参与"相和/相间差"派生的基础统计量
DERIVE_STATS = [
    "mean_t", "max_t", "norm_t", "std_t",
    "mean_f", "max_f", "norm_f",
    "mean_a5_db4", "norm_a5_db4", "norm_cd1_db4",
]


def load(n):
    return pd.read_csv(os.path.join(ROOT, n))


def add_derived(df):
    """相和 (A+B+C)/3 近似零序；两两差近似负序/不平衡度"""
    df = df.copy()
    for s in DERIVE_STATS:
        a, b, c = df[f"{s}_A"], df[f"{s}_B"], df[f"{s}_C"]
        df[f"{s}_sum3"] = (a + b + c) / 3.0
        df[f"{s}_AB"] = a - b
        df[f"{s}_AC"] = a - c
        df[f"{s}_BC"] = b - c
    return df


def col_sets(df):
    base = [c for c in df.columns if c not in LABELS and c != "case_id"
            and c.rsplit("_", 1)[-1] in ("A", "B", "C")]
    derived = [c for c in df.columns if c.endswith(("_sum3", "_AB", "_AC", "_BC"))]
    return base, base + derived


def make_rf():
    return RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                  n_jobs=-1, random_state=42)


def make_hgb():
    return HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.08, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        class_weight="balanced", random_state=42
    )


def score(model, X, y):
    pred = model.predict(X)
    return round(accuracy_score(y, pred), 4), round(f1_score(y, pred, average="macro"), 4)


def plot_cm(task, y_true, y_pred, labels, tag):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{task} - {tag}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, f"cm_{task}_{tag}.png"), dpi=150)
    plt.close(fig)


def grouped_ablation():
    tr, va, te = load("faulty_3ph_train.csv"), load("faulty_3ph_val.csv"), load("faulty_3ph_test.csv")
    tr, va, te = add_derived(tr), add_derived(va), add_derived(te)
    base, full = col_sets(tr)

    configs = [
        ("RF-144", make_rf, base),
        ("HGB-144", make_hgb, base),
        ("HGB-派生", make_hgb, full),
    ]
    rows, best = [], {}
    for name, factory, cols in configs:
        for task, col in [("type", "faultLabel"), ("zone", "locLabel")]:
            m = factory().fit(tr[cols], tr[col])
            va_acc, va_f1 = score(m, va[cols], va[col])
            te_acc, te_f1 = score(m, te[cols], te[col])
            rows.append({"config": name, "task": task, "n_feat": len(cols),
                         "val_acc": va_acc, "val_f1": va_f1,
                         "test_acc": te_acc, "test_f1": te_f1})
            best[(task, name)] = (m, te_f1)

    table = pd.DataFrame(rows)
    print("\n===== 分组切分 · 消融对比 =====")
    print(table.to_string(index=False))

    # 最优配置的混淆矩阵与分类报告
    out = {"ablation": rows}
    for task, col in [("type", "faultLabel"), ("zone", "locLabel")]:
        name = "HGB-派生"
        m, _ = best[(task, name)]
        pred = m.predict(te[full])
        labels = sorted(te[col].unique())
        print(f"\n===== {task} | {name} | test =====")
        rep = classification_report(te[col], pred, digits=4, zero_division=0, output_dict=True)
        print(classification_report(te[col], pred, digits=4, zero_division=0))
        plot_cm(task, te[col], pred, labels, "hgb_derived")
        out[f"{task}_report"] = rep
    return out, full, tr, va, te


def author_protocol():
    """复现作者口径：随机 70/30，seed=1989"""
    df = add_derived(pd.concat([load("faulty_3ph_train.csv"),
                                load("faulty_3ph_val.csv"),
                                load("faulty_3ph_test.csv")], ignore_index=True))
    base, full = col_sets(df)
    X, y = df[full], df["faultLabel"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1989)
    res = {}
    for name, factory, cols in [("RF-144", make_rf, base),
                                ("HGB-144", make_hgb, base),
                                ("HGB-派生", make_hgb, full)]:
        m = factory().fit(Xtr[cols], ytr)
        acc, f1 = score(m, Xte[cols], yte)
        res[name] = {"acc": acc, "macro_f1": f1}
        print(f"{name}: acc={acc:.4f} macro_f1={f1:.4f}")
    print("作者原版 MLP 同口径: acc=0.4570")
    return res


if __name__ == "__main__":
    res, full, tr, va, te = grouped_ablation()
    print("\n===== 作者口径（随机 70/30, seed=1989）=====")
    res["author_protocol"] = author_protocol()
    res["n_features"] = {"base": 144, "with_derived": len(full)}
    with open(os.path.join(ROOT, "enhanced_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("\n已保存: enhanced_results.json")
