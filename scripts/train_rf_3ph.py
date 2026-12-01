# -*- coding: utf-8 -*-
"""
三相 144 维特征上的随机森林基线
任务：故障类型 11 类 + 故障区段 4 类
输出：指标、混淆矩阵、特征重要性、泄漏对比
"""
import os
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split, GroupKFold, cross_val_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\GridModel\data\processed"
LABELS = ["locLabel", "measloc", "resistance", "faultLabel"]


def load(name):
    return pd.read_csv(os.path.join(ROOT, name))


def feat_cols(df):
    return [c for c in df.columns if c not in LABELS and c != "case_id"]


def make_rf():
    return RandomForestClassifier(
        n_estimators=300, class_weight="balanced",
        n_jobs=-1, random_state=42
    )


def plot_cm(task, y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{task} - test confusion matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, f"cm_{task}_3ph.png"), dpi=150)
    plt.close(fig)


def evaluate(task, label_col):
    tr, va, te = load("faulty_3ph_train.csv"), load("faulty_3ph_val.csv"), load("faulty_3ph_test.csv")
    cols = feat_cols(tr)
    Xtr, ytr = tr[cols], tr[label_col]
    Xva, yva = va[cols], va[label_col]
    Xte, yte = te[cols], te[label_col]

    # 分组 5 折交叉验证（组 = 区段|类型|电阻）
    groups = tr["locLabel"].astype(str) + "|" + tr["faultLabel"] + "|" + tr["resistance"].astype(str)
    cv = cross_val_score(make_rf(), Xtr, ytr, groups=groups,
                         cv=GroupKFold(n_splits=5), scoring="f1_macro", n_jobs=1)

    model = make_rf().fit(Xtr, ytr)
    out = {"cv_macro_f1_mean": round(float(cv.mean()), 4),
           "cv_macro_f1_std": round(float(cv.std()), 4)}

    for name, X, y in [("val", Xva, yva), ("test", Xte, yte)]:
        pred = model.predict(X)
        out[name] = {
            "accuracy": round(accuracy_score(y, pred), 4),
            "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        }
        print(f"\n===== {task} | {name} =====")
        print(classification_report(y, pred, digits=4, zero_division=0))

    print(f"{task} 分组5折 macro-F1: {cv.mean():.4f} ± {cv.std():.4f}")

    pred_te = model.predict(Xte)
    labels = sorted(yte.unique())
    plot_cm(task, yte, pred_te, labels)

    # 特征重要性：先列 Top20，再按基础特征跨三相求和
    imp = pd.Series(model.feature_importances_, index=cols)
    print(f"\n{task} Top20 单列重要特征:\n{imp.sort_values(ascending=False).head(20)}")
    parts = pd.DataFrame({
        "feat": [c.rsplit("_", 1)[0] for c in imp.index],
        "imp": imp.values,
    })
    agg = parts.groupby("feat")["imp"].sum().sort_values(ascending=False)
    print(f"\n{task} 三相合计 Top15 基础特征:\n{agg.head(15)}")
    out["top_features"] = {k: round(float(v), 5) for k, v in agg.head(15).items()}
    return out


def random_split_check(label_col):
    df = pd.concat([load("faulty_3ph_train.csv"), load("faulty_3ph_val.csv"), load("faulty_3ph_test.csv")])
    cols = feat_cols(df)
    X, y = df[cols], df[label_col]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m = make_rf().fit(Xtr, ytr)
    return round(float(f1_score(yte, m.predict(Xte), average="macro")), 4)


if __name__ == "__main__":
    res = {"type": evaluate("fault_type", "faultLabel"),
           "zone": evaluate("fault_zone", "locLabel")}
    res["random_split_macroF1_type"] = random_split_check("faultLabel")
    res["grouped_test_macroF1_type"] = res["type"]["test"]["macro_f1"]

    print("\n===== 泄漏对比（类型任务）=====")
    print("随机切分:", res["random_split_macroF1_type"], "| 分组切分:", res["grouped_test_macroF1_type"])

    with open(os.path.join(ROOT, "rf_3ph_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
