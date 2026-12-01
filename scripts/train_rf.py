# -*- coding: utf-8 -*-
import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, GroupKFold, cross_val_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\GridModel\data\processed"
FEATS = slice(2, 50)

def load(n):
    return pd.read_csv(os.path.join(ROOT, n))

def make_rf():
    return RandomForestClassifier(
        n_estimators=300, class_weight="balanced",
        n_jobs=-1, random_state=42
    )

def evaluate(task, label_col):
    tr, va, te = load("faulty_train.csv"), load("faulty_val.csv"), load("faulty_test.csv")
    Xtr, ytr = tr.iloc[:, FEATS], tr[label_col]
    Xva, yva = va.iloc[:, FEATS], va[label_col]
    Xte, yte = te.iloc[:, FEATS], te[label_col]

    model = make_rf()
    model.fit(Xtr, ytr)

    out = {}
    for name, X, y in [("val", Xva, yva), ("test", Xte, yte)]:
        pred = model.predict(X)
        out[name] = {
            "accuracy": round(accuracy_score(y, pred), 4),
            "macro_f1": round(f1_score(y, pred, average="macro"), 4),
        }
        print(f"\n===== {task} | {name} =====")
        print(classification_report(y, pred, digits=4, zero_division=0))

    # 混淆矩阵
    pred_te = model.predict(Xte)
    labels = sorted(yte.unique())
    cm = confusion_matrix(yte, pred_te, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{task} - test confusion matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, f"cm_{task}.png"), dpi=150)

    # 特征重要性 Top15
    imp = pd.Series(model.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
    print(f"\n{task} Top15 重要特征:\n{imp.head(15)}")
    return out

def random_split_check(label_col):
    df = pd.concat([load("faulty_train.csv"), load("faulty_val.csv"), load("faulty_test.csv")])
    X, y = df.iloc[:, FEATS], df[label_col]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m = make_rf().fit(Xtr, ytr)
    return round(f1_score(yte, m.predict(Xte), average="macro"), 4)

if __name__ == "__main__":
    res = {}
    res["type"] = evaluate("fault_type", "faultLabel")
    res["zone"] = evaluate("fault_zone", "locLabel")
    res["random_split_macroF1_type"] = random_split_check("faultLabel")
    res["grouped_test_macroF1_type"] = res["type"]["test"]["macro_f1"]
    print("\n===== 泄漏对比 =====")
    print(res["random_split_macroF1_type"], "vs", res["grouped_test_macroF1_type"])
    with open(os.path.join(ROOT, "rf_results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)