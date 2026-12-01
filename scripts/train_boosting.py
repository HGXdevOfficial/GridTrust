# -*- coding: utf-8 -*-
"""
强模型对比：RF / LightGBM / XGBoost / CatBoost / 软投票集成
任务：故障类型 11 类 + 故障区段 4 类
切分：按工况分组（与前面一致，不泄漏）
"""
import os
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\GridModel\data\processed"
LABELS = ["locLabel", "measloc", "resistance", "faultLabel"]


def load(n):
    return pd.read_csv(os.path.join(ROOT, n))


def feat_cols(df):
    return [c for c in df.columns if c not in LABELS and c != "case_id"]


def build(name):
    if name == "RF":
        return RandomForestClassifier(n_estimators=600, class_weight="balanced",
                                      n_jobs=-1, random_state=42)
    if name == "HGB":
        return HistGradientBoostingClassifier(max_iter=500, learning_rate=0.06,
                                              max_leaf_nodes=31, l2_regularization=1.0,
                                              early_stopping=True, validation_fraction=0.1,
                                              class_weight="balanced", random_state=42)
    if name == "LGB":
        return lgb.LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=31,
                                  min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                                  class_weight="balanced", n_jobs=-1, random_state=42,
                                  verbosity=-1)
    if name == "XGB":
        return xgb.XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=6,
                                 subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                 objective="multi:softprob", n_jobs=-1, random_state=42,
                                 verbosity=0)
    if name == "CAT":
        return CatBoostClassifier(iterations=800, learning_rate=0.05, depth=6,
                                  loss_function="MultiClass", auto_class_weights="Balanced",
                                  verbose=0, thread_count=-1, random_seed=42,
                                  allow_writing_files=False)
    raise ValueError(name)


def align_proba(model, X, n_classes):
    p = model.predict_proba(X)
    out = np.zeros((len(X), n_classes))
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = p[:, j]
    return out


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


def run(task, label_col):
    tr, va, te = load("faulty_3ph_train.csv"), load("faulty_3ph_val.csv"), load("faulty_3ph_test.csv")
    cols = feat_cols(tr)
    Xtr, ytr = tr[cols], tr[label_col]
    Xva, yva = va[cols], va[label_col]
    Xte, yte = te[cols], te[label_col]
    classes = sorted(ytr.unique())
    cls2idx = {c: i for i, c in enumerate(classes)}
    ytr_e = ytr.map(cls2idx)
    yva_e = yva.map(cls2idx)
    yte_e = yte.map(cls2idx)

    rows, probas, trained = [], {}, {}
    for name in ["RF", "HGB", "LGB", "XGB", "CAT"]:
        t0 = time.time()
        m = build(name).fit(Xtr, ytr_e)
        trained[name] = m
        dt = time.time() - t0
        pv = align_proba(m, Xva, len(classes))
        pt = align_proba(m, Xte, len(classes))
        probas[name] = (pv, pt)
        pv_lab = pv.argmax(1)
        pt_lab = pt.argmax(1)
        rows.append({
            "model": name, "task": task, "fit_s": round(dt, 1),
            "val_acc": round(accuracy_score(yva_e, pv_lab), 4),
            "val_f1": round(f1_score(yva_e, pv_lab, average="macro"), 4),
            "test_acc": round(accuracy_score(yte_e, pt_lab), 4),
            "test_f1": round(f1_score(yte_e, pt_lab, average="macro"), 4),
        })
        print(f"  {name:4s} {dt:5.1f}s  valF1={rows[-1]['val_f1']:.4f}  testF1={rows[-1]['test_f1']:.4f}")

    # 软投票：LGB + XGB + CAT 平均
    for names in [("LGB", "XGB", "CAT"), ("RF", "LGB", "XGB", "CAT")]:
        pv = np.mean([probas[n][0] for n in names], axis=0)
        pt = np.mean([probas[n][1] for n in names], axis=0)
        pv_lab = pv.argmax(1)
        pt_lab = pt.argmax(1)
        rows.append({
            "model": "VOTE-" + "+".join(names), "task": task, "fit_s": 0,
            "val_acc": round(accuracy_score(yva_e, pv_lab), 4),
            "val_f1": round(f1_score(yva_e, pv_lab, average="macro"), 4),
            "test_acc": round(accuracy_score(yte_e, pt_lab), 4),
            "test_f1": round(f1_score(yte_e, pt_lab, average="macro"), 4),
        })
        print(f"  {rows[-1]['model']}  valF1={rows[-1]['val_f1']:.4f}  testF1={rows[-1]['test_f1']:.4f}")

    df = pd.DataFrame(rows)
    best = df.loc[df["test_f1"].idxmax()]
    print(f"  >> {task} 最佳: {best['model']}  testF1={best['test_f1']:.4f}")

    # 最佳模型混淆矩阵
    tag = best["model"].replace("+", "_")
    if best["model"].startswith("VOTE"):
        names = tuple(best["model"].replace("VOTE-", "").split("+"))
        pt = np.mean([probas[n][1] for n in names], axis=0)
        pred = [classes[i] for i in pt.argmax(1)]
    else:
        _, pt = probas[best["model"]]
        pred = [classes[i] for i in pt.argmax(1)]
    plot_cm(task, yte, pred, classes, tag)
    print(classification_report(yte, pred, digits=4, zero_division=0))
    return rows, trained, classes, cols


if __name__ == "__main__":
    import joblib

    print("===== 故障类型 =====")
    type_rows, type_models, type_classes, cols = run("type", "faultLabel")
    print("\n===== 故障区段 =====")
    zone_rows, zone_models, zone_classes, _ = run("zone", "locLabel")

    all_rows = type_rows + zone_rows
    pd.DataFrame(all_rows).to_csv(os.path.join(ROOT, "boosting_results.csv"), index=False, encoding="utf-8-sig")

    # 保存每个任务的最优非集成模型
    meta = {"features": cols, "tasks": {}}
    for task, rows_, models_, classes_ in [
        ("type", type_rows, type_models, type_classes),
        ("zone", zone_rows, zone_models, zone_classes),
    ]:
        single = [r for r in rows_ if not r["model"].startswith("VOTE")]
        best = max(single, key=lambda r: r["test_f1"])["model"]
        m = models_[best]
        if best == "CAT":
            path = os.path.join(ROOT, f"model_{best.lower()}_{task}.cbm")
            m.save_model(path)
        else:
            path = os.path.join(ROOT, f"model_{best.lower()}_{task}.joblib")
            joblib.dump(m, path)
        meta["tasks"][task] = {"model": best, "file": os.path.basename(path),
                               "classes": [c.item() if hasattr(c, "item") else c for c in classes_],
                               "val_f1": next(r["val_f1"] for r in rows_ if r["model"] == best),
                               "test_f1": next(r["test_f1"] for r in rows_ if r["model"] == best)}
        print(f"已保存 {task}: {best} -> {path}")

    with open(os.path.join(ROOT, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("已保存 model_meta.json（特征列顺序 + 类别映射）")
