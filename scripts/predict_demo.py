# -*- coding: utf-8 -*-
"""
加载已保存的模型并推理
用法：python scripts\predict_demo.py [csv路径]
默认用 test 集演示
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = r"D:\GridModel\data\processed"


def load_models():
    meta = json.load(open(os.path.join(ROOT, "model_meta.json"), encoding="utf-8"))
    cat = CatBoostClassifier()
    cat.load_model(os.path.join(ROOT, meta["tasks"]["type"]["file"]))
    hgb = joblib.load(os.path.join(ROOT, meta["tasks"]["zone"]["file"]))
    return meta, cat, hgb


def predict(df, meta, cat, hgb):
    X = df[meta["features"]]                      # 列顺序必须和训练时一致
    idx_type = cat.predict(X).ravel().astype(int)  # 0-10
    idx_zone = hgb.predict(X).astype(int)          # 0-3

    type_names = meta["tasks"]["type"]["classes"]
    zone_names = meta["tasks"]["zone"]["classes"]
    out = df[["case_id", "locLabel", "faultLabel"]].copy()
    out["pred_type"] = [type_names[i] for i in idx_type]
    out["pred_zone"] = [zone_names[i] for i in idx_zone]

    proba = cat.predict_proba(X)
    p = np.clip(proba, 1e-12, 1.0)
    out["confidence"] = proba.max(axis=1).round(4)         # 最大类概率
    out["entropy"] = (-(p * np.log(p)).sum(axis=1)).round(4)  # 预测熵
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "faulty_3ph_test.csv")
    df = pd.read_csv(path)
    meta, cat, hgb = load_models()

    res = predict(df, meta, cat, hgb)
    print(f"样本数: {len(res)}   文件: {path}\n")
    print(res.head(10).to_string(index=False))

    if "faultLabel" in df.columns:
        acc_t = accuracy_score(df["faultLabel"], res["pred_type"])
        f1_t = f1_score(df["faultLabel"], res["pred_type"], average="macro")
        acc_z = accuracy_score(df["locLabel"].astype(str), res["pred_zone"].astype(str))
        f1_z = f1_score(df["locLabel"].astype(str), res["pred_zone"].astype(str), average="macro")
        print(f"\n类型: acc={acc_t:.4f}  macroF1={f1_t:.4f}")
        print(f"区段: acc={acc_z:.4f}  macroF1={f1_z:.4f}")

        # 高熵样本（模型最不确定的）
        print("\n预测熵最高的 10 条（最不可信）:")
        print(res.sort_values("entropy", ascending=False)
              .head(10)[["case_id", "faultLabel", "pred_type", "confidence", "entropy"]]
              .to_string(index=False))

    out_path = os.path.join(ROOT, "predictions_demo.csv")
    res.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n预测结果已保存: {out_path}")
