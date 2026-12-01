# -*- coding: utf-8 -*-
"""
用 OpenDSS 仿真生成训练数据，并重训三个模型（detector / type / zone）。
关键：数据生成与实时推理共用 sim_engine.features_3phase，保证特征契约自洽。
旧模型备份为 *_legacy.*，新模型覆盖原文件名，app.py 无需改加载逻辑。
"""
import os
import sys
import json
import time
import shutil
import warnings
import random

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_engine import SimEngine, feature_order, ZONE_BUS

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "processed")
FEATS = feature_order()
ZONES = [1, 2, 3, 4]
TYPES = ["AG", "BG", "CG", "AB", "BC", "AC", "ABG", "BCG", "ACG", "ABC", "ABCG"]
R_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.3]
LOAD_VARIANTS = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]  # 负荷标幺变化，增加正常样本多样性
HEALTHY_REPEATS = 8  # 每个(负荷,观测点)的噪声重复数，拓宽健康类在特征空间的覆盖，降低误报


def set_loads(eng, factor):
    base = {"Z1L": 120, "Z2L": 180, "Z3L": 90, "Z4L": 60}
    for name, kw in base.items():
        try:
            eng.dss.Text.Command(f"Load.{name}.kW={kw * factor:.1f}")
        except Exception:
            pass


def collect_features(eng, measloc, rng):
    """从指定观测点取一帧特征（带随机噪声种子，保证样本间有差异）"""
    obs = eng.observe(measloc, n=256)
    return obs["features"]


def generate():
    eng = SimEngine()
    eng.compile()
    rng = random.Random(42)

    healthy_rows = []
    faulty_rows = []
    cid = 0

    # ---- 正常样本：4 观测点 × 负荷变化 × 多次 ----
    for f in LOAD_VARIANTS:
        set_loads(eng, f)
        for _ in range(HEALTHY_REPEATS):  # 噪声重复
            for m in ZONES:
                feats = collect_features(eng, m, rng)
                row = {"case_id": cid}
                row.update(feats)
                row["measloc"] = m
                row["lineLength"] = round(0.5 + 0.5 * (m - 1), 3)
                healthy_rows.append(row)
                cid += 1

    # ---- 故障样本：zone × type × R × 4 观测点 ----
    for z in ZONES:
        for t in TYPES:
            for R in R_GRID:
                ok = eng.inject_fault(z, t, R=R)
                if not ok:
                    eng.clear_fault()
                    continue
                for f in [0.9, 1.0, 1.1]:  # 少量负荷变化
                    set_loads(eng, f)
                    for m in ZONES:  # 每个故障从 4 个观测点都观测
                        feats = collect_features(eng, m, rng)
                        row = {"case_id": cid}
                        row.update(feats)
                        row["locLabel"] = z
                        row["measloc"] = m
                        row["resistance"] = R
                        row["faultLabel"] = t
                        faulty_rows.append(row)
                        cid += 1
                eng.clear_fault()

    # 恢复默认负荷
    set_loads(eng, 1.0)
    hdf = pd.DataFrame(healthy_rows)
    fdf = pd.DataFrame(faulty_rows)
    # 保证列顺序：case_id + 特征 + 标签
    hcols = ["case_id"] + FEATS + [c for c in hdf.columns if c not in ["case_id"] + FEATS]
    fcols = ["case_id"] + FEATS + [c for c in fdf.columns if c not in ["case_id"] + FEATS]
    hdf = hdf[hcols]
    fdf = fdf[fcols]
    hdf.to_csv(os.path.join(DATA, "healthy_sim_3ph.csv"), index=False)
    fdf.to_csv(os.path.join(DATA, "faulty_sim_3ph.csv"), index=False)
    print(f"生成完成: healthy={len(hdf)}  faulty={len(fdf)}")
    return hdf, fdf


def group_split(df, group_cols, seed=42):
    rng = random.Random(seed)
    keys = df[group_cols].astype(str).agg("|".join, axis=1)
    groups = list(keys.unique())
    rng.shuffle(groups)
    n = len(groups)
    n_te = max(1, round(n * 0.15))
    n_va = max(1, round(n * 0.10))
    te = set(groups[:n_te])
    va = set(groups[n_te:n_te + n_va])
    tr = set(groups[n_te + n_va:])
    m = keys
    return df[m.isin(tr)], df[m.isin(va)], df[m.isin(te)]


def backup_old():
    for f in ["model_detector.joblib", "model_cat_type.cbm", "model_hgb_zone.joblib",
              "model_meta.json", "detector_meta.json"]:
        src = os.path.join(DATA, f)
        if os.path.exists(src):
            bak = os.path.join(DATA, f.replace(".", "_legacy.", 1))
            if not os.path.exists(bak):
                shutil.copy(src, bak)
    print("旧模型已备份为 *_legacy.*")


def train_all(hdf, fdf):
    feats = FEATS
    Xh_tr, Xh_va, Xh_te = group_split(hdf, ["measloc", "lineLength"])
    Xf_tr, Xf_va, Xf_te = group_split(fdf, ["locLabel", "faultLabel", "resistance"])

    # 落盘分组切分，供 app.build_state / 校准脚本复用同源数据，避免跨分布错位
    for name, df in [("faulty_sim_train.csv", Xf_tr), ("faulty_sim_val.csv", Xf_va),
                     ("faulty_sim_test.csv", Xf_te), ("healthy_sim_train.csv", Xh_tr),
                     ("healthy_sim_val.csv", Xh_va), ("healthy_sim_test.csv", Xh_te)]:
        df.to_csv(os.path.join(DATA, name), index=False)

    # ===== 二分类器 =====
    Xtr = pd.concat([Xh_tr[feats], Xf_tr[feats]], ignore_index=True)
    ytr = np.r_[np.zeros(len(Xh_tr)), np.ones(len(Xf_tr))]
    Xva = pd.concat([Xh_va[feats], Xf_va[feats]], ignore_index=True)
    yva = np.r_[np.zeros(len(Xh_va)), np.ones(len(Xf_va))]
    Xte = pd.concat([Xh_te[feats], Xf_te[feats]], ignore_index=True)
    yte = np.r_[np.zeros(len(Xh_te)), np.ones(len(Xf_te))]

    det = HistGradientBoostingClassifier(
        max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        class_weight="balanced", random_state=42)
    det.fit(Xtr, ytr)
    p_va = det.predict_proba(Xva)[:, 1]
    p_te = det.predict_proba(Xte)[:, 1]
    # 阈值：val 上 F1 最优
    from sklearn.metrics import precision_recall_curve
    pre, rec, thr = precision_recall_curve(yva, p_va)
    f1s = 2 * pre * rec / (pre + rec + 1e-12)
    best = int(np.argmax(f1s))
    threshold = float(thr[best]) if best < len(thr) else 0.5
    pred_te = (p_te >= threshold).astype(int)
    det_test = {
        "auc": round(float(roc_auc_score(yte, p_te)), 4),
        "accuracy": round(float(accuracy_score(yte, pred_te)), 4),
        "precision": round(float(precision_score(yte, pred_te)), 4),
        "recall": round(float(recall_score(yte, pred_te)), 4),
        "f1": round(float(f1_score(yte, pred_te)), 4),
    }
    # 诚实指标：随机 5 折 CV
    Xall = pd.concat([Xtr, Xva, Xte], ignore_index=True)
    yall = np.r_[ytr, yva, yte]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    cv_acc = cross_val_score(HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.05, class_weight="balanced", random_state=0),
        Xall, yall, cv=cv, scoring="accuracy", n_jobs=1)
    cv_lr = cross_val_score(Pipeline([("s", StandardScaler()),
                                      ("c", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
                            Xall, yall, cv=cv, scoring="accuracy", n_jobs=1)
    backup_old()
    joblib.dump(det, os.path.join(DATA, "model_detector.joblib"))
    detector_meta = {
        "task": "fault_detector_binary",
        "source": "OpenDSS realtime simulation (sim_engine)",
        "model": "HGB", "file": "model_detector.joblib",
        "features": feats, "n_features": len(feats),
        "classes": {"0": "正常", "1": "故障"},
        "class_balance": {"healthy": int(len(hdf)), "faulty": int(len(fdf))},
        "recommended_threshold": threshold,
        "metrics_test": det_test,
        "cv5_hgb_acc": [round(float(x), 4) for x in cv_acc],
        "cv5_lr_acc": [round(float(x), 4) for x in cv_lr],
        "note": "test 指标基于分组划分；cv5 为随机打散的诚实估计",
    }
    json.dump(detector_meta, open(os.path.join(DATA, "detector_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[detector] test={det_test}  cv5_HGB={cv_acc.mean():.4f}  cv5_LR={cv_lr.mean():.4f}  thr={threshold:.3f}")

    # ===== 故障类型 (CatBoost, 11 类) =====
    ytr_t = Xf_tr["faultLabel"]
    yte_t = Xf_te["faultLabel"]
    cat = CatBoostClassifier(iterations=500, learning_rate=0.08, depth=6,
                             loss_function="MultiClass", auto_class_weights="Balanced",
                             random_seed=42, verbose=False)
    cat.fit(Xf_tr[feats], ytr_t)
    pred_t = cat.predict(Xf_te[feats]).ravel()
    t_acc = round(float(accuracy_score(yte_t, pred_t)), 4)
    cat.save_model(os.path.join(DATA, "model_cat_type.cbm"))
    print(f"[type CatBoost] test_acc={t_acc}")

    # ===== 故障区段 (HGB, 4 类) =====
    # 契约与 train_boosting.py 一致：真实标签编码为 0..n-1 后再训练，
    # 这样 hgb.predict 返回下标；zone_classes（写入 meta）保存真实标签，
    # app.py / infer_sim 用 zone_classes[idx] 还原，避免越界与错位。
    zone_real = sorted(Xf_tr["locLabel"].astype(int).unique().tolist())
    z2i = {c: i for i, c in enumerate(zone_real)}
    ytr_z = Xf_tr["locLabel"].astype(int).map(z2i)
    yte_z = Xf_te["locLabel"].astype(int).map(z2i)
    hgb = HistGradientBoostingClassifier(
        max_iter=600, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=1.0, class_weight="balanced", random_state=42)
    hgb.fit(Xf_tr[feats], ytr_z)
    pred_z = hgb.predict(Xf_te[feats])
    z_acc = round(float(accuracy_score(yte_z, pred_z)), 4)
    joblib.dump(hgb, os.path.join(DATA, "model_hgb_zone.joblib"))
    print(f"[zone HGB] test_acc={z_acc}")

    # 混淆矩阵（type / zone）存图便于检查
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        pred_z_dec = [zone_real[int(i)] for i in pred_z]
        yte_z_dec = [zone_real[int(i)] for i in yte_z]
        for name, y_true, y_pred, labels, fname in [
            ("type", yte_t, pred_t, TYPES, "cm_type_sim.png"),
            ("zone", yte_z_dec, pred_z_dec, zone_real, "cm_zone_sim.png"),
        ]:
            cm = confusion_matrix(y_true, y_pred, labels=labels)
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45)
            ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_title(f"{name} 混淆矩阵 (acc={t_acc if name=='type' else z_acc})")
            fig.colorbar(im); fig.tight_layout()
            fig.savefig(os.path.join(DATA, fname), dpi=120); plt.close(fig)
    except Exception as e:
        print("画图跳过:", e)

    # 更新 model_meta.json（覆盖原文件，保留旧结构）
    # 关键：classes 顺序必须与模型 predict_proba 的列顺序（即 classes_）一致，
    # 否则 app.py 里 argmax 后查 classes 会错位。
    model_meta = {
        "features": feats,
        "data_source": "OpenDSS realtime simulation (sim_engine), IEEE-like 4-zone feeder",
        "tasks": {
            "type": {"model": "CAT", "file": "model_cat_type.cbm",
                     "classes": [str(c) for c in cat.classes_], "test_acc": t_acc},
            "zone": {"model": "HGB", "file": "model_hgb_zone.joblib",
                     "classes": zone_real, "test_acc": z_acc},
        },
    }
    json.dump(model_meta, open(os.path.join(DATA, "model_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("已保存 model_meta.json / detector_meta.json / 新模型")


if __name__ == "__main__":
    t0 = time.time()
    if "--train-only" in sys.argv:
        hdf = pd.read_csv(os.path.join(DATA, "healthy_sim_3ph.csv"))
        fdf = pd.read_csv(os.path.join(DATA, "faulty_sim_3ph.csv"))
        print(f"复用已有数据: healthy={len(hdf)}  faulty={len(fdf)}")
    else:
        hdf, fdf = generate()
    train_all(hdf, fdf)
    print(f"总耗时 {time.time()-t0:.1f}s")
