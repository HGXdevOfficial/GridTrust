# -*- coding: utf-8 -*-
"""
前置故障检测器：二分类（正常=0 / 故障=1）
==========================================================
目的：在“故障类型分类 / 区段分类”之前加一道门，先判断当前量测
      是“正常工况”还是“存在故障”。判正常就直接输出“正常运行”，
      不再调用下游 CatBoost(type) + HGB(zone) 模型，避免正常工况
      被强行归到某一类故障而产生误报。

数据：healthy_3ph_*（正常）+ faulty_3ph_*（故障），已按 train/val/test 切分。
特征：与主模型完全一致的 144 维（以 faulty 的 feat_cols 为准，healthy 多余的
      lineLength 列会被忽略，保证后续 app.py 集成时特征不串位）。
不平衡：健康 352 : 故障 3872 ≈ 1 : 11，统一用 class_weight="balanced"。

候选模型（性价比优先，纯数值表格数据）：
    LR   —— 线性基线（LogisticRegression，快、可解释）
    HGB  —— sklearn HistGradientBoosting（项目已有依赖，零额外安装）
    LGB  —— LightGBM（若已安装；速度与精度兼顾，通常最优）
    CAT  —— CatBoost（项目已有依赖；对不平衡稳健）
脚本自动对比，选“测试集 F1 最高”的模型保存。

阈值策略（关键，电力场景不能漏报）：
    在 val 集上选阈值（不碰 test，避免泄漏），给出两档：
      (A) accuracy / F1 优先：val 上 F1 最大的阈值
      (B) 高召回不漏报优先：val 上 recall≥0.99 时 precision 最高的阈值
          （若达不到 0.99，退到 recall≥0.95；再不行取 recall 最大的阈值）
    保存到 detector_meta.json 的 recommended_threshold，默认推荐 (B)，
    并标注 (A) 供“偏向准确率”时切换。

运行：python scripts/train_fault_detector.py
输出：data/processed/
      model_detector.joblib (或 .cbm)   —— 最优检测器模型
      detector_meta.json                —— 特征列 / 阈值 / 指标
      detector_results.json             —— 各模型对比 + 阈值明细
      cm_detector_<model>.png           —— 混淆矩阵
      threshold_detector.png            —— F1/Precision/Recall-阈值曲线
"""
import os
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             precision_recall_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
# 修复：Windows 下 matplotlib 默认字体不含中文，图片里中文会变方框
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = r"D:\GridModel\data\processed"
LABELS = ["locLabel", "measloc", "resistance", "faultLabel"]
RANDOM_STATE = 42


def load(n):
    return pd.read_csv(os.path.join(ROOT, n))


def feat_cols(df):
    """与 train_boosting.py 完全一致：排除标签列与 case_id。"""
    return [c for c in df.columns if c not in LABELS and c != "case_id"]


def build_candidates():
    """返回 (名称, 模型) 列表；缺失的依赖自动跳过并提示。"""
    cands = []
    # LR 必须先标准化特征，否则量纲差异导致不收敛；n_jobs 在 sklearn>=1.8 已失效故不传
    cands.append(("LR", Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced",
                                   random_state=RANDOM_STATE)),
    ])))
    cands.append(("HGB", HistGradientBoostingClassifier(
        max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        class_weight="balanced", random_state=RANDOM_STATE)))
    try:
        import lightgbm as lgb
        cands.append(("LGB", lgb.LGBMClassifier(
            n_estimators=900, learning_rate=0.03, num_leaves=31,
            min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE,
            verbosity=-1)))
    except ImportError:
        print("[跳过] 未安装 lightgbm，不评估 LGB（建议 pip install lightgbm）")
    try:
        from catboost import CatBoostClassifier
        cands.append(("CAT", CatBoostClassifier(
            iterations=900, learning_rate=0.05, depth=6,
            loss_function="Logloss", auto_class_weights="Balanced",
            verbose=0, thread_count=-1, random_seed=RANDOM_STATE,
            allow_writing_files=False)))
    except ImportError:
        print("[跳过] 未安装 catboost，不评估 CAT")
    return cands


def positive_proba(model, X):
    """统一取正类（故障=1）的概率。"""
    p = model.predict_proba(X)
    classes = list(model.classes_)
    idx = classes.index(1)
    return p[:, idx]


def find_thresholds(y_true, proba):
    """在给定集上选两档阈值：(A) F1 最优；(B) 高召回优先。返回 dict。"""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    # precision_recall_curve 的 thr 比 prec/rec 少 1 个（末尾补 1.0）
    f1s = 2 * prec * rec / (prec + rec + 1e-12)

    # (A) F1 最大
    a_idx = int(np.argmax(f1s))
    thr_a = float(thr[a_idx]) if a_idx < len(thr) else 1.0

    # (B) 高召回优先：找 recall >= 0.99 的点中 precision 最高的阈值
    def best_thr_at_recall(target):
        mask = rec >= target
        if not mask.any():
            return None
        cand_idx = np.where(mask)[0]
        # 在这些点里挑 precision 最高的；若并列取阈值更大的（更保守）
        best_i = cand_idx[np.argmax(prec[cand_idx])]
        return float(thr[best_i]) if best_i < len(thr) else None

    thr_b = best_thr_at_recall(0.99)
    if thr_b is None:
        thr_b = best_thr_at_recall(0.95)
    if thr_b is None:
        thr_b = float(thr[int(np.argmax(rec))]) if len(thr) else 0.5

    return {"thr_f1": thr_a, "thr_safe": thr_b}


def metrics_at(y_true, proba, thr):
    y_pred = (proba >= thr).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def plot_cm(name, y_true, proba, thr):
    y_pred = (proba >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    labels = ["正常", "故障"]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    ax.set_title(f"故障检测器混淆矩阵 - {name} (阈值={thr:.3f})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, f"cm_detector_{name}.png"), dpi=150)
    plt.close(fig)


def plot_threshold_curve(y_true, proba, name):
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1s = 2 * prec * rec / (prec + rec + 1e-12)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thr, f1s[:-1], label="F1", color="#2563eb")
    ax.plot(thr, prec[:-1], label="Precision(精确率)", color="#16a34a")
    ax.plot(thr, rec[:-1], label="Recall(召回率)", color="#dc2626")
    ax.set_xlabel("阈值（判故障的概率下界）")
    ax.set_ylabel("得分")
    ax.set_title(f"{name} - 阈值曲线（右移=更保守/少误报/可能漏报）")
    ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "threshold_detector.png"), dpi=150)
    plt.close(fig)


def main():
    print("=" * 64)
    print("训练前置故障检测器（正常=0 / 故障=1）")
    print("=" * 64)

    # 1. 加载数据，打标签
    h_tr, h_va, h_te = load("healthy_3ph_train.csv"), load("healthy_3ph_val.csv"), load("healthy_3ph_test.csv")
    f_tr, f_va, f_te = load("faulty_3ph_train.csv"), load("faulty_3ph_val.csv"), load("faulty_3ph_test.csv")

    # 特征列以 faulty 为准（144 维，与主模型一致）
    cols = feat_cols(f_tr)
    print(f"特征列数: {len(cols)}（与主模型一致）")
    print(f"训练集: 正常 {len(h_tr)} + 故障 {len(f_tr)} = {len(h_tr)+len(f_tr)}")
    print(f"验证集: 正常 {len(h_va)} + 故障 {len(f_va)} = {len(h_va)+len(f_va)}")
    print(f"测试集: 正常 {len(h_te)} + 故障 {len(f_te)} = {len(h_te)+len(f_te)}")

    Xtr = pd.concat([h_tr[cols], f_tr[cols]], ignore_index=True)
    ytr = pd.concat([pd.Series([0] * len(h_tr)), pd.Series([1] * len(f_tr))], ignore_index=True)
    Xva = pd.concat([h_va[cols], f_va[cols]], ignore_index=True)
    yva = pd.concat([pd.Series([0] * len(h_va)), pd.Series([1] * len(f_va))], ignore_index=True)
    Xte = pd.concat([h_te[cols], f_te[cols]], ignore_index=True)
    yte = pd.concat([pd.Series([0] * len(h_te)), pd.Series([1] * len(f_te))], ignore_index=True)

    # 2. 训练并对比候选模型
    candidates = build_candidates()
    results = {}
    for name, model in candidates:
        t0 = time.time()
        model.fit(Xtr, ytr)
        fit_s = round(time.time() - t0, 1)
        p_va = positive_proba(model, Xva)
        p_te = positive_proba(model, Xte)

        # 在 val 上选阈值
        th = find_thresholds(yva.to_numpy(), p_va)
        # test 上分别报告两档阈值 + 默认 0.5
        m_default = metrics_at(yte.to_numpy(), p_te, 0.5)
        m_f1 = metrics_at(yte.to_numpy(), p_te, th["thr_f1"])
        m_safe = metrics_at(yte.to_numpy(), p_te, th["thr_safe"])
        auc = round(float(roc_auc_score(yte.to_numpy(), p_te)), 4)

        results[name] = {
            "fit_s": fit_s, "test_auc": auc,
            "thr_default_0.5": m_default,
            "thr_f1": {"threshold": round(th["thr_f1"], 4), **m_f1},
            "thr_safe": {"threshold": round(th["thr_safe"], 4), **m_safe},
            "_model": model, "_p_te": p_te,
        }
        print(f"\n[{name}] 耗时 {fit_s}s  test AUC={auc}")
        print(f"    阈值 0.5     : acc={m_default['accuracy']:.4f} prec={m_default['precision']:.4f} "
              f"recall={m_default['recall']:.4f} f1={m_default['f1']:.4f}")
        print(f"    F1最优阈值 {th['thr_f1']:.3f}: acc={m_f1['accuracy']:.4f} prec={m_f1['precision']:.4f} "
              f"recall={m_f1['recall']:.4f} f1={m_f1['f1']:.4f}")
        print(f"    高召回阈值 {th['thr_safe']:.3f}: acc={m_safe['accuracy']:.4f} prec={m_safe['precision']:.4f} "
              f"recall={m_safe['recall']:.4f} f1={m_safe['f1']:.4f}  ← 不漏报优先")

    # 3. 选最优模型：以“高召回阈值下的 F1”为主排序（兼顾不漏报与准确），
    #    并打印按准确率 / F1 的排序供参考。
    rows = []
    for name, r in results.items():
        rows.append({
            "model": name,
            "test_auc": r["test_auc"],
            "safe_f1": r["thr_safe"]["f1"],
            "safe_recall": r["thr_safe"]["recall"],
            "safe_precision": r["thr_safe"]["precision"],
            "safe_acc": r["thr_safe"]["accuracy"],
            "f1_thr_f1": r["thr_f1"]["f1"],
            "f1_thr_acc": r["thr_f1"]["accuracy"],
            "default_acc": r["thr_default_0.5"]["accuracy"],
        })
    df = pd.DataFrame(rows)
    print("\n" + "=" * 64)
    print("模型对比（按高召回阈值 F1 排序）：")
    print(df.sort_values("safe_f1", ascending=False).to_string(index=False))

    best_name = df.sort_values("safe_f1", ascending=False).iloc[0]["model"]
    best = results[best_name]
    print(f"\n>> 选定模型: {best_name}  (高召回策略 test F1={best['thr_safe']['f1']}, "
          f"recall={best['thr_safe']['recall']}, acc={best['thr_safe']['accuracy']})")

    # 4. 保存最优模型
    model = best["_model"]
    import joblib
    if best_name == "CAT":
        model_path = os.path.join(ROOT, "model_detector.cbm")
        model.save_model(model_path)
    else:
        model_path = os.path.join(ROOT, "model_detector.joblib")
        joblib.dump(model, model_path)
    print(f"已保存模型: {model_path}")

    # 5. 画混淆矩阵（用推荐的高召回阈值）与阈值曲线
    plot_cm(best_name, yte.to_numpy(), best["_p_te"], best["thr_safe"]["threshold"])
    plot_threshold_curve(yte.to_numpy(), best["_p_te"], best_name)

    # 6. 写元信息与结果（去掉内部字段）
    meta = {
        "task": "fault_detector_binary",
        "description": "前置二分类：0=正常工况, 1=存在故障。判正常则不调用下游 type/zone 模型。",
        "model": best_name,
        "file": os.path.basename(model_path),
        "features": cols,
        "n_features": len(cols),
        "classes": {"0": "正常", "1": "故障"},
        "class_balance": {"healthy": int(len(h_tr) + len(h_va) + len(h_te)),
                          "faulty": int(len(f_tr) + len(f_va) + len(f_te))},
        "recommended_threshold": best["thr_safe"]["threshold"],
        "threshold_policy": {
            "safe_recall_first": {
                "threshold": best["thr_safe"]["threshold"],
                "goal": "漏报率最低（recall≥0.99 优先），推荐用于电力安全场景",
                **best["thr_safe"],
            },
            "accuracy_f1_first": {
                "threshold": best["thr_f1"]["threshold"],
                "goal": "准确率 / F1 优先（可能增加少量漏报）",
                **best["thr_f1"],
            },
        },
        "metrics_test": {"auc": best["test_auc"],
                         "safe": best["thr_safe"], "f1": best["thr_f1"],
                         "default_0.5": best["thr_default_0.5"]},
    }
    with open(os.path.join(ROOT, "detector_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    out_results = {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in results.items()}
    with open(os.path.join(ROOT, "detector_results.json"), "w", encoding="utf-8") as f:
        json.dump({"comparison": rows, "per_model": out_results,
                   "best": best_name}, f, ensure_ascii=False, indent=2)
    print("已保存 detector_meta.json / detector_results.json / 混淆矩阵图 / 阈值曲线图")
    print("=" * 64)
    print("下一步：在 app.py 的 infer_row 之前加载此模型，先判有无故障，再决定是否调用下游模型。")


if __name__ == "__main__":
    main()
