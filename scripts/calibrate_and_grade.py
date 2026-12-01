# -*- coding: utf-8 -*-
"""
可信度层：温度缩放校准 + ECE + 可靠性曲线 + 绿黄红三色分级
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\GridModel\data\processed"


def load_models():
    meta = json.load(open(os.path.join(ROOT, "model_meta.json"), encoding="utf-8"))
    cat = CatBoostClassifier()
    cat.load_model(os.path.join(ROOT, meta["tasks"]["type"]["file"]))
    hgb = joblib.load(os.path.join(ROOT, meta["tasks"]["zone"]["file"]))
    return meta, {"type": cat, "zone": hgb}


def encode(y, classes):
    m = {c: i for i, c in enumerate(classes)}
    return np.array([m[v] for v in y])


def apply_temp(proba, T):
    """p_i ∝ p_i^(1/T)，等价于对 log 概率做温度缩放"""
    z = np.log(np.clip(proba, 1e-12, 1.0)) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(proba, y):
    return -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0)).mean()


def ece(proba, y, n_bins=15):
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() > 0:
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def reliability(proba, y, n_bins=15):
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() > 0:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ns.append(int(m.sum()))
    return xs, ys, ns


def fit_temperature(proba, y):
    res = minimize_scalar(lambda logT: nll(apply_temp(proba, np.exp(logT)), y),
                          bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def entropy(p):
    q = np.clip(p, 1e-12, 1.0)
    return -(q * np.log(q)).sum(axis=1)


def pick_conf_thresholds(conf_cal, conf_raw):
    """绿灯：校准后置信度的高 40% 分位；红灯：原始置信度的低 10% 分位"""
    green = float(np.quantile(conf_cal, 0.60))
    red = float(np.quantile(conf_raw, 0.10))
    return round(green, 4), round(red, 4)


def grade(conf_cal, conf_raw, green, red):
    out = np.empty(len(conf_cal), dtype=object)
    out[:] = "yellow"
    out[conf_cal >= green] = "green"
    out[conf_raw <= red] = "red"
    return out


def _pick(*names):
    for n in names:
        p = os.path.join(ROOT, n)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(names)


def run_task(task, model, meta):
    classes = meta["tasks"][task]["classes"]
    label_col = "faultLabel" if task == "type" else "locLabel"
    cols = meta["features"]

    # 优先用 OpenDSS 同源切分，与当前模型保持同分布
    va = pd.read_csv(_pick("faulty_sim_val.csv", "faulty_3ph_val.csv"))
    te = pd.read_csv(_pick("faulty_sim_test.csv", "faulty_3ph_test.csv"))
    Xv, Xt = va[cols], te[cols]
    yv = encode(va[label_col], classes)
    yt = encode(te[label_col], classes)

    pv, pt = model.predict_proba(Xv), model.predict_proba(Xt)
    T = fit_temperature(pv, yv)
    pv_c, pt_c = apply_temp(pv, T), apply_temp(pt, T)

    res = {
        "task": task, "temperature": round(T, 4),
        "before": {"acc": round(float((pv.argmax(1) == yv).mean()), 4),
                   "nll": round(float(nll(pv, yv)), 4),
                   "ece": round(ece(pv, yv), 4)},
        "after": {"acc": round(float((pv_c.argmax(1) == yv).mean()), 4),
                  "nll": round(float(nll(pv_c, yv)), 4),
                  "ece": round(ece(pv_c, yv), 4)},
    }
    test_acc = float((pt_c.argmax(1) == yt).mean())
    res["test_after"] = {"acc": round(test_acc, 4),
                         "nll": round(float(nll(pt_c, yt)), 4),
                         "ece": round(ece(pt_c, yt), 4),
                         "macro_f1": round(float(f1_score(yt, pt_c.argmax(1), average="macro")), 4)}

    print(f"\n===== {task} =====")
    print(f"温度 T = {T:.4f}")
    print(f"验证集 校准前: acc={res['before']['acc']:.4f} nll={res['before']['nll']:.4f} ECE={res['before']['ece']:.4f}")
    print(f"验证集 校准后: acc={res['after']['acc']:.4f} nll={res['after']['nll']:.4f} ECE={res['after']['ece']:.4f}")
    print(f"测试集 校准后: acc={res['test_after']['acc']:.4f} nll={res['test_after']['nll']:.4f} "
          f"ECE={res['test_after']['ece']:.4f} macroF1={res['test_after']['macro_f1']:.4f}")

    # 可靠性曲线
    xa, ya, _ = reliability(pv, yv)
    xb, yb, _ = reliability(pv_c, yv)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.plot(xa, ya, "-o", label=f"Before (ECE={res['before']['ece']:.3f})")
    ax.plot(xb, yb, "-s", label=f"After  (ECE={res['after']['ece']:.3f})")
    ax.set_xlabel("Predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"{task}: reliability diagram (val)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, f"reliability_{task}.png"), dpi=150)
    plt.close(fig)

    # 三色分级（阈值在验证集上定）
    green, red = pick_conf_thresholds(pv_c.max(axis=1), pv.max(axis=1))

    conf_t = pt_c.max(axis=1)
    H_t = entropy(pt_c)
    correct_t = (pt_c.argmax(1) == yt).astype(float)
    colors = grade(conf_t, pt.max(axis=1), green, red)
    res["thresholds"] = {"green_conf_min": green, "red_conf_max": red}
    res["test_grade"] = {}
    for c in ["green", "yellow", "red"]:
        m = colors == c
        if m.sum():
            res["test_grade"][c] = {
                "count": int(m.sum()), "ratio": round(float(m.mean()), 4),
                "accuracy": round(float(correct_t[m].mean()), 4)}

    errors = correct_t == 0
    red_errors = ((colors == "red") & errors).sum()
    res["error_capture"] = {
        "total_errors": int(errors.sum()),
        "errors_in_red": int(red_errors),
        "capture_rate": round(float(red_errors / max(errors.sum(), 1)), 4)}

    print(f"三色阈值: 绿(校准后置信度)>= {green:.4f}  红(原始置信度)<= {red:.4f}")
    for c, v in res["test_grade"].items():
        print(f"  {c:6s}: {v['count']:4d} 条 ({v['ratio']*100:.1f}%)  该色准确率={v['accuracy']:.4f}")
    print(f"  错误样本被红灯拦截: {res['error_capture']['errors_in_red']}/{res['error_capture']['total_errors']} "
          f"= {res['error_capture']['capture_rate']*100:.1f}%")

    graded = te[["case_id", label_col]].copy()
    graded["pred"] = [classes[i] for i in pt_c.argmax(1)]
    graded["confidence"] = pt_c.max(axis=1).round(4)
    graded["entropy"] = H_t.round(4)
    graded["grade"] = colors
    graded.to_csv(os.path.join(ROOT, f"graded_test_{task}.csv"), index=False, encoding="utf-8-sig")
    return res


if __name__ == "__main__":
    meta, models = load_models()
    out = {"type": run_task("type", models["type"], meta),
           "zone": run_task("zone", models["zone"], meta)}
    with open(os.path.join(ROOT, "calibration_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n已保存 calibration_results.json / reliability_*.png / graded_test_*.csv")
