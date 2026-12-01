# -*- coding: utf-8 -*-
"""
L3 校核：多域证据一致性
时域 / 频域 / 小波三个证据源各自独立判断故障类型，
三者不一致即判定证据链冲突，并对该样本降级（绿->黄，黄->红）
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibrate_and_grade import (load_models, apply_temp, fit_temperature,
                                 entropy, pick_conf_thresholds, grade)

ROOT = r"D:\GridModel\data\processed"
TIME = {"norm_t", "mean_t", "std_t", "skew_t", "kurt_t", "max_t"}
FREQ = {"norm_f", "mean_f", "std_f", "skew_f", "kurt_f", "max_f"}


def domain_cols(cols, kind):
    out = []
    for c in cols:
        base = c.rsplit("_", 1)[0]
        if kind == "time" and base in TIME:
            out.append(c)
        elif kind == "freq" and base in FREQ:
            out.append(c)
        elif kind == "wave" and base not in TIME | FREQ:
            out.append(c)
    return out


def main():
    meta, models = load_models()
    cat = models["type"]
    classes = meta["tasks"]["type"]["classes"]
    cols = meta["features"]

    tr = pd.read_csv(os.path.join(ROOT, "faulty_3ph_train.csv"))
    va = pd.read_csv(os.path.join(ROOT, "faulty_3ph_val.csv"))
    te = pd.read_csv(os.path.join(ROOT, "faulty_3ph_test.csv"))

    # ---- 校准 + 基线三色分级 ----
    pv, pt = cat.predict_proba(va[cols]), cat.predict_proba(te[cols])
    yv = np.array([classes.index(v) for v in va["faultLabel"]])
    yt = np.array([classes.index(v) for v in te["faultLabel"]])
    T = fit_temperature(pv, yv)
    pv_c, pt_c = apply_temp(pv, T), apply_temp(pt, T)
    green, red = pick_conf_thresholds(pv_c.max(1), pv.max(1))

    pred_idx = pt_c.argmax(1)
    pred = [classes[i] for i in pred_idx]
    correct = pred_idx == yt
    colors = grade(pt_c.max(1), pt.max(1), green, red)

    # ---- 多域证据一致性 ----
    dom_pred = {}
    for kind in ["time", "freq", "wave"]:
        cs = domain_cols(cols, kind)
        m = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   n_jobs=-1, random_state=42).fit(tr[cs], tr["faultLabel"])
        dom_pred[kind] = np.array([classes.index(v) for v in m.predict(te[cs])])

    conflict = ~((dom_pred["time"] == dom_pred["freq"]) &
                 (dom_pred["freq"] == dom_pred["wave"]))
    evidence = []
    for i in range(len(te)):
        if conflict[i]:
            evidence.append(
                f"多域证据不一致：时域={classes[dom_pred['time'][i]]} "
                f"频域={classes[dom_pred['freq'][i]]} 小波={classes[dom_pred['wave'][i]]}")
        else:
            evidence.append(f"三域一致：{pred[i]}")

    print("===== 多域证据一致性 =====")
    print(f"触发冲突: {conflict.sum()}/{len(te)} ({conflict.mean()*100:.1f}%)")
    if conflict.sum():
        print(f"  冲突样本错误率 = {(1-correct[conflict]).mean()*100:.1f}%")
        print(f"  一致样本错误率 = {(1-correct[~conflict]).mean()*100:.1f}%")
        print(f"  冲突捕捉到的错误占全部错误 = {(conflict & ~correct).sum()}/{(~correct).sum()} "
              f"= {(conflict & ~correct).sum()/max((~correct).sum(),1)*100:.1f}%")

    # ---- 降级 ----
    new_colors = colors.copy()
    new_colors[conflict & (colors == "green")] = "yellow"
    new_colors[conflict & (colors == "yellow")] = "red"

    def summarize(cs, name):
        print(f"\n{name}")
        out = {}
        for c in ["green", "yellow", "red"]:
            m = cs == c
            if m.sum():
                out[c] = {"count": int(m.sum()), "ratio": round(float(m.mean()), 4),
                          "accuracy": round(float(correct[m].mean()), 4)}
                print(f"  {c:6s}: {out[c]['count']:4d} ({out[c]['ratio']*100:5.1f}%)  准确率={out[c]['accuracy']:.4f}")
        errs = int((~correct).sum())
        captured = int(((cs == "red") & ~correct).sum())
        out["error_capture"] = round(captured / max(errs, 1), 4)
        print(f"  错误被红灯拦截: {captured}/{errs} = {out['error_capture']*100:.1f}%")
        return out

    before = summarize(colors, "===== 分级：证据校核前 =====")
    after = summarize(new_colors, "===== 分级：证据校核后 =====")

    result = {
        "temperature": round(T, 4),
        "conflict_count": int(conflict.sum()),
        "conflict_error_rate": round(float((1 - correct[conflict]).mean()), 4) if conflict.sum() else None,
        "consistent_error_rate": round(float((1 - correct[~conflict]).mean()), 4) if (~conflict).sum() else None,
        "baseline": before,
        "after_evidence_check": after,
    }
    with open(os.path.join(ROOT, "evidence_check_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    out = te[["case_id", "faultLabel"]].copy()
    out["pred_type"] = pred
    out["pred_time"] = [classes[i] for i in dom_pred["time"]]
    out["pred_freq"] = [classes[i] for i in dom_pred["freq"]]
    out["pred_wave"] = [classes[i] for i in dom_pred["wave"]]
    out["confidence"] = pt_c.max(1).round(4)
    out["entropy"] = entropy(pt_c).round(4)
    out["grade_before"] = colors
    out["grade_after"] = new_colors
    out["evidence_conflict"] = conflict
    out["evidence"] = evidence
    out.to_csv(os.path.join(ROOT, "evidence_graded_test.csv"), index=False, encoding="utf-8-sig")
    print("\n已保存 evidence_check_results.json / evidence_graded_test.csv")


if __name__ == "__main__":
    main()
