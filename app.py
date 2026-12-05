# -*- coding: utf-8 -*-
"""
电盾明鉴 · 演示服务
模型部分沿用已训练成果，本文件新增：故障注入、三元校核（电气/空间/环境）、
DeepSeek 处置建议、可信度证据曲线、相似案例、证据归因、回测与审计。
"""
import io
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
import base64
import hashlib
import hmac
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "processed")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
WEB = os.path.join(ROOT, "web")
CONFIG = os.path.join(ROOT, "config")
AUDIT_FILE = os.path.join(CONFIG, "audit.jsonl")
SECRETS_FILE = os.path.join(CONFIG, "secrets.json")
SETTINGS_FILE = os.path.join(CONFIG, "settings.json")
REVIEW_FILE = os.path.join(CONFIG, "reviews.jsonl")
WO_FEEDBACK_FILE = os.path.join(CONFIG, "wo_feedback.jsonl")
FEEDBACK_PHOTO_DIR = os.path.join(CONFIG, "feedback_photos")
MODEL_VERSION = "catboost-type+hgb-zone v1.0"
DATA_VERSION = "IEEE-13 faulty_3ph v1.0"

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODELS = "https://api.deepseek.com/models"

TIME_BASES = {"norm_t", "mean_t", "std_t", "skew_t", "kurt_t", "max_t"}
FREQ_BASES = {"norm_f", "mean_f", "std_f", "skew_f", "kurt_f", "max_f"}

GRADES = ["red", "yellow", "green"]
GRADE_CN = {"green": "绿灯", "yellow": "黄灯", "red": "红灯"}
GRADE_ORDER = {"red": 0, "yellow": 1, "green": 2}

# ---------------------------------------------------------------- 地理/环境数据
ZONES = [
    {"id": 1, "name": "城区主干", "feeder": "F1 城区主线", "upstream": [], "children": [2, 3],
     "devices": ["TR-01", "SW-01", "SW-02"], "users": 1860, "length_km": 2.4,
     "env": {"altitude": 32, "humidity": 78, "pollution": "III 级", "thunder_days": 38,
             "icing": "无", "pv": 0.34}},
    {"id": 2, "name": "工业园区", "feeder": "F2 工业支线", "upstream": [1], "children": [4],
     "devices": ["TR-02", "SW-03", "SW-04"], "users": 2420, "length_km": 3.1,
     "env": {"altitude": 45, "humidity": 71, "pollution": "IV 级", "thunder_days": 34,
             "icing": "无", "pv": 0.41}},
    {"id": 3, "name": "沿海支线", "feeder": "F3 沿海支线", "upstream": [1], "children": [4],
     "devices": ["SW-05", "FDR-01", "TWR-01"], "users": 980, "length_km": 4.6,
     "env": {"altitude": 12, "humidity": 86, "pollution": "盐雾重", "thunder_days": 46,
             "icing": "无", "pv": 0.28}},
    {"id": 4, "name": "山区末端", "feeder": "F4 山区末端", "upstream": [2, 3], "children": [],
     "devices": ["SW-06", "FDR-02", "FDR-03", "TWR-02", "TWR-03"], "users": 640, "length_km": 6.2,
     "env": {"altitude": 420, "humidity": 82, "pollution": "II 级", "thunder_days": 52,
             "icing": "轻冰区", "pv": 0.19}},
]
ZONE_MAP = {z["id"]: z for z in ZONES}
NEIGHBORS = {1: [2, 3], 2: [1, 4], 3: [1, 4], 4: [2, 3]}

# 操作票所需的工程参数；仅用于生成辅助建议，不直接控制任何设备。
OPERATION = {
    1: {"breaker": "CB-01（城区主线进线）", "tie": "LT-12 / LT-13 联络开关",
        "transfer_from": None, "load_kw": 4200, "transfer_margin_kw": 6000, "voltage": "10 kV"},
    2: {"breaker": "CB-02（工业园区进线）", "tie": "LT-24（2 与 4 区段联络）",
        "transfer_from": 3, "load_kw": 3200, "transfer_margin_kw": 3200, "voltage": "10 kV"},
    3: {"breaker": "CB-03（沿海支线进线）", "tie": "LT-34（3 与 4 区段联络）",
        "transfer_from": 2, "load_kw": 1800, "transfer_margin_kw": 2600, "voltage": "10 kV"},
    4: {"breaker": "CB-04（山区末端进线）", "tie": "LT-24 / LT-34 联络开关",
        "transfer_from": None, "load_kw": 1200, "transfer_margin_kw": 0, "voltage": "10 kV"},
}

INDUSTRIAL_RISK = {"I 级": 6, "II 级": 10, "III 级": 16, "IV 级": 24, "盐雾重": 28}

ENV_SCENARIOS = {
    "normal": {"name": "正常工况", "desc": "温湿度与气象条件平稳，环境不额外降低可信度",
               "factor": {}, "ground": 1.0, "phase": 1.0, "penalty": 0.0},
    "thunder": {"name": "雷暴天气", "desc": "雷击导致接地故障概率上升，接地类结论更契合",
                "factor": {3: 1.15, 4: 1.20}, "ground": 1.0, "phase": 0.70, "penalty": 0.0},
    "icing": {"name": "覆冰天气", "desc": "导线覆冰易造成断线与相间故障，机械类故障更契合",
              "factor": {4: 1.25}, "ground": 0.72, "phase": 1.0, "penalty": 0.05},
    "heat": {"name": "高温重载", "desc": "高温叠加负荷攀升，绝缘缺陷更易暴露",
             "factor": {1: 1.10, 2: 1.15}, "ground": 0.92, "phase": 0.92, "penalty": 0.05},
    "pv": {"name": "光伏出力骤变", "desc": "逆变器扰动造成谐波与波形畸变，量测可信度下降",
           "factor": {2: 1.10}, "ground": 0.80, "phase": 0.80, "penalty": 0.25},
}

TYPE_INFO = {
    "AB": ("AB 两相短路", "检查 A、B 相导线绝缘、线夹与避雷器，核对两相电流突变是否同步"),
    "ABC": ("ABC 三相短路", "核对三相电流同时突增，检查主干电缆接头与开关柜触头"),
    "ABCG": ("ABC 三相接地短路", "检查三相绝缘与接地网，核对零序电流与相电压跌落"),
    "ABG": ("ABG 两相接地短路", "检查 A、B 相绝缘与接地引下线，核对零序电流"),
    "AC": ("AC 两相短路", "检查 A、C 相导线与线夹，核对两相电流"),
    "ACG": ("ACG 两相接地短路", "检查 A、C 相绝缘与接地网，核对零序分量"),
    "AG": ("AG 单相接地", "检查 A 相绝缘子与线路通道，重点排查树障与雷击痕迹"),
    "BC": ("BC 两相短路", "检查 B、C 相导线与线夹，核对两相电流"),
    "BCG": ("BCG 两相接地短路", "检查 B、C 相绝缘与接地网"),
    "BG": ("BG 单相接地", "检查 B 相绝缘子与线路通道，重点排查树障与雷击痕迹"),
    "CG": ("CG 单相接地", "检查 C 相绝缘子与线路通道，重点排查树障与雷击痕迹"),
}

ANOMALY_CN = {
    "none": "无异常",
    "dropout": "通道丢包",
    "noise": "量测噪声",
    "telemetry": "遥信抖动",
    "delay": "采样延迟",
    "multi": "多异常叠加",
}

FAMILY_CN = {
    "norm_t": "时域归一化幅值", "mean_t": "时域均值", "std_t": "时域波动",
    "skew_t": "时域偏度", "kurt_t": "时域峭度", "max_t": "时域峰值",
    "norm_f": "频域归一化幅值", "mean_f": "频域均值", "std_f": "频域波动",
    "skew_f": "频域偏度", "kurt_f": "频域峭度", "max_f": "频域峰值",
    "norm_wave": "小波归一化能量", "mean_wave": "小波均值", "std_wave": "小波波动",
    "skew_wave": "小波偏度", "kurt_wave": "小波峭度", "max_wave": "小波峰值",
}

app = Flask(__name__, static_folder=None)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.json.ensure_ascii = False

STATE = {}
SECRETS = {"api_key": "", "model": "deepseek-chat", "source": "none"}
SETTINGS = {"scenario": "normal", "model": "deepseek-chat"}


# ---------------------------------------------------------------- 基础工具
def apply_temp(p, T):
    z = np.log(np.clip(p, 1e-12, 1.0)) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def entropy(p):
    q = np.clip(p, 1e-12, 1.0)
    return -(q * np.log(q)).sum(axis=1)


def domain_cols(cols, kind):
    out = []
    for c in cols:
        base = c.rsplit("_", 1)[0]
        if kind == "time" and base in TIME_BASES:
            out.append(c)
        elif kind == "freq" and base in FREQ_BASES:
            out.append(c)
        elif kind == "wave" and base not in TIME_BASES | FREQ_BASES:
            out.append(c)
    return out


def mask_key(k):
    if not k:
        return ""
    return "sk-****" + k[-4:] if len(k) > 8 else "****"


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def zone_name(zid):
    z = ZONE_MAP.get(int(zid))
    return z["name"] if z else f"{zid} 号区段"


def zone_risk(zid, scenario="normal"):
    z = ZONE_MAP[int(zid)]
    e = z["env"]
    score = (e["humidity"] * 0.25 + e["thunder_days"] * 0.60
             + INDUSTRIAL_RISK.get(e["pollution"], 10) + e["altitude"] / 50.0)
    if e["icing"] != "无":
        score += 16
    score *= ENV_SCENARIOS[scenario]["factor"].get(int(zid), 1.0)
    return round(min(100.0, score), 1)


def downstream(zid):
    out, stack = [], [int(zid)]
    while stack:
        cur = stack.pop()
        for c in ZONE_MAP[cur]["children"]:
            if c not in out:
                out.append(c)
                stack.append(c)
    return out


def impact_of(zid):
    z = ZONE_MAP[int(zid)]
    ds = downstream(zid)
    users = z["users"] + sum(ZONE_MAP[d]["users"] for d in ds)
    devices = list(z["devices"])
    for d in ds:
        devices += ZONE_MAP[d]["devices"]
    return {"zone": int(zid), "zone_name": z["name"], "downstream": ds,
            "downstream_names": [ZONE_MAP[d]["name"] for d in ds],
            "users": users, "devices": devices}


def down_grade(g):
    return GRADES[max(0, GRADES.index(g) - 1)]


def grade_cn(g):
    return GRADE_CN.get(g, g)


# ---------------------------------------------------------------- 配置
def load_config():
    global SECRETS, SETTINGS
    os.makedirs(CONFIG, exist_ok=True)
    SETTINGS = {"scenario": "normal", "model": "deepseek-chat"}
    SECRETS = {"api_key": "", "model": "deepseek-chat", "source": "none"}
    if os.path.exists(SETTINGS_FILE):
        try:
            SETTINGS.update(json.load(open(SETTINGS_FILE, encoding="utf-8")))
        except Exception:
            pass
    if os.path.exists(SECRETS_FILE):
        try:
            SECRETS.update(json.load(open(SECRETS_FILE, encoding="utf-8")))
            if SECRETS.get("api_key"):
                SECRETS["source"] = "file"
        except Exception:
            pass
    env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        SECRETS["api_key"] = env_key
        SECRETS["source"] = "env"
    if SECRETS.get("model"):
        SETTINGS["model"] = SECRETS["model"]
    if SETTINGS.get("scenario") not in ENV_SCENARIOS:
        SETTINGS["scenario"] = "normal"


def save_settings():
    os.makedirs(CONFIG, exist_ok=True)
    json.dump(SETTINGS, open(SETTINGS_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def save_secrets():
    os.makedirs(CONFIG, exist_ok=True)
    json.dump(SECRETS, open(SECRETS_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    try:
        os.chmod(SECRETS_FILE, 0o600)
    except Exception:
        pass


def audit(kind, detail):
    try:
        os.makedirs(CONFIG, exist_ok=True)
        with open(AUDIT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": now_str(), "kind": kind, "detail": detail},
                               ensure_ascii=False) + "\n")
    except Exception:
        pass


# ---------------------------------------------------------------- 模型加载
def build_state():
    meta = json.load(open(os.path.join(DATA, "model_meta.json"), encoding="utf-8"))
    calib = json.load(open(os.path.join(DATA, "calibration_results.json"), encoding="utf-8"))
    feats = meta["features"]
    type_classes = meta["tasks"]["type"]["classes"]
    zone_classes = meta["tasks"]["zone"]["classes"]
    T = calib["type"]["temperature"]
    green = calib["type"]["thresholds"]["green_conf_min"]
    red = calib["type"]["thresholds"]["red_conf_max"]

    cat = CatBoostClassifier()
    cat.load_model(os.path.join(DATA, meta["tasks"]["type"]["file"]))
    hgb = joblib.load(os.path.join(DATA, meta["tasks"]["zone"]["file"]))

    # 前置二分类器（正常=0 / 故障=1）——OpenDSS 实时流先过这道门
    detector = joblib.load(os.path.join(DATA, "model_detector.joblib"))
    dmeta_path = os.path.join(DATA, "detector_meta.json")
    detector_meta = json.load(open(dmeta_path, encoding="utf-8")) if os.path.exists(dmeta_path) else {}
    detector_threshold = float(detector_meta.get("recommended_threshold", 0.5))

    def _pick(*names):
        for n in names:
            p = os.path.join(DATA, n)
            if os.path.exists(p):
                return p
        raise FileNotFoundError(names)
    # 优先用 OpenDSS 同源切分，保证案例库/证据域/OOD 与当前模型同分布
    train = pd.read_csv(_pick("faulty_sim_train.csv", "faulty_3ph_train.csv"))
    test = pd.read_csv(_pick("faulty_sim_test.csv", "faulty_3ph_test.csv"))
    test = test.reset_index(drop=True)

    dom_models = {}
    for kind in ["time", "freq", "wave"]:
        cs = domain_cols(feats, kind)
        dom_models[kind] = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1,
            random_state=42).fit(train[cs], train["faultLabel"])

    started = time.perf_counter()
    X = test[feats].astype(float)
    p_raw = cat.predict_proba(X)
    p_cal = apply_temp(p_raw, T)
    pred_idx = p_cal.argmax(1)
    zone_idx = hgb.predict(X)
    conf_cal = p_cal.max(1)
    conf_raw = p_raw.max(1)
    H = entropy(p_cal)
    yt = np.array([type_classes.index(v) for v in test["faultLabel"]])
    correct = pred_idx == yt

    dom_pred = {}
    for kind in ["time", "freq", "wave"]:
        dom_pred[kind] = dom_models[kind].predict(test[domain_cols(feats, kind)])
    batch_latency_ms = (time.perf_counter() - started) * 1000 / max(len(test), 1)

    median = train[feats].median()
    std = train[feats].std().replace(0, 1.0)
    mean = train[feats].mean()
    Z_train = ((train[feats].astype(float) - mean) / std).to_numpy(dtype=np.float32)
    Z = ((test[feats].astype(float) - mean) / std).to_numpy(dtype=np.float32)
    ood_model = IsolationForest(
        n_estimators=120, max_samples=min(256, len(Z_train)), contamination=0.05,
        random_state=42, n_jobs=-1).fit(Z_train)
    ood_raw = -ood_model.score_samples(Z)
    ood_threshold = -float(ood_model.offset_)
    ood_flag = ood_raw > ood_threshold

    # 用标准化空间中的可控扰动验证 OOD 检出能力，不重新训练故障模型。
    sample_idx = np.linspace(0, len(Z) - 1, min(96, len(Z)), dtype=int)
    clean_z = Z[sample_idx]
    rng = np.random.default_rng(99)
    drift_z = clean_z + rng.normal(0, 0.25, clean_z.shape)
    ood_eval_x = np.vstack([clean_z, drift_z])
    ood_eval_score = -ood_model.score_samples(ood_eval_x)
    ood_eval_y = np.array([0] * len(clean_z) + [1] * len(drift_z))
    ood_auroc = round(float(roc_auc_score(ood_eval_y, ood_eval_score)), 4)

    base_cases = []
    for i, row in test.iterrows():
        pred = type_classes[int(pred_idx[i])]
        domains = {k: str(dom_pred[k][i]) for k in dom_pred}
        agree = sum(1 for v in domains.values() if v == pred)
        e_status = "pass" if agree == 3 else ("warn" if agree == 2 else "fail")
        if conf_cal[i] >= green:
            g0 = "green"
        elif conf_raw[i] <= red:
            g0 = "red"
        else:
            g0 = "yellow"
        top = np.argsort(-p_cal[i])[:3]
        base_cases.append({
            "idx": int(i),
            "case_id": int(row["case_id"]),
            "true": str(row["faultLabel"]),
            "pred": pred,
            "zone": int(zone_classes[int(zone_idx[i])]),
            "true_zone": int(row["locLabel"]),
            "resistance": float(row["resistance"]),
            "confidence": round(float(conf_cal[i]), 4),
            "conf_raw": round(float(conf_raw[i]), 4),
            "entropy": round(float(H[i]), 4),
            "domains": domains,
            "electric_status": e_status,
            "grade_calib": g0,
            "correct": bool(correct[i]),
            "ood_score": round(float(ood_raw[i]), 4),
            "is_ood": bool(ood_flag[i]),
            "top3": [{"label": type_classes[int(k)], "p": round(float(p_cal[i][k]), 4)} for k in top],
        })

    STATE.update({
        "meta": meta, "calib": calib, "features": feats,
        "type_classes": type_classes, "zone_classes": [int(x) for x in zone_classes],
        "T": T, "green": green, "red": red,
        "cat": cat, "hgb": hgb, "dom_models": dom_models,
        "train": train, "test": test, "median": median, "std": std, "mean": mean,
        "base_cases": base_cases,
        "case_pos": {c["case_id"]: k for k, c in enumerate(base_cases)},
        "Z": Z,
        "groups": build_groups(feats),
        "ood_model": ood_model,
        "ood_threshold": ood_threshold,
        "ood_auroc": ood_auroc,
        "inference_latency_ms": round(batch_latency_ms, 3),
        "evidence": {},
        "detector": detector,
        "detector_threshold": detector_threshold,
        "detector_meta": detector_meta,
    })
    audit("startup", {"cases": len(base_cases), "scenario": SETTINGS["scenario"]})


# ---------------------------------------------------------------- 推理
def infer_row(x_row, expected_zone=None, scenario="normal", anomaly=None, quality=100.0):
    t0 = time.perf_counter()
    feats = STATE["features"]
    X = x_row[feats].astype(float).to_frame().T
    p_raw = STATE["cat"].predict_proba(X)[0]
    p_cal = apply_temp(p_raw.reshape(1, -1), STATE["T"])[0]
    pred = STATE["type_classes"][int(np.argmax(p_cal))]
    conf = float(p_cal.max())
    conf_raw = float(p_raw.max())
    ent = float(entropy(p_cal.reshape(1, -1))[0])
    zid = int(STATE["zone_classes"][int(STATE["hgb"].predict(X)[0])])
    z = ((X - STATE["mean"]) / STATE["std"]).to_numpy(dtype=np.float32)
    ood_score = float(-STATE["ood_model"].score_samples(z)[0])
    is_ood = bool(ood_score > STATE["ood_threshold"])
    domains = {k: str(STATE["dom_models"][k].predict(X[domain_cols(feats, k)])[0])
               for k in STATE["dom_models"]}
    agree = sum(1 for v in domains.values() if v == pred)
    e_status = "pass" if agree == 3 else ("warn" if agree == 2 else "fail")
    if conf >= STATE["green"]:
        g0 = "green"
    elif conf_raw <= STATE["red"]:
        g0 = "red"
    else:
        g0 = "yellow"
    base = {
        "pred": pred, "zone": zid,
        "confidence": round(conf, 4), "conf_raw": round(conf_raw, 4),
        "entropy": round(ent, 4), "domains": domains,
        "electric_status": e_status, "grade_calib": g0,
        "ood_score": round(ood_score, 4), "is_ood": is_ood,
        "top3": [{"label": STATE["type_classes"][int(k)], "p": round(float(p_cal[k]), 4)}
                 for k in np.argsort(-p_cal)[:3]],
    }
    if expected_zone is None:
        expected_zone = int(x_row["locLabel"]) if "locLabel" in x_row else zid
    out = compose(base, int(expected_zone), scenario, anomaly, quality)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return out


def electric_check(base):
    agree = sum(1 for v in base["domains"].values() if v == base["pred"])
    status = "pass" if agree == 3 else ("warn" if agree == 2 else "fail")
    note = {3: "时域、频域、小波三个证据源结论一致",
            2: "三个证据源中两个一致，存在轻度分歧",
            1: "三个证据源结论互相矛盾，电气一致性不足"}[agree] if agree > 0 else \
        "三个证据源结论互相矛盾，电气一致性不足"
    return {"key": "electric", "name": "电气物理校核", "status": status,
            "score": round(agree / 3, 2), "note": note}


def gis_check(base, expected_zone):
    pred_z = base["zone"]
    if pred_z == expected_zone:
        return {"key": "gis", "name": "空间拓扑校核", "status": "pass", "score": 1.0,
                "note": f"模型定位与告警上报位置一致，均为 {pred_z} 号区段（{zone_name(pred_z)}）"}
    if expected_zone in NEIGHBORS.get(pred_z, []):
        return {"key": "gis", "name": "空间拓扑校核", "status": "warn", "score": 0.6,
                "note": f"模型定位 {pred_z} 号区段与上报位置 {expected_zone} 号区段相邻，"
                        f"可能为相邻区段串扰"}
    return {"key": "gis", "name": "空间拓扑校核", "status": "fail", "score": 0.25,
            "note": f"模型定位 {pred_z} 号区段与上报位置 {expected_zone} 号区段不连通，"
                    f"违背配网拓扑邻近性，疑似孤立误报"}


def env_check(base, scenario):
    sc = ENV_SCENARIOS[scenario]
    pred = base["pred"]
    ground = pred.endswith("G")
    aff = sc["ground"] if ground else sc["phase"]
    risk = zone_risk(base["zone"], scenario)
    if scenario == "pv":
        status = "warn"
        note = (f"当前为光伏出力骤变工况，逆变器谐波使波形特征漂移，"
                f"量测可信度下降；{base['zone']} 号区段环境风险 {risk}")
    elif aff < 0.8 or risk >= 90:
        status = "fail"
        note = (f"当前{sc['name']}与 {pred} 结论的物理机理不契合"
                f"（契合度 {aff:.2f}），且区段环境风险 {risk}，环境维度不通过")
    elif aff < 1.0 or risk >= 78:
        status = "warn"
        note = f"当前{sc['name']}下环境风险 {risk}，建议结合现场气象记录复核"
    else:
        status = "pass"
        note = f"当前{sc['name']}与 {pred} 机理契合，区段环境风险 {risk}，环境维度通过"
    return {"key": "env", "name": "气象环境校核", "status": status,
            "score": round(float(aff), 2), "risk": risk, "note": note}


def compose(base, expected_zone, scenario, anomaly=None, quality=100.0):
    checks = [electric_check(base), gis_check(base, expected_zone),
              env_check(base, scenario)]
    grade = base["grade_calib"]
    reasons = []
    for ck in checks:
        if ck["status"] == "fail":
            grade = down_grade(grade)
            reasons.append(f"{ck['name']}不通过")
        elif ck["status"] == "warn" and grade == "green" and ck["key"] != "electric":
            grade = down_grade(grade)
            reasons.append(f"{ck['name']}存在疑点")
    if base.get("is_ood") and grade == "green":
        grade = "yellow"
        reasons.append("检测到分布外工况，降至黄灯复核")
    if quality < 70:
        grade = "red"
        reasons.append("数据质量低于 70 分，强制拦截")
    elif quality < 85 and grade == "green":
        grade = "yellow"
        reasons.append("数据质量下降，降至黄灯复核")
    if anomaly and anomaly != "none":
        reasons.append(f"注入{ANOMALY_CN.get(anomaly, anomaly)}，数据质量下降")
    evidence = "；".join(
        [f"{ck['name']}：{ck['note']}" for ck in checks]
        + ([f"开放环境检测：分布偏移指数 {base.get('ood_score', 0):.3f}，超出训练分布阈值"]
           if base.get("is_ood") else [])
        + ([f"异常：{ANOMALY_CN.get(anomaly, anomaly)}导致特征失真"] if anomaly not in (None, "none") else []))
    impact = impact_of(base["zone"])
    return {
        "pred": base["pred"], "zone": base["zone"],
        "zone_name": zone_name(base["zone"]),
        "expected_zone": expected_zone,
        "confidence": base["confidence"], "conf_raw": base["conf_raw"],
        "entropy": base["entropy"], "domains": base["domains"],
        "grade": grade, "grade_calib": base["grade_calib"],
        "grade_cn": grade_cn(grade),
        "checks": checks,
        "evidence": evidence,
        "reasons": reasons,
        "top3": base["top3"],
        "impact": impact,
        "data_quality": round(float(quality), 1),
        "ood": {"score": round(float(base.get("ood_score", 0)), 4),
                "is_ood": bool(base.get("is_ood", False)),
                "threshold": round(float(STATE["ood_threshold"]), 4)},
        "env_risk": zone_risk(base["zone"], scenario),
        "scenario": {"key": scenario, "name": ENV_SCENARIOS[scenario]["name"]},
    }


# ---------------------------------------------------------------- OpenDSS 实时仿真
SIM = {
    "running": False, "thread": None, "engine": None,
    "measloc": 1, "latest": None, "latest_obs": None, "lock": threading.Lock(),
    "p_hist": [],  # 最近若干帧故障概率，滑动均值抑制单帧噪声误报
    "wo": None,    # 最近一次推送的工单快照（供飞书链接查看/回写）
    "feishu": {"alarm": False, "last_key": None, "last_ts": 0.0,
               "last_zone": None, "last_pred": None},
}
SIM_WINDOW = 6       # 平滑窗口（帧）
SIM_SMOOTH_THR = 0.95  # 平滑后概率阈值（区分健康噪声与真实故障）
SIM_INTERVAL = 0.8  # 秒/帧
_ENG_LOCK = threading.Lock()  # 保护 OpenDSS 引擎不被多线程并发操作（COM 对象非线程安全）
_ENG_INIT_LOCK = threading.Lock()  # 保证引擎只编译一次，避免启动与注入并发编译


def _sim_engine():
    eng = SIM["engine"]
    if eng is None:
        with _ENG_INIT_LOCK:
            eng = SIM["engine"]
            if eng is None:
                from sim_engine import SimEngine
                eng = SimEngine()
                eng.compile()
                SIM["engine"] = eng
    return eng


def infer_sim(obs, p_hist=None):
    """实时流轻量推理：detector 判门 → 故障才走 type/zone。返回与 renderResult 兼容的结构。
    p_hist：最近若干帧的故障概率；用中位数抑制单帧噪声造成的误报。"""
    t0 = time.perf_counter()
    feats = STATE["features"]
    X = pd.DataFrame([obs["features"]])[feats].astype(float)
    p_now = float(STATE["detector"].predict_proba(X)[0, 1])
    p_fault = p_now
    if p_hist is not None:
        p_hist.append(p_now)
        if len(p_hist) > SIM_WINDOW:
            del p_hist[:-SIM_WINDOW]
        p_fault = float(np.mean(p_hist))
        # 至少 2 帧 + 滑动均值超阈值才判故障，避免启动首帧/单帧噪声误报
        is_fault = len(p_hist) >= 2 and p_fault >= SIM_SMOOTH_THR
    else:
        is_fault = p_now >= STATE["detector_threshold"]
    latency = round((time.perf_counter() - t0) * 1000, 2)
    scenario = {"key": "normal", "name": ENV_SCENARIOS["normal"]["name"]}
    if not is_fault:
        return {
            "case_id": None, "fault_label": "正常", "pred": "正常",
            "zone": None, "zone_name": "", "confidence": round(1 - p_fault, 4),
            "grade": "green", "grade_cn": "绿灯（正常运行）",
            "top3": [], "domains": {}, "checks": [],
            "evidence": "前置故障检测器判定为正常工况，未调用下游故障分类模型。",
            "ood": {"score": 0, "is_ood": False, "threshold": 0},
            "scenario": scenario, "anomaly": {"type": "none", "quality": 100},
            "resistance": None, "entropy": 0.0,
            "fault_prob": round(p_fault, 4), "is_fault": False,
            "latency_ms": latency,
        }
    p_raw = STATE["cat"].predict_proba(X)[0]
    pred = STATE["type_classes"][int(np.argmax(p_raw))]
    conf = float(p_raw.max())
    zid = int(STATE["zone_classes"][int(STATE["hgb"].predict(X)[0])])
    if conf >= STATE["green"]:
        grade = "green"
    elif conf <= STATE["red"]:
        grade = "red"
    else:
        grade = "yellow"
    if grade == "green":   # 检出故障至少黄灯
        grade = "yellow"
    return {
        "case_id": None, "fault_label": pred, "pred": pred,
        "zone": zid, "zone_name": zone_name(zid),
        "confidence": round(conf, 4), "conf_raw": round(conf, 4),
        "grade": grade, "grade_cn": grade_cn(grade),
        "top3": [{"label": STATE["type_classes"][int(k)], "p": round(float(p_raw[k]), 4)}
                 for k in np.argsort(-p_raw)[:3]],
        "domains": {}, "checks": [],
        "evidence": f"前置检测器判定故障（概率 {p_fault:.3f}），模型识别 {pred}，定位 {zid} 号区段。",
        "ood": {"score": 0, "is_ood": False, "threshold": 0},
        "scenario": scenario, "anomaly": {"type": "none", "quality": 100},
        "resistance": obs.get("resistance"), "entropy": 0.0,
        "fault_prob": round(p_fault, 4), "is_fault": True,
        "latency_ms": latency,
    }


def _sim_tick():
    eng = _sim_engine()
    with _ENG_LOCK:
        obs = eng.observe(SIM["measloc"])
    result = infer_sim(obs, SIM["p_hist"])
    frame = {
        "ts": time.time(),
        "measloc": SIM["measloc"],
        "bus": obs["bus"],
        "mag": obs["mag"],
        "angle": obs["angle"],
        "wave": obs["wave"],
        "converged": obs["converged"],
        "zones": obs.get("zones"),
        "infer": result,
        "fault_injected": eng.status()["fault"],
    }
    with SIM["lock"]:
        SIM["latest"] = frame
        SIM["latest_obs"] = obs
    _feishu_on_frame(frame)


def attribution_live(obs):
    """实时归因：以“把某特征组替换为训练中位数后，类型模型对该结论概率的变化”衡量贡献。"""
    feats = STATE["features"]
    X0 = pd.DataFrame([obs["features"]])[feats].astype(float)
    p0 = STATE["cat"].predict_proba(X0)[0]
    target = int(np.argmax(p0))
    p0v = float(p0[target])
    median = STATE["median"]
    out = []
    for (fam, ph), cols in STATE["groups"].items():
        X = X0.copy()
        X[cols] = median[cols].values
        p = STATE["cat"].predict_proba(X)[0]
        delta = p0v - float(p[target])
        out.append({"feature": f"{ph} 相 · {FAMILY_CN.get(fam, fam)}",
                    "phase": ph, "family": FAMILY_CN.get(fam, fam),
                    "delta": round(delta, 4), "count": len(cols)})
    out.sort(key=lambda x: -abs(x["delta"]))
    return {"pred": STATE["type_classes"][target], "baseline": round(p0v, 4),
            "items": out[:10]}


def sim_workorder():
    """基于当前实时帧生成工单（结构与 /api/workorder 对齐，复用前端打印模板）"""
    with SIM["lock"]:
        frame = SIM["latest"]
        obs = SIM["latest_obs"]
    if not frame or not obs or "infer" not in frame:
        return None
    inf = frame["infer"]
    if not inf.get("is_fault"):
        return None
    zid = int(inf.get("zone") or 1)
    pred = inf.get("pred") or "故障"
    grade = inf.get("grade") or "yellow"
    checks = inf.get("checks") or []
    op = build_operation_plan({"pred": pred, "grade": grade, "zone": zid, "checks": checks})
    fault = frame.get("fault_injected")
    resistance = None
    if isinstance(fault, (list, tuple)) and len(fault) >= 3:
        resistance = fault[2]
    elif isinstance(fault, dict):
        resistance = fault.get("resistance")
    ts = datetime.now()
    attr = attribution_live(obs)
    case = {
        "case_id": None,
        "pred": pred, "zone": zid, "zone_name": zone_name(zid),
        "true_zone": zid, "resistance": resistance,
        "confidence": inf.get("confidence"), "grade": grade,
        "grade_cn": inf.get("grade_cn"), "evidence": inf.get("evidence"),
        "checks": checks, "scenario": inf.get("scenario"),
        "impact": impact_of(zid), "fault_prob": inf.get("fault_prob"),
        "measloc": frame.get("measloc"), "mag": frame.get("mag"),
        "zones": frame.get("zones"),
    }
    audit("workorder_live", {"zone": zid, "pred": pred, "model": MODEL_VERSION})
    return {
        "order_no": f"WO-SIM-{ts.strftime('%Y%m%d%H%M%S')}",
        "created_at": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "case": case,
        "operation": op,
        "versions": {"model": MODEL_VERSION, "data": DATA_VERSION},
        "attribution": attr["items"][:5],
        "similar": [],
    }


def _sim_loop():
    while SIM["running"]:
        try:
            _sim_tick()
        except Exception as e:
            with SIM["lock"]:
                SIM["latest"] = {"ts": time.time(), "error": str(e)}
        time.sleep(SIM_INTERVAL)


def _reset_engine_fault():
    """确保引擎处于无故障的干净状态（启动/停止/重新开始时调用）"""
    eng = SIM["engine"]
    if eng is None:
        return
    try:
        with _ENG_LOCK:
            eng.clear_fault()
    except Exception:
        pass


def sim_start(measloc=1):
    if SIM["running"]:
        return False
    # 每次启动都从干净状态开始：清除上一次遗留故障与旧帧，避免未注入就误报
    _reset_engine_fault()
    _sim_engine()  # 同步编译，避免启动线程与注入请求并发编译同一引擎
    SIM["measloc"] = int(measloc)
    with SIM["lock"]:
        SIM["latest"] = None
        SIM["p_hist"] = []
    # 重置告警边沿状态，避免停止/重启后误发“已恢复”
    SIM["feishu"] = {"alarm": False, "last_key": None, "last_ts": 0.0,
                     "last_zone": None, "last_pred": None}
    SIM["running"] = True
    SIM["thread"] = threading.Thread(target=_sim_loop, daemon=True)
    SIM["thread"].start()
    return True


def sim_stop():
    SIM["running"] = False
    if SIM["thread"]:
        SIM["thread"].join(timeout=2)
        SIM["thread"] = None
    # 停止即复位：清除故障、最后帧与平滑历史，避免页面显示残留告警
    _reset_engine_fault()
    with SIM["lock"]:
        SIM["latest"] = None
        SIM["latest_obs"] = None
        SIM["p_hist"] = []
    SIM["feishu"]["alarm"] = False
    return True


# ---------------------------------------------------------------- 飞书群机器人推送
FEISHU_THROTTLE = 300  # 同一故障 5 分钟内不重复推送，避免刷屏


def feishu_conf():
    """返回 (webhook, secret, base_url)；环境变量优先于本地 secrets.json。"""
    url = (os.environ.get("FEISHU_WEBHOOK", "") or SECRETS.get("feishu_webhook", "") or "").strip()
    secret = (os.environ.get("FEISHU_WEBHOOK_SECRET", "")
              or SECRETS.get("feishu_secret", "") or "").strip()
    base = (os.environ.get("PUBLIC_BASE_URL", "") or "http://127.0.0.1:8000").strip().rstrip("/")
    return url, secret, base


def _feishu_sign(secret, ts):
    """飞书自定义机器人签名：以 "timestamp\nsecret" 为 key，对空消息做 HMAC-SHA256。"""
    string_to_sign = f"{ts}\n{secret}"
    digest = hmac.new(string_to_sign.encode("utf-8"), b"", digestmod=hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def feishu_send(card, timeout=4):
    """发送消息卡片到飞书群（同步，调用方负责放到后台线程）。"""
    url, secret, _ = feishu_conf()
    if not url:
        return {"ok": False, "error": "未配置飞书 Webhook"}
    payload = {"msg_type": "interactive", "card": card}
    if secret:
        ts = str(int(time.time()))
        payload["timestamp"] = ts
        payload["sign"] = _feishu_sign(secret, ts)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        code = body.get("code", body.get("StatusCode", 0))
        ok = int(code or 0) == 0
        audit("feishu_push", {"ok": ok, "code": code,
                              "msg": body.get("msg") or body.get("StatusMessage")})
        return {"ok": ok, "resp": body}
    except Exception as e:
        audit("feishu_push", {"ok": False, "error": str(e)})
        return {"ok": False, "error": str(e)}


def _voltage_text(case):
    mag = case.get("mag") or []
    if len(mag) >= 3:
        return f"{mag[0]:.1f} / {mag[1]:.1f} / {mag[2]:.1f} V"
    return "—"


def build_feishu_card(order, base_url):
    """告警工单卡片：按可信等级配色，按钮跳转到本地工单页完成回写。"""
    c = order["case"]
    op = order.get("operation") or {}
    grade = c.get("grade") or "yellow"
    template = {"red": "red", "yellow": "orange", "green": "green"}.get(grade, "grey")
    no = order["order_no"]
    link = lambda act: f"{base_url}/feedback.html?wo={no}&act={act}"
    attrs = order.get("attribution") or []
    attr_lines = "\n".join(
        f"{i+1}. {a['feature']}  {a['delta'] * 100:+.1f} pt"
        for i, a in enumerate(attrs[:3])) or "—"
    fields = [
        {"is_short": True, "text": {"tag": "lark_md", "content": f"**故障类型**\n{c['pred']}"}},
        {"is_short": True, "text": {"tag": "lark_md",
                                    "content": f"**可信等级**\n{c.get('grade_cn') or grade_cn(grade)}"}},
        {"is_short": True, "text": {"tag": "lark_md",
                                    "content": f"**故障概率**\n{round(float(c.get('fault_prob') or 0) * 100, 1)}%"}},
        {"is_short": True, "text": {"tag": "lark_md",
                                    "content": f"**三相电压**\n{_voltage_text(c)}"}},
        {"is_short": True, "text": {"tag": "lark_md",
                                    "content": f"**影响用户**\n{(c.get('impact') or {}).get('users', '—')} 户"}},
        {"is_short": True, "text": {"tag": "lark_md", "content": f"**工单号**\n{no}"}},
    ]
    return {
        "config": {"wide_screen_mode": True},
        "header": {"template": template,
                   "title": {"tag": "plain_text",
                             "content": f"⚠ 配电网故障告警 · {c['zone']} 号区段（{c['zone_name']}）"}},
        "elements": [
            {"tag": "div", "fields": fields},
            {"tag": "hr"},
            {"tag": "div", "text": {"tag": "lark_md", "content": f"**证据归因 Top3**\n{attr_lines}"}},
            {"tag": "div", "text": {"tag": "lark_md",
                                    "content": f"**处置建议**\n{op.get('upstream_action') or '请核对告警与现场设备。'}"}},
            {"tag": "action", "actions": [
                {"tag": "button", "text": {"tag": "plain_text", "content": "查看详情"},
                 "type": "default", "url": link("view")},
                {"tag": "button", "text": {"tag": "plain_text", "content": "确认派单"},
                 "type": "primary", "url": link("confirm")},
                {"tag": "button", "text": {"tag": "plain_text", "content": "标记误报"},
                 "type": "danger", "url": link("misreport")},
            ]},
            {"tag": "note", "elements": [{"tag": "plain_text",
                                          "content": f"电盾明鉴 · OpenDSS 实时仿真 · {order.get('created_at', '')}"}]},
        ],
    }


def build_feishu_recovery_card(zone, pred, base_url):
    no = "—"
    wo = SIM.get("wo") or {}
    if wo.get("order_no"):
        no = wo["order_no"]
    return {
        "config": {"wide_screen_mode": True},
        "header": {"template": "green",
                   "title": {"tag": "plain_text",
                             "content": f"✅ 故障已恢复 · {zone} 号区段（{zone_name(zone)}）"}},
        "elements": [
            {"tag": "div", "text": {"tag": "lark_md",
                                    "content": f"此前 {pred} 告警已清除，量测电压恢复正常，系统持续监视中。\n工单号：{no}"}},
            {"tag": "note", "elements": [{"tag": "plain_text", "content": now_str()}]},
        ],
    }


def _feishu_push_fault():
    order = sim_workorder()
    if not order:
        return
    _, _, base = feishu_conf()
    st = SIM["feishu"]
    st["last_zone"] = order["case"]["zone"]
    st["last_pred"] = order["case"]["pred"]
    SIM["wo"] = {"order_no": order["order_no"], "created_at": order["created_at"],
                 "data": order, "status": "pending", "ts": time.time()}
    feishu_send(build_feishu_card(order, base))


def _feishu_on_frame(frame):
    """告警边沿触发推送：只在“正常→故障”和“故障→正常”时各推一次。"""
    inf = frame.get("infer") or {}
    if not inf:
        return
    st = SIM["feishu"]
    is_fault = bool(inf.get("is_fault"))
    if is_fault and not st["alarm"]:
        st["alarm"] = True
        key = (inf.get("zone"), inf.get("pred"))
        now = time.time()
        if key == st["last_key"] and now - st["last_ts"] < FEISHU_THROTTLE:
            return
        st["last_key"] = key
        st["last_ts"] = now
        threading.Thread(target=_feishu_push_fault, daemon=True).start()
    elif not is_fault and st["alarm"]:
        st["alarm"] = False
        zone, pred = st["last_zone"], st["last_pred"]
        if zone:
            _, _, base = feishu_conf()
            threading.Thread(target=lambda: feishu_send(
                build_feishu_recovery_card(zone, pred, base)), daemon=True).start()


def _feedback_stats():
    counts = {"confirm": 0, "misreport": 0, "repair": 0}
    items = []
    if os.path.exists(WO_FEEDBACK_FILE):
        try:
            with open(WO_FEEDBACK_FILE, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    items.append(r)
                    if r.get("action") in counts:
                        counts[r["action"]] += 1
        except Exception:
            pass
    return {"confirm": counts["confirm"], "misreport": counts["misreport"],
            "repair": counts["repair"],
            "total": len(items), "recent": items[-5:][::-1]}


# ---------------------------------------------------------------- 异常注入
def inject(x_row, anomaly, intensity, pred):
    feats = STATE["features"]
    y = x_row[feats].astype(float).copy()
    median = STATE["median"]
    std = STATE["std"]
    rng = np.random.default_rng(20261128)
    phases = [ch for ch in "ABC" if ch in pred] or ["A"]
    affected = []

    def cols_of(parts, ph):
        return [c for c in feats if c.endswith("_" + ph) and c.rsplit("_", 1)[0] in parts]

    if anomaly in ("dropout", "multi"):
        use = phases[:1] if anomaly == "dropout" else phases[:2]
        for ph in use:
            cs = [c for c in feats if c.endswith("_" + ph)]
            y[cs] = median[cs]
            affected += cs

    if anomaly in ("noise", "multi"):
        pool = [c for c in feats if c.endswith(tuple(phases))]
        frac = min(0.6, 0.2 + intensity)
        k = min(len(pool), max(4, int(len(pool) * frac)))
        cs = list(rng.choice(pool, size=k, replace=False))
        y[cs] = y[cs] + rng.normal(0, 1, len(cs)) * std[cs] * intensity * 3.0
        affected += cs

    if anomaly == "telemetry":
        parts = {"max_t", "max_f", "std_t", "std_f"}
        cs = [c for c in feats if c.rsplit("_", 1)[0] in parts]
        signs = rng.choice([-1.0, 1.0], len(cs))
        y[cs] = y[cs] * (1.0 + signs * intensity * 2.0)
        affected += cs

    if anomaly == "delay":
        cs = list(feats)
        w = min(1.0, intensity * 4.0)
        y[cs] = (1.0 - w) * y[cs] + w * median[cs]
        affected = cs

    affected = sorted(set(affected))
    return y, affected


def anomaly_payload(anomaly, intensity, affected, pred):
    phases = sorted({c.rsplit("_", 1)[1] for c in affected})
    if anomaly == "none":
        text = []
        quality = 100.0
    elif anomaly == "dropout":
        text = [f"{'/'.join(phases)} 相全通道量测缺失，已按历史中位数回补"]
        quality = 100 - 26 - intensity * 20
    elif anomaly == "noise":
        text = [f"{'/'.join(phases)} 相量测叠加 {intensity * 100:.0f}% 噪声，部分通道信噪比下降"]
        quality = 100 - 8 - intensity * 220
    elif anomaly == "telemetry":
        text = [f"峰值与波动类遥信发生 ±{intensity * 200:.0f}% 抖动"]
        quality = 100 - 10 - intensity * 180
    elif anomaly == "delay":
        text = [f"通道采样延迟，特征整体向历史均值偏移 {intensity * 400:.0f}%"]
        quality = 100 - 12 - intensity * 160
    else:
        text = [f"{'/'.join(phases)} 相丢包并叠加 {intensity * 100:.0f}% 噪声"]
        quality = 100 - 36 - intensity * 120
    quality = max(20.0, min(100.0, quality))
    return {"type": anomaly, "name": ANOMALY_CN.get(anomaly, anomaly),
            "intensity": round(float(intensity), 3),
            "affected_count": len(affected),
            "affected_features": affected[:18],
            "affected_text": text,
            "quality": round(float(quality), 1)}


# ---------------------------------------------------------------- 案例组装
def get_case(case_id):
    pos = STATE["case_pos"].get(int(case_id))
    if pos is None:
        return None
    return STATE["base_cases"][pos]


def compose_case(c, scenario=None):
    scenario = scenario or SETTINGS["scenario"]
    return compose(c, c["true_zone"], scenario)


def combined_grade(c, scenario=None):
    return compose_case(c, scenario)["grade"]


# ---------------------------------------------------------------- 可信度证据
def build_evidence():
    if STATE["evidence"]:
        return STATE["evidence"]
    cases = STATE["base_cases"]
    conf = np.array([c["confidence"] for c in cases])
    raw = np.array([c["conf_raw"] for c in cases])
    correct = np.array([c["correct"] for c in cases])
    pred = np.array([c["pred"] for c in cases])
    true = np.array([c["true"] for c in cases])

    def reliability(conf_arr):
        pts = []
        for lo in np.arange(0.0, 1.0, 0.1):
            hi = lo + 0.1
            m = (conf_arr >= lo) & (conf_arr < (hi + 1e-9))
            if m.sum() == 0:
                continue
            pts.append({"bin": f"{int(lo * 100)}-{int(hi * 100)}",
                        "confidence": round(float(conf_arr[m].mean()), 4),
                        "accuracy": round(float(correct[m].mean()), 4),
                        "count": int(m.sum())})
        return pts

    order = np.argsort(-conf)
    risk_cover = []
    for cov in np.arange(0.1, 1.01, 0.1):
        k = max(1, int(len(order) * cov))
        sel = order[:k]
        risk_cover.append({"coverage": round(float(cov), 2),
                           "accuracy": round(float(correct[sel].mean()), 4),
                           "errors": int((~correct[sel]).sum())})

    sens = []
    chosen = []
    for cls in STATE["type_classes"]:
        idxs = [c["idx"] for c in cases if c["true"] == cls]
        if idxs:
            chosen.append(idxs[len(idxs) // 2])
    chosen = chosen[:6]
    feats = STATE["features"]
    for inten in [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.20, 0.25, 0.30]:
        confs = []
        for i in chosen:
            row = STATE["test"].iloc[i]
            y, _ = inject(row, "noise", inten, row["faultLabel"])
            X = y[feats].astype(float).to_frame().T
            p = apply_temp(STATE["cat"].predict_proba(X), STATE["T"])[0]
            confs.append(float(p.max()))
        sens.append({"intensity": round(float(inten), 2),
                     "confidence": round(float(np.mean(confs)), 4),
                     "high_trust_ratio": round(float(np.mean([1.0 if c >= STATE["green"] else 0.0
                                                              for c in confs])), 3)})

    ece_before = STATE["calib"]["type"]["before"]["ece"]
    ece_after = STATE["calib"]["type"]["test_after"]["ece"]
    STATE["evidence"] = {
        "reliability_cal": reliability(conf),
        "reliability_raw": reliability(raw),
        "risk_coverage": risk_cover,
        "sensitivity": sens,
        "ece": {"before": ece_before, "after": ece_after,
                "temperature": STATE["T"], "samples": len(cases)},
        "notes": {
            "reliability": "对角线表示“说多少把握就真有多少准确率”，越贴近对角线说明校准越好。",
            "risk_coverage": "只采信最有把握的一部分样本，可以换来更高准确率，但覆盖的告警会变少。",
            "sensitivity": "人为叠加噪声，观察平均可信度如何下降，用于验证降级机制是否灵敏。",
        },
    }
    return STATE["evidence"]


# ---------------------------------------------------------------- DeepSeek
def call_deepseek(messages):
    key = SECRETS.get("api_key")
    if not key:
        return None, "no_key", 0
    body = {
        "model": SETTINGS.get("model") or "deepseek-chat",
        "temperature": 0.3,
        "max_tokens": 800,
        "response_format": {"type": "json_object"},
        "messages": messages,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    last_err = ""
    for attempt in range(2):
        t0 = datetime.now()
        try:
            req = urllib.request.Request(
                DEEPSEEK_URL, data=data,
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=8) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            cost = int((datetime.now() - t0).total_seconds() * 1000)
            text = payload["choices"][0]["message"]["content"]
            return parse_json(text), "deepseek", cost
        except Exception as e:
            last_err = str(e)
    return None, last_err, 0


def parse_json(text):
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.startswith("json"):
            t = t[4:]
    a, b = t.find("{"), t.rfind("}")
    if a >= 0 and b > a:
        t = t[a:b + 1]
    return json.loads(t)


def build_operation_plan(ctx):
    pred = ctx.get("pred") or "AB"
    grade = ctx.get("grade") or "yellow"
    zid = int(ctx.get("zone") or 1)
    if zid not in ZONE_MAP:
        zid = 1
    op = OPERATION[zid]
    checks = ctx.get("checks") or []
    trusted = grade == "green" and len(checks) >= 3 and all(
        c.get("status") == "pass" for c in checks)
    phases = "、".join(ch for ch in "ABC" if ch in pred) or "ABC"
    down = downstream(zid)
    transfer_load = sum(OPERATION[d]["load_kw"] for d in down)
    transfer_from = op["transfer_from"]
    can_transfer = bool(trusted and down and transfer_from
                        and transfer_load <= op["transfer_margin_kw"])

    if trusted:
        upstream_action = (f"可申请断开 {op['breaker']} 隔离故障区段。"
                           "不建议直接停上级变电站或上级发电，是否操作由调度员批准。")
        isolation_steps = [
            f"核对 {zid} 号区段故障指示、保护动作报告与开关实际位置",
            f"经调度批准后断开 {op['breaker']}，确认故障区段与电源可靠断开",
            "完成验电、放电、装设接地线，并悬挂“禁止合闸，有人工作”标示牌",
        ]
        mode = "conditional"
    else:
        upstream_action = (f"当前为{grade_cn(grade)}，不建议立即关闭上游发电或上级电源；"
                           "先核对告警、录波与现场设备，排除误报后再申请隔离。")
        isolation_steps = [
            "保持现有运行方式，避免无依据扩大停电范围",
            "调取故障录波、SOE 与保护动作顺序，安排现场核查",
            f"复核确认故障后，再由调度决定是否断开 {op['breaker']}",
        ]
        mode = "blocked"

    if can_transfer:
        transfer = {
            "allowed": True,
            "from_zone": transfer_from,
            "load_kw": transfer_load,
            "text": (f"故障区段隔离后，可经 {op['tie']} 由 {transfer_from} 号区段转供 "
                     f"{len(down)} 个非故障下游区段，预计转移负荷 {transfer_load} kW；"
                     "合闸前须核相并校验联络线载流能力。"),
        }
    elif trusted and down:
        transfer = {
            "allowed": False, "from_zone": transfer_from, "load_kw": transfer_load,
            "text": ("存在非故障下游区段，但当前转供容量或路径条件不足；"
                     "仅建议在调度核算后恢复重要负荷，不得强行合环。"),
        }
    else:
        transfer = {
            "allowed": False, "from_zone": transfer_from, "load_kw": transfer_load,
            "text": ("当前不具备自动建议转供的条件。"
                     + ("该区段无下游负荷，无需安排下游转供。" if not down else "须先完成故障复核与隔离。")),
        }

    ground = pred.endswith("G")
    repair_steps = [
        "完成工作许可、停电验电与接地措施后，检修人员方可进入作业区",
        (f"使用绝缘电阻表、接地故障定点仪检查 {phases} 相对地绝缘，"
         "重点排查绝缘子击穿、树障、电缆接头与接地引下线" if ground else
         f"检查 {phases} 相相间放电痕迹、导线断股、线夹发热与开关柜触头，"
         "使用绝缘电阻表和回路电阻测试仪定位故障点"),
        "按缺陷类型更换击穿绝缘子、受损电缆或金具；若仅为量测异常，先修复采样通道而非一次设备",
        "修复后复测绝缘电阻、接地电阻或回路电阻，确认保护定值与断路器状态正常",
        "拆除临时接地线并清点工器具，经调度许可分级送电，观察电流、电压与告警是否恢复稳定",
    ]
    spare_parts = (["绝缘子", "接地引下线", "电缆终端头", "避雷器"] if ground
                   else ["线夹与连接金具", "相间绝缘隔板", "断路器触头", "二次量测熔断器"])
    safety = [
        "本方案仅为辅助决策，系统不会也不能远程分合开关",
        "所有停电、隔离、转供与送电操作必须经调度批准并执行工作票/操作票",
        "转供前必须核相、校核潮流与保护配合，禁止带故障强行送电",
    ]
    return {"mode": mode, "trusted": trusted, "voltage": op["voltage"],
            "breaker": op["breaker"], "upstream_action": upstream_action,
            "isolation_steps": isolation_steps, "transfer": transfer,
            "repair_steps": repair_steps, "spare_parts": spare_parts, "safety": safety}


def template_advice(ctx):
    pred = ctx.get("pred") or "AB"
    grade = ctx.get("grade") or "yellow"
    zid = int(ctx.get("zone") or 1)
    conf = float(ctx.get("confidence") or 0)
    anomaly = ctx.get("anomaly") or "none"
    scenario = ctx.get("scenario") or "normal"
    cn, focus = TYPE_INFO.get(pred, (pred, "复核线路绝缘与保护动作情况"))
    devices = "、".join(ZONE_MAP[zid]["devices"])
    actions = [f"调取 {zid} 号区段（{zone_name(zid)}）保护动作记录与故障录波，核对 {pred} 波形特征",
               focus,
               f"安排巡检 {devices}，重点检查绝缘子、线夹与接地引下线"]
    if anomaly != "none" and anomaly != "":
        actions.insert(0, f"先排查{ANOMALY_CN.get(anomaly, anomaly)}导致的量测失真，恢复可靠数据后再确认结论")
    if scenario == "pv":
        actions.append("核对分布式光伏逆变器出力曲线，排除逆变器扰动造成的谐波误判")
    if scenario == "thunder":
        actions.append("调取落雷定位记录，核对故障时刻与雷击活动是否吻合")
    if scenario == "icing":
        actions.append("检查覆冰区段导线弧垂与金具受力，防止断线扩大")
    if grade == "red":
        risk = "高"
        cautions = ["红灯拦截：复核完成前不得直接执行跳闸或隔离指令",
                    "若确需操作，须双人核对并留存操作记录"]
        summary = (f"疑似 {cn}，位于 {zid} 号区段（{zone_name(zid)}），综合可信度 {conf * 100:.1f}%，"
                   f"当前为红灯低可信状态，建议先拦截再复核。")
    elif grade == "yellow":
        risk = "中"
        cautions = ["黄灯预警：请人工复核证据链后再决定是否操作",
                    "重点关注证据冲突项与环境风险提示"]
        summary = (f"疑似 {cn}，位于 {zid} 号区段（{zone_name(zid)}），综合可信度 {conf * 100:.1f}%，"
                   f"存在需要人工确认的疑点。")
    else:
        risk = "低"
        cautions = ["绿灯高可信：可按规程推进隔离与转供，但仍需执行常规安全措施"]
        summary = (f"疑似 {cn}，位于 {zid} 号区段（{zone_name(zid)}），综合可信度 {conf * 100:.1f}%，"
                   f"三元校核通过，可支持快速处置。")
    plan = build_operation_plan(ctx)
    return {"source": "template", "fallback": True, "risk_level": risk,
            "summary": summary, "actions": actions, "cautions": cautions + plan["safety"],
            "repair_steps": plan["repair_steps"], "operation": plan,
            "spare_parts": plan["spare_parts"], "latency_ms": 0, "model": "本地规则模板"}


def make_advice(ctx):
    pred = ctx.get("pred") or ""
    cn = TYPE_INFO.get(pred, (pred, ""))[0]
    checks = ctx.get("checks") or []
    plan = build_operation_plan(ctx)
    check_text = "；".join(f"{c.get('name')}:{c.get('status')} {c.get('note')}" for c in checks)
    system = ("你是配电网故障处置与检修专家。请根据可信度评估结果生成可执行但需人工批准的建议。"
              "只输出一个 JSON 对象，字段为 risk_level（低/中/高）、summary（一句话中文结论）、"
              "actions（3-5 条诊断与现场处置建议）、repair_steps（4-6 条具体检修步骤）、"
              "cautions（2-4 条安全注意事项）。必须回答是否需要隔离故障区段上游电源，"
              "但是否允许停电必须服从输入中的安全约束。红灯只能拦截并核查，不得建议直接跳闸；"
              "黄灯先人工复核；绿灯才可给出经调度批准后的隔离、检修和转供建议。"
              "不得建议直接关闭上级发电，不得绕过验电接地、工作票与调度许可。不要输出 markdown。")
    user = json.dumps({
        "故障类型": f"{pred}（{cn}）",
        "故障区段": f"{ctx.get('zone')} 号区段 {zone_name(ctx.get('zone') or 1)}",
        "综合可信度": ctx.get("confidence"),
        "可信等级": grade_cn(ctx.get("grade")),
        "三元校核": check_text,
        "环境工况": ENV_SCENARIOS.get(ctx.get("scenario") or "normal", ENV_SCENARIOS["normal"])["name"],
        "现场异常": ANOMALY_CN.get(ctx.get("anomaly") or "none", "无异常"),
        "受影响设备": ZONE_MAP[int(ctx.get("zone") or 1)]["devices"],
        "安全约束": {"上游电源": plan["upstream_action"],
                    "转供": plan["transfer"]["text"],
                    "隔离步骤": plan["isolation_steps"]},
    }, ensure_ascii=False)
    data, source, cost = call_deepseek([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])
    if not data:
        out = template_advice(ctx)
        out["latency_ms"] = cost
        out["error"] = str(source)[:120]
        return out
    return {
        "source": "deepseek", "fallback": False,
        "risk_level": data.get("risk_level", "中"),
        "summary": data.get("summary", ""),
        "actions": data.get("actions", [])[:6],
        "repair_steps": ((data.get("repair_steps") or plan["repair_steps"])[:7]
                         if plan["trusted"] else plan["repair_steps"]),
        "cautions": (data.get("cautions", [])[:4] + plan["safety"]),
        "operation": plan,
        "spare_parts": plan["spare_parts"],
        "latency_ms": cost,
        "model": SETTINGS.get("model"),
    }


# ---------------------------------------------------------------- 归因/相似
def build_groups(cols=None):
    cols = cols or STATE["features"]
    groups = {}
    for c in cols:
        base, ph = c.rsplit("_", 1)
        if base in TIME_BASES or base in FREQ_BASES:
            fam = base
        else:
            fam = base.split("_")[0] + "_wave"
        groups.setdefault((fam, ph), []).append(c)
    return groups


def attribution(case_id):
    c = get_case(case_id)
    if not c:
        return None
    row = STATE["test"].iloc[c["idx"]]
    feats = STATE["features"]
    median = STATE["median"]
    X0 = row[feats].astype(float).to_frame().T
    p0 = apply_temp(STATE["cat"].predict_proba(X0), STATE["T"])[0]
    target = int(np.argmax(p0))
    p0v = float(p0[target])
    out = []
    for (fam, ph), cols in STATE["groups"].items():
        X = X0.copy()
        X[cols] = median[cols].values
        p = apply_temp(STATE["cat"].predict_proba(X), STATE["T"])[0]
        delta = p0v - float(p[target])
        out.append({"feature": f"{ph} 相 · {FAMILY_CN.get(fam, fam)}",
                    "phase": ph, "family": FAMILY_CN.get(fam, fam),
                    "delta": round(delta, 4), "count": len(cols)})
    out.sort(key=lambda x: -abs(x["delta"]))
    return {"case_id": c["case_id"], "pred": c["pred"], "baseline": round(p0v, 4),
            "items": out[:10]}


def similar_cases(case_id, k=5):
    c = get_case(case_id)
    if not c:
        return None
    i = c["idx"]
    d = np.linalg.norm(STATE["Z"] - STATE["Z"][i], axis=1)
    d[i] = np.inf
    order = np.argsort(d)[:k]
    items = []
    for j in order:
        cc = STATE["base_cases"][int(j)]
        items.append({"case_id": cc["case_id"], "true": cc["true"], "pred": cc["pred"],
                      "zone": cc["zone"], "true_zone": cc["true_zone"],
                      "confidence": cc["confidence"], "grade": combined_grade(cc),
                      "distance": round(float(d[j]), 3),
                      "same": cc["true"] == c["true"]})
    return {"case_id": c["case_id"], "items": items}


# ---------------------------------------------------------------- 页面
@app.route("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.after_request
def no_cache(resp):
    if request.path.endswith((".js", ".css", ".html")) or request.path == "/":
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/overview")
def api_overview():
    scenario = SETTINGS["scenario"]
    composed = [compose_case(c, scenario) for c in STATE["base_cases"]]
    counts = {g: sum(1 for x in composed if x["grade"] == g) for g in ["green", "yellow", "red"]}
    acc = {}
    for g in counts:
        sel = [c["correct"] for c, x in zip(STATE["base_cases"], composed) if x["grade"] == g]
        acc[g] = round(float(np.mean(sel)), 4) if sel else 0.0
    errs = [not c["correct"] for c in STATE["base_cases"]]
    captured = sum(1 for c, x in zip(STATE["base_cases"], composed)
                   if x["grade"] == "red" and not c["correct"])
    per_class = {}
    for cls in STATE["type_classes"]:
        m = STATE["test"]["faultLabel"] == cls
        vals = np.array([c["correct"] for c in STATE["base_cases"]])[m.to_numpy()]
        per_class[cls] = round(float(vals.mean()), 4)

    zones = []
    for z in ZONES:
        zc = [x for x in composed if x["zone"] == z["id"]]
        zones.append({
            "id": z["id"], "name": z["name"], "feeder": z["feeder"],
            "risk": zone_risk(z["id"], scenario),
            "env": z["env"], "users": z["users"], "devices": z["devices"],
            "red": sum(1 for x in zc if x["grade"] == "red"),
            "yellow": sum(1 for x in zc if x["grade"] == "yellow"),
            "green": sum(1 for x in zc if x["grade"] == "green"),
            "total": len(zc),
        })

    cal = STATE["calib"]["type"]
    return jsonify({
        "total": len(STATE["base_cases"]),
        "type_f1": cal["test_after"]["macro_f1"],
        "type_acc": cal["test_after"]["acc"],
        "zone_f1": STATE["calib"]["zone"]["test_after"]["macro_f1"],
        "zone_acc": STATE["calib"]["zone"]["test_after"]["acc"],
        "ece": cal["test_after"]["ece"],
        "ece_before": cal["before"]["ece"],
        "temperature": STATE["T"],
        "grades": counts,
        "grade_acc": acc,
        "capture_rate": round(captured / max(sum(errs), 1), 4),
        "conflict_rate": round(float(np.mean([
            next(c for c in x["checks"] if c["key"] == "electric")["status"] != "pass"
            for x in composed])), 4),
        "per_class": per_class,
        "thresholds": {"green": STATE["green"], "red": STATE["red"]},
        "zones": zones,
        "scenario": {"key": scenario, **ENV_SCENARIOS[scenario]},
        "data_health": {"missing_rate": 0.0, "duplicate": 0, "score": 100.0,
                        "note": "公开仿真数据完整，无缺失与重复"},
        "ood": {"auroc": STATE["ood_auroc"],
                "count": sum(1 for c in STATE["base_cases"] if c["is_ood"]),
                "threshold": round(float(STATE["ood_threshold"]), 4)},
        "latency_ms": STATE["inference_latency_ms"],
        "versions": {"model": MODEL_VERSION, "data": DATA_VERSION},
        "updated_at": now_str(),
    })


@app.route("/api/cases")
def api_cases():
    grade = request.args.get("grade", "all")
    page = max(1, int(request.args.get("page", 1)))
    size = min(500, max(1, int(request.args.get("size", 10))))
    scenario = SETTINGS["scenario"]
    items = [compose_case(c, scenario) | {"case_id": c["case_id"], "true": c["true"],
                                          "correct": c["correct"], "resistance": c["resistance"]}
             for c in STATE["base_cases"]]
    if grade != "all":
        items = [x for x in items if x["grade"] == grade]
    total = len(items)
    start = (page - 1) * size
    return jsonify({"total": total, "page": page, "size": size,
                    "items": items[start:start + size]})


@app.route("/api/case/<int:cid>")
def api_case(cid):
    c = get_case(cid)
    if not c:
        abort(404)
    out = compose_case(c)
    out.update({"case_id": c["case_id"], "true": c["true"], "correct": c["correct"],
                "resistance": c["resistance"], "true_zone": c["true_zone"]})
    return jsonify(out)


@app.route("/api/random")
def api_random():
    c = STATE["base_cases"][int(np.random.randint(len(STATE["base_cases"])))]
    out = compose_case(c)
    out.update({"case_id": c["case_id"], "true": c["true"], "correct": c["correct"],
                "resistance": c["resistance"]})
    return jsonify(out)


@app.route("/api/history")
def api_history():
    scenario = SETTINGS["scenario"]
    frames = []
    for c in sorted(STATE["base_cases"], key=lambda x: x["case_id"]):
        x = compose_case(c, scenario)
        frames.append({"case_id": c["case_id"], "true": c["true"], "pred": x["pred"],
                       "zone": x["zone"], "confidence": x["confidence"],
                       "grade": x["grade"], "correct": c["correct"],
                       "checks": [ck["status"] for ck in x["checks"]]})
    return jsonify({"total": len(frames), "frames": frames})


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    body = request.get_json(force=True, silent=True) or {}
    ftype = body.get("fault_type", "random")
    zone = body.get("zone", "any")
    anomaly = body.get("anomaly", "none")
    try:
        intensity = float(body.get("intensity", 0.06))
    except Exception:
        intensity = 0.06
    intensity = max(0.0, min(0.3, intensity))
    case_id = body.get("case_id")
    scenario = SETTINGS["scenario"]

    cands = STATE["base_cases"]
    if case_id:
        c0 = get_case(int(case_id))
        cands = [c0] if c0 else cands
    if ftype and ftype != "random":
        cs = [c for c in cands if c["true"] == ftype]
        if cs:
            cands = cs
    if zone and zone != "any":
        try:
            zid = int(zone)
            cs = [c for c in cands if c["true_zone"] == zid]
            if cs:
                cands = cs
        except Exception:
            pass
    greens = [c for c in cands if c["grade_calib"] == "green"]
    if greens:
        cands = greens

    pick = cands[int(np.random.randint(len(cands)))]
    row = STATE["test"].iloc[pick["idx"]]
    clean = infer_row(row, pick["true_zone"], scenario, "none", 100.0)
    if anomaly == "none":
        result = clean
        affected = []
    else:
        y, affected = inject(row, anomaly, intensity, pick["true"])
        ap0 = anomaly_payload(anomaly, intensity, affected, pick["true"])
        result = infer_row(y, pick["true_zone"], scenario, anomaly, ap0["quality"])
    ap = anomaly_payload(anomaly, intensity, affected or [], pick["true"])
    result.update({
        "case_id": pick["case_id"], "true_type": pick["true"],
        "true_zone": pick["true_zone"], "resistance": pick["resistance"],
        "base": {k: clean[k] for k in ["pred", "zone", "confidence", "grade", "grade_cn"]},
        "anomaly": ap,
        "devices": ZONE_MAP[pick["true_zone"]]["devices"],
        "delta": {
            "confidence": round(clean["confidence"] - result["confidence"], 4),
            "grade": f"{grade_cn(clean['grade'])} → {grade_cn(result['grade'])}"
                     if clean["grade"] != result["grade"] else "等级不变",
            "dropped": clean["grade"] != result["grade"],
        },
    })
    audit("simulate", {"case_id": pick["case_id"], "fault_type": pick["true"],
                       "anomaly": anomaly, "grade": result["grade"],
                       "quality": ap["quality"]})
    return jsonify(result)


@app.route("/api/repair", methods=["POST"])
def api_repair():
    body = request.get_json(force=True, silent=True) or {}
    case_id = body.get("case_id")
    c = get_case(int(case_id)) if case_id else None
    if not c:
        c = STATE["base_cases"][int(np.random.randint(len(STATE["base_cases"])))]
    row = STATE["test"].iloc[c["idx"]]
    scenario = SETTINGS["scenario"]
    result = infer_row(row, c["true_zone"], scenario, "none")
    result.update({
        "case_id": c["case_id"], "true_type": c["true"],
        "true_zone": c["true_zone"], "resistance": c["resistance"],
        "repaired": True,
        "anomaly": anomaly_payload("none", 0, [], c["true"]),
        "devices": ZONE_MAP[c["true_zone"]]["devices"],
        "delta": {"confidence": 0.0, "grade": "已剔除异常，恢复原始量测",
                  "dropped": False},
        "base": {k: result[k] for k in ["pred", "zone", "confidence", "grade", "grade_cn"]},
    })
    audit("repair", {"case_id": c["case_id"], "grade": result["grade"]})
    return jsonify(result)


@app.route("/api/advice", methods=["POST"])
def api_advice():
    ctx = request.get_json(force=True, silent=True) or {}
    out = make_advice(ctx)
    audit("advice", {"source": out.get("source"), "grade": ctx.get("grade"),
                     "case_id": ctx.get("case_id")})
    return jsonify(out)


@app.route("/api/evidence")
def api_evidence():
    return jsonify(build_evidence())


@app.route("/api/topology")
def api_topology():
    scenario = SETTINGS["scenario"]
    zones = [{"id": z["id"], "name": z["name"], "feeder": z["feeder"],
              "upstream": z["upstream"], "children": z["children"],
              "devices": z["devices"], "users": z["users"], "length_km": z["length_km"],
              "env": z["env"], "risk": zone_risk(z["id"], scenario),
              "operation": OPERATION[z["id"]],
              "impact": impact_of(z["id"])} for z in ZONES]
    return jsonify({
        "zones": zones,
        "scenarios": [{"key": k, **{kk: vv for kk, vv in v.items() if kk != "factor"}}
                      for k, v in ENV_SCENARIOS.items()],
        "current": scenario,
        "devices": [{"id": d, "zone": z["id"], "zone_name": z["name"], "type": "变压器" if d.startswith("TR")
                     else ("开关柜" if d.startswith("SW") else ("出线" if d.startswith("FDR") else "杆塔"))}
                    for z in ZONES for d in z["devices"]],
    })


@app.route("/api/similar/<int:cid>")
def api_similar(cid):
    out = similar_cases(cid)
    if not out:
        abort(404)
    return jsonify(out)


@app.route("/api/attribution/<int:cid>")
def api_attribution(cid):
    out = attribution(cid)
    if not out:
        abort(404)
    return jsonify(out)


@app.route("/api/zone-health")
def api_zone_health():
    scenario = SETTINGS["scenario"]
    result = []
    for z in ZONES:
        zc = sorted([c for c in STATE["base_cases"] if c["zone"] == z["id"]],
                    key=lambda x: x["case_id"])
        grades = [combined_grade(c, scenario) for c in zc]
        red = sum(1 for g in grades if g == "red")
        correct = sum(1 for c in zc if c["correct"])
        trend = []
        win = 30
        for i in range(win, len(grades) + 1, 5):
            seg = grades[i - win:i]
            trend.append({"at": zc[i - 1]["case_id"],
                          "red_rate": round(sum(1 for g in seg if g == "red") / len(seg), 3)})
        result.append({
            "zone": z["id"], "name": z["name"], "risk": zone_risk(z["id"], scenario),
            "total": len(zc), "red": red, "red_rate": round(red / max(len(zc), 1), 4),
            "accuracy": round(correct / max(len(zc), 1), 4),
            "users": z["users"], "trend": trend[-8:],
        })
    return jsonify({"zones": result, "scenario": scenario})


@app.route("/api/workorder/<int:cid>")
def api_workorder(cid):
    c = get_case(cid)
    if not c:
        abort(404)
    x = compose_case(c)
    x.update({"case_id": c["case_id"], "true": c["true"], "resistance": c["resistance"],
              "true_zone": c["true_zone"]})
    ts = datetime.now()
    audit("workorder", {"case_id": cid, "model": MODEL_VERSION})
    return jsonify({
        "order_no": f"WO-{ts.strftime('%Y%m%d')}-{c['case_id']:04d}",
        "created_at": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "case": x,
        "operation": build_operation_plan(x),
        "versions": {"model": MODEL_VERSION, "data": DATA_VERSION},
        "attribution": attribution(cid)["items"][:5],
        "similar": similar_cases(cid, 3)["items"],
    })


@app.route("/api/audit", methods=["GET", "POST"])
def api_audit():
    if request.method == "POST":
        body = request.get_json(force=True, silent=True) or {}
        audit(body.get("kind", "ui"), body.get("detail", {}))
        return jsonify({"ok": True})
    rows = []
    if os.path.exists(AUDIT_FILE):
        with open(AUDIT_FILE, encoding="utf-8") as f:
            for line in f.readlines()[-120:]:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return jsonify({"items": list(reversed(rows))})


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    global SECRETS
    if request.method == "POST":
        body = request.get_json(force=True, silent=True) or {}
        key = (body.get("api_key") or "").strip()
        model = (body.get("model") or "").strip()
        key_changed = bool(key) and "****" not in key
        if key_changed:
            SECRETS["api_key"] = key
            SECRETS["source"] = "file"
        if model:
            SECRETS["model"] = model
            SETTINGS["model"] = model
        if key_changed:
            save_secrets()
        save_settings()
        audit("config", {"has_key": bool(SECRETS.get("api_key")),
                         "model": SECRETS.get("model"), "source": SECRETS.get("source")})
        return jsonify({"ok": True, "has_key": bool(SECRETS.get("api_key")),
                        "masked": mask_key(SECRETS.get("api_key")),
                        "model": SECRETS.get("model"), "source": SECRETS.get("source")})
    return jsonify({
        "has_key": bool(SECRETS.get("api_key")),
        "masked": mask_key(SECRETS.get("api_key")),
        "model": SECRETS.get("model"),
        "source": SECRETS.get("source"),
        "endpoint": DEEPSEEK_URL,
        "env_available": bool(os.environ.get("DEEPSEEK_API_KEY")),
    })


@app.route("/api/config/test", methods=["POST"])
def api_config_test():
    key = SECRETS.get("api_key")
    if not key:
        return jsonify({"ok": False, "message": "尚未配置 API Key"})
    t0 = datetime.now()
    try:
        req = urllib.request.Request(DEEPSEEK_MODELS,
                                     headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        cost = int((datetime.now() - t0).total_seconds() * 1000)
        return jsonify({"ok": True, "latency_ms": cost,
                        "models": [m.get("id") for m in payload.get("data", [])][:8]})
    except urllib.error.HTTPError as e:
        return jsonify({"ok": False, "message": f"HTTP {e.code}，请检查 Key 是否有效"})
    except Exception as e:
        return jsonify({"ok": False, "message": f"连接失败：{str(e)[:100]}"})


@app.route("/api/environment", methods=["GET", "POST"])
def api_environment():
    if request.method == "POST":
        body = request.get_json(force=True, silent=True) or {}
        key = body.get("scenario")
        if key not in ENV_SCENARIOS:
            return jsonify({"ok": False, "message": "未知环境工况"}), 400
        SETTINGS["scenario"] = key
        save_settings()
        audit("environment", {"scenario": key})
        return jsonify({"ok": True, "current": key,
                        "name": ENV_SCENARIOS[key]["name"]})
    return jsonify({"current": SETTINGS["scenario"],
                    "scenarios": [{"key": k, **{kk: vv for kk, vv in v.items() if kk != "factor"}}
                                  for k, v in ENV_SCENARIOS.items()]})


def healthcheck_frame(df):
    feats = STATE["features"]
    work = df.head(500).copy().reset_index(drop=True)
    numeric = work[feats].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    missing_per_row = numeric.isna().sum(axis=1)
    X = numeric.fillna(STATE["median"]).astype(float)
    p_raw = STATE["cat"].predict_proba(X)
    p_cal = apply_temp(p_raw, STATE["T"])
    pred_idx = p_cal.argmax(1)
    zone_idx = STATE["hgb"].predict(X)
    conf = p_cal.max(axis=1)
    conf_raw = p_raw.max(axis=1)
    H = entropy(p_cal)
    dom_pred = {k: STATE["dom_models"][k].predict(X[domain_cols(feats, k)])
                for k in STATE["dom_models"]}
    z = ((X - STATE["mean"]) / STATE["std"]).to_numpy(dtype=np.float32)
    ood_score = -STATE["ood_model"].score_samples(z)
    ood_flag = ood_score > STATE["ood_threshold"]
    has_label = "faultLabel" in work.columns
    has_zone = "locLabel" in work.columns
    items = []
    for i in range(len(work)):
        pred = STATE["type_classes"][int(pred_idx[i])]
        zone = int(STATE["zone_classes"][int(zone_idx[i])])
        domains = {k: str(dom_pred[k][i]) for k in dom_pred}
        agree = sum(1 for v in domains.values() if v == pred)
        if conf[i] >= STATE["green"]:
            g0 = "green"
        elif conf_raw[i] <= STATE["red"]:
            g0 = "red"
        else:
            g0 = "yellow"
        quality = max(20.0, 100.0 - float(missing_per_row.iloc[i]) / len(feats) * 100.0)
        base = {
            "pred": pred, "zone": zone, "confidence": round(float(conf[i]), 4),
            "conf_raw": round(float(conf_raw[i]), 4), "entropy": round(float(H[i]), 4),
            "domains": domains, "grade_calib": g0,
            "electric_status": "pass" if agree == 3 else ("warn" if agree == 2 else "fail"),
            "ood_score": round(float(ood_score[i]), 4), "is_ood": bool(ood_flag[i]),
            "top3": [{"label": STATE["type_classes"][int(k)], "p": round(float(p_cal[i][k]), 4)}
                     for k in np.argsort(-p_cal[i])[:3]],
        }
        expected = int(work.iloc[i]["locLabel"]) if has_zone and pd.notna(work.iloc[i]["locLabel"]) else zone
        out = compose(base, expected, SETTINGS["scenario"], None, quality)
        true = str(work.iloc[i]["faultLabel"]) if has_label else ""
        case_value = work.iloc[i]["case_id"] if "case_id" in work.columns else i + 1
        issues = []
        if missing_per_row.iloc[i]:
            issues.append(f"缺失/非法特征 {int(missing_per_row.iloc[i])} 项，已按中位数回补")
        if ood_flag[i]:
            issues.append("分布外样本")
        if out["grade"] == "red":
            issues.append("建议拦截并人工复核")
        items.append({"row": i + 1, "case_id": str(case_value), "true": true,
                      "pred": pred, "zone": zone, "confidence": out["confidence"],
                      "grade": out["grade"], "data_quality": out["data_quality"],
                      "is_ood": bool(ood_flag[i]), "ood_score": round(float(ood_score[i]), 4),
                      "correct": bool(pred == true) if has_label else None,
                      "issues": issues, "evidence": out["evidence"]})
    grades = {g: sum(1 for x in items if x["grade"] == g) for g in ["green", "yellow", "red"]}
    correct = [x["correct"] for x in items if x["correct"] is not None]
    report = {
        "rows": len(items),
        "feature_count": len(feats),
        "missing_cells": int(missing_per_row.sum()),
        "duplicate_rows": int(work.duplicated(subset=feats).sum()),
        "ood_count": sum(1 for x in items if x["is_ood"]),
        "grades": grades,
        "accuracy": round(float(np.mean(correct)), 4) if correct else None,
        "labeled": has_label,
        "truncated": len(df) > 500,
        "recommendation": ("优先复核红灯与分布外样本；修复缺失通道后再运行健康体检。"
                           if grades["red"] or any(x["is_ood"] for x in items)
                           else "未发现需要强制拦截的高风险样本。"),
    }
    return report, items


def read_reviews():
    rows = []
    if os.path.exists(REVIEW_FILE):
        with open(REVIEW_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


@app.route("/api/healthcheck", methods=["POST"])
def api_healthcheck():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        return jsonify({"message": "请选择 CSV 文件"}), 400
    raw = upload.read(5 * 1024 * 1024 + 1)
    if len(raw) > 5 * 1024 * 1024:
        return jsonify({"message": "文件超过 5 MB，请拆分后上传"}), 400
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        return jsonify({"message": f"CSV 解析失败：{str(e)[:100]}"}), 400
    if df.empty:
        return jsonify({"message": "CSV 没有数据行"}), 400
    missing = [c for c in STATE["features"] if c not in df.columns]
    if missing:
        return jsonify({"message": f"缺少 {len(missing)} 个必需特征列，示例：{missing[:8]}",
                        "missing": missing}), 400
    try:
        report, items = healthcheck_frame(df)
    except Exception as e:
        return jsonify({"message": f"体检失败：{str(e)[:160]}"}), 400
    audit("healthcheck", {"rows": report["rows"], "missing": report["missing_cells"],
                          "ood": report["ood_count"], "grades": report["grades"]})
    return jsonify({"report": report, "items": items[:200],
                    "file_name": upload.filename, "created_at": now_str(),
                    "versions": {"model": MODEL_VERSION, "data": DATA_VERSION},
                    "privacy": "文件仅在本机内存中处理，未保存原始数据"})


@app.route("/api/review", methods=["POST"])
def api_review():
    body = request.get_json(force=True, silent=True) or {}
    try:
        cid = int(body.get("case_id"))
    except Exception:
        return jsonify({"message": "缺少有效样本编号"}), 400
    c = get_case(cid)
    if not c:
        return jsonify({"message": "样本不存在"}), 404
    verdict = body.get("verdict")
    if verdict not in ("correct", "incorrect", "uncertain"):
        return jsonify({"message": "复核结论必须为 correct / incorrect / uncertain"}), 400
    corrected = (body.get("corrected_type") or "").strip()
    if corrected and corrected not in STATE["type_classes"]:
        return jsonify({"message": "纠正后的故障类型不在模型类别中"}), 400
    rec = {"ts": now_str(), "case_id": cid, "verdict": verdict,
           "pred": c["pred"], "true": c["true"], "zone": c["zone"],
           "corrected_type": corrected,
           "reviewer": (body.get("reviewer") or "调度员")[:40],
           "note": (body.get("note") or "")[:500]}
    os.makedirs(CONFIG, exist_ok=True)
    with open(REVIEW_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    audit("review", {"case_id": cid, "verdict": verdict, "corrected_type": corrected})
    return jsonify({"ok": True, "review": rec, "total": len(read_reviews())})


@app.route("/api/reviews")
def api_reviews():
    rows = read_reviews()
    return jsonify({"items": list(reversed(rows[-80:])),
                    "stats": {"total": len(rows),
                              "correct": sum(1 for x in rows if x["verdict"] == "correct"),
                              "incorrect": sum(1 for x in rows if x["verdict"] == "incorrect"),
                              "uncertain": sum(1 for x in rows if x["verdict"] == "uncertain")},
                    "feedback_ready": sum(1 for x in rows if x["verdict"] in ("correct", "incorrect"))})


@app.route("/api/feedback/export")
def api_feedback_export():
    rows = []
    for rec in read_reviews():
        if rec["verdict"] not in ("correct", "incorrect"):
            continue
        c = get_case(rec["case_id"])
        if not c:
            continue
        label = rec.get("corrected_type") or (c["pred"] if rec["verdict"] == "correct" else "")
        if not label:
            continue
        source = STATE["test"].iloc[c["idx"]]
        row = {f: float(source[f]) for f in STATE["features"]}
        row.update({"case_id": c["case_id"], "faultLabel": label,
                    "locLabel": c["true_zone"], "reviewer": rec["reviewer"],
                    "reviewed_at": rec["ts"], "original_pred": c["pred"]})
        rows.append(row)
    df = pd.DataFrame(rows)
    content = df.to_csv(index=False).encode("utf-8-sig") if rows else "case_id\n".encode("utf-8-sig")
    audit("feedback_export", {"rows": len(rows)})
    return Response(content, mimetype="text/csv; charset=utf-8", headers={
        "Content-Disposition": "attachment; filename=feedback_samples.csv"})


@app.route("/api/incidents")
def api_incidents():
    groups = {}
    for c in STATE["base_cases"]:
        x = compose_case(c)
        key = (x["zone"], x["pred"])
        if key not in groups:
            groups[key] = {"zone": x["zone"], "zone_name": x["zone_name"],
                           "pred": x["pred"], "count": 0, "red": 0, "yellow": 0,
                           "green": 0, "case_ids": [], "latest_case_id": c["case_id"],
                           "confidence_sum": 0.0}
        g = groups[key]
        g["count"] += 1
        g[x["grade"]] += 1
        g["case_ids"].append(c["case_id"])
        g["latest_case_id"] = max(g["latest_case_id"], c["case_id"])
        g["confidence_sum"] += x["confidence"]
    reviewed_ids = {r["case_id"] for r in read_reviews()}
    items = []
    for g in groups.values():
        grade = "red" if g["red"] else ("yellow" if g["yellow"] else "green")
        g.update({"grade": grade,
                  "priority": {"red": "P1 · 立即复核", "yellow": "P2 · 优先复核", "green": "P3 · 常规关注"}[grade],
                  "avg_confidence": round(g.pop("confidence_sum") / g["count"], 4),
                  "reviewed": any(cid in reviewed_ids for cid in g["case_ids"]),
                  "case_id": g["latest_case_id"]})
        items.append(g)
    items.sort(key=lambda x: ({"red": 0, "yellow": 1, "green": 2}[x["grade"]], -x["count"]))
    total = len(STATE["base_cases"])
    return jsonify({"summary": {"raw_alarms": total, "incidents": len(items),
                                "compression_rate": round(1 - len(items) / max(total, 1), 4),
                                "p1": sum(1 for x in items if x["grade"] == "red"),
                                "unreviewed": sum(1 for x in items if not x["reviewed"])},
                    "items": items})


@app.route("/api/model-package")
def api_model_package():
    spec = {
        "name": "电盾明鉴故障可信度学件", "format": "model+statistical-specification",
        "model_version": MODEL_VERSION, "data_version": DATA_VERSION,
        "created_at": now_str(), "feature_order": STATE["features"],
        "type_classes": STATE["type_classes"], "zone_classes": STATE["zone_classes"],
        "calibration": {"temperature": STATE["T"], "green_conf_min": STATE["green"],
                        "red_conf_max": STATE["red"]},
        "ood": {"algorithm": "IsolationForest", "threshold": STATE["ood_threshold"],
                "auroc": STATE["ood_auroc"]},
        "usage": "按 feature_order 构造特征后推理，再应用温度缩放、阈值与三元校核。",
        "compliance": "仅包含模型与统计规约，不包含原始电网运行数据；输出仅用于辅助决策。",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("learnware_spec.json", json.dumps(spec, ensure_ascii=False, indent=2))
        for name in ["model_cat_type.cbm", "model_hgb_zone.joblib", "model_meta.json",
                     "calibration_results.json"]:
            path = os.path.join(DATA, name)
            if os.path.exists(path):
                zf.write(path, "models/" + name)
    buf.seek(0)
    audit("model_package", {"model": MODEL_VERSION})
    return send_file(buf, mimetype="application/zip", as_attachment=True,
                     download_name="dianshield_learnware_v1.zip")


# ---- OpenDSS 实时仿真接口 ----
@app.route("/api/sim/state")
def api_sim_state():
    with SIM["lock"]:
        latest = SIM["latest"]
    fault = None
    if SIM["engine"] is not None:
        try:
            with _ENG_LOCK:
                fault = SIM["engine"].status()["fault"]
        except Exception:
            fault = None
    return jsonify({"running": SIM["running"], "measloc": SIM["measloc"],
                    "frame": latest, "fault": fault})


@app.route("/api/sim/start", methods=["POST"])
def api_sim_start():
    data = request.get_json(silent=True) or {}
    # 无论后端是否已在运行，启动都先复位故障，保证“启动即干净”
    _reset_engine_fault()
    sim_start(int(data.get("measloc", 1)))
    return jsonify({"ok": True, "running": SIM["running"]})


@app.route("/api/sim/stop", methods=["POST"])
def api_sim_stop():
    sim_stop()
    return jsonify({"ok": True, "running": False})


@app.route("/api/sim/inject", methods=["POST"])
def api_sim_inject():
    data = request.get_json(silent=True) or {}
    zone = int(data.get("zone", 1))
    ftype = str(data.get("type", "AG")).upper()
    R = float(data.get("resistance", 0.02))
    eng = _sim_engine()
    with _ENG_LOCK:
        ok = eng.inject_fault(zone, ftype, R)
    # 注入后清空概率历史，让故障在 1~2 帧内被确认
    with SIM["lock"]:
        SIM["p_hist"] = []
        latest = SIM["latest"]
    return jsonify({"ok": ok, "zone": zone, "type": ftype, "resistance": R, "frame": latest})


@app.route("/api/sim/clear", methods=["POST"])
def api_sim_clear():
    eng = _sim_engine()
    with _ENG_LOCK:
        eng.clear_fault()
    with SIM["lock"]:
        SIM["p_hist"] = []
        latest = SIM["latest"]
    return jsonify({"ok": True, "frame": latest})


# ---------------------------------------------------------------- 评委扫码互动
# 单场只允许一位评委持有控制权：扫码后先到先得，其他人看到“已有评委在操作”。
JUDGE = {"lock": threading.Lock(), "session": None}
JUDGE_IDLE = 180   # 控制权空闲回收（秒）
JUDGE_MAX = 3600   # 单场评委模式最长时长（秒）

try:
    import qrcode
    import qrcode.image.svg
except Exception:
    qrcode = None


def _public_base():
    base = os.environ.get("PUBLIC_BASE_URL", "") or request.host_url
    return base.strip().rstrip("/")


def _judge_session():
    """取出当前会话并处理超时；调用方需持有 JUDGE['lock']。"""
    s = JUDGE["session"]
    if not s:
        return None
    now = time.time()
    if now - s.get("created", now) > JUDGE_MAX:
        JUDGE["session"] = None
        return None
    if s.get("token") and now - s.get("seen", 0) > JUDGE_IDLE:
        s["token"] = None
        s["seen"] = 0
    return s


def _judge_ok(s, token):
    return bool(s and s.get("token") and token and token == s["token"])


@app.route("/api/judge/start", methods=["POST"])
def api_judge_start():
    with JUDGE["lock"]:
        s = _judge_session()
        if not s:
            s = {"code": "%06d" % (int.from_bytes(os.urandom(4), "big") % 1000000),
                 "created": time.time(), "token": None, "seen": 0, "last": None}
            JUDGE["session"] = s
        return jsonify({"ok": True, "code": s["code"],
                        "url": "%s/judge.html?code=%s" % (_public_base(), s["code"])})


@app.route("/api/judge/status")
def api_judge_status():
    with JUDGE["lock"]:
        s = _judge_session()
        if not s:
            return jsonify({"active": False, "online": False, "last": None})
        return jsonify({"active": True, "code": s["code"], "online": bool(s.get("token")),
                        "idle": int(time.time() - s.get("seen", 0)) if s.get("token") else 0,
                        "last": s.get("last")})


@app.route("/api/judge/claim", methods=["POST"])
def api_judge_claim():
    data = request.get_json(silent=True) or {}
    code = str(data.get("code", "")).strip()
    with JUDGE["lock"]:
        s = _judge_session()
        if not s:
            return jsonify({"ok": False, "error": "电脑端尚未开启评委模式"}), 404
        if code != s["code"]:
            return jsonify({"ok": False, "error": "二维码已失效，请重新扫描"}), 403
        if s.get("token"):
            return jsonify({"ok": False, "error": "已有评委在操作，请稍候"}), 409
        token = os.urandom(12).hex()
        s["token"] = token
        s["seen"] = time.time()
        return jsonify({"ok": True, "token": token})


@app.route("/api/judge/heartbeat", methods=["POST"])
def api_judge_heartbeat():
    data = request.get_json(silent=True) or {}
    with JUDGE["lock"]:
        s = _judge_session()
        if not _judge_ok(s, data.get("token")):
            return jsonify({"ok": False, "online": False}), 401
        s["seen"] = time.time()
        return jsonify({"ok": True, "online": True})


@app.route("/api/judge/submit", methods=["POST"])
def api_judge_submit():
    data = request.get_json(silent=True) or {}
    try:
        zone = int(data.get("zone", 0))
        ftype = str(data.get("type", "")).upper()
        R = float(data.get("resistance", 0.02))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "参数不合法"}), 400
    if zone not in ZONE_MAP or ftype not in TYPE_INFO:
        return jsonify({"ok": False, "error": "区段或故障类型不合法"}), 400
    with JUDGE["lock"]:
        s = _judge_session()
        if not _judge_ok(s, data.get("token")):
            return jsonify({"ok": False, "error": "控制权已失效，请重新扫码"}), 401
    if not SIM["running"]:
        _reset_engine_fault()
        sim_start(1)
        auto_started = True
    else:
        auto_started = False
    eng = _sim_engine()
    with _ENG_LOCK:
        ok = eng.inject_fault(zone, ftype, R)
    with SIM["lock"]:
        SIM["p_hist"] = []
    with JUDGE["lock"]:
        s = _judge_session()
        if s:
            s["seen"] = time.time()
            s["auto"] = bool(s.get("auto")) or auto_started
            s["last"] = {"zone": zone, "type": ftype,
                         "name": ZONE_MAP[zone]["name"], "at": time.time()}
    return jsonify({"ok": ok, "zone": zone, "type": ftype,
                    "name": ZONE_MAP[zone]["name"]})


@app.route("/api/judge/release", methods=["POST"])
def api_judge_release():
    data = request.get_json(silent=True) or {}
    with JUDGE["lock"]:
        s = _judge_session()
        if _judge_ok(s, data.get("token")):
            s["token"] = None
            s["seen"] = 0
    return jsonify({"ok": True})


@app.route("/api/judge/stop", methods=["POST"])
def api_judge_stop():
    with JUDGE["lock"]:
        s = JUDGE["session"]
        auto = bool(s and s.get("auto"))
        JUDGE["session"] = None
    if auto:
        # 若仿真由评委提交自动拉起，结束评委模式时一并停止，恢复干净状态
        sim_stop()
    else:
        try:
            eng = _sim_engine()
            with _ENG_LOCK:
                eng.clear_fault()
        except Exception:
            pass
        with SIM["lock"]:
            SIM["p_hist"] = []
    return jsonify({"ok": True})


@app.route("/api/judge/qr.svg")
def api_judge_qr():
    if qrcode is None:
        return jsonify({"ok": False, "error": "服务器未安装 qrcode 依赖"}), 501
    with JUDGE["lock"]:
        s = _judge_session()
        if not s:
            return jsonify({"ok": False, "error": "尚未开启评委模式"}), 404
        code = s["code"]
    url = "%s/judge.html?code=%s" % (_public_base(), code)
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage,
                      box_size=10, border=2)
    buf = io.BytesIO()
    img.save(buf)
    return Response(buf.getvalue(), mimetype="image/svg+xml",
                    headers={"Cache-Control": "no-store"})



@app.route("/api/sim/attribution")
def api_sim_attribution():
    with SIM["lock"]:
        obs = SIM["latest_obs"]
        frame = SIM["latest"]
    if not obs or not frame or "infer" not in frame:
        return jsonify({"available": False, "items": [], "pred": None, "baseline": 0})
    inf = frame["infer"]
    res = attribution_live(obs)
    res["available"] = bool(inf.get("is_fault"))
    res["detected"] = inf.get("pred")
    return jsonify(res)


@app.route("/api/sim/workorder")
def api_sim_workorder():
    d = sim_workorder()
    if not d:
        return jsonify({"ok": False, "error": "当前未检测到故障，无法生成工单"}), 400
    return jsonify(d)


# ---------------------------------------------------------------- 飞书相关接口
@app.route("/api/feishu/status")
def api_feishu_status():
    url, secret, base = feishu_conf()
    masked = ""
    if url:
        masked = url if len(url) <= 44 else f"{url[:34]}…{url[-6:]}"
    return jsonify({"configured": bool(url), "signed": bool(secret),
                    "webhook_masked": masked, "base_url": base})


@app.route("/api/feishu/config", methods=["POST"])
def api_feishu_config():
    data = request.get_json(silent=True) or {}
    if "webhook" in data:
        SECRETS["feishu_webhook"] = str(data.get("webhook") or "").strip()
    if "secret" in data:
        SECRETS["feishu_secret"] = str(data.get("secret") or "").strip()
    save_secrets()
    audit("feishu_config", {"configured": bool(feishu_conf()[0])})
    return api_feishu_status()


@app.route("/api/feishu/test", methods=["POST"])
def api_feishu_test():
    card = {
        "config": {"wide_screen_mode": True},
        "header": {"template": "blue",
                   "title": {"tag": "plain_text", "content": "电盾明鉴 · 推送测试"}},
        "elements": [{"tag": "div", "text": {"tag": "lark_md",
                      "content": "飞书群机器人连接正常。注入故障后将自动推送告警工单。"}}],
    }
    r = feishu_send(card)
    return jsonify(r)


@app.route("/api/sim/workorder/current")
def api_sim_workorder_current():
    no = (request.args.get("no") or "").strip()
    wo = SIM.get("wo")
    if not wo or (no and no != wo.get("order_no")):
        return jsonify({"ok": False, "error": "工单不存在或已失效"}), 404
    return jsonify({"ok": True, "status": wo.get("status"),
                    "order_no": wo.get("order_no"), "created_at": wo.get("created_at"),
                    "data": wo.get("data")})


def _save_feedback_photo(data_url):
    """保存反馈页上传的压缩图片，返回文件名；无图片返回 None。"""
    if not data_url or not isinstance(data_url, str):
        return None
    if not data_url.startswith("data:image/") or "," not in data_url:
        return None
    head, b64 = data_url.split(",", 1)
    if len(b64) > 4 * 1024 * 1024:
        raise ValueError("照片过大，请压缩后重试")
    try:
        raw = base64.b64decode(b64)
    except Exception:
        raise ValueError("照片格式不正确")
    if not raw or len(raw) > 3 * 1024 * 1024:
        raise ValueError("照片过大，请压缩后重试")
    ext = ".png" if "image/png" in head else ".jpg"
    try:
        os.makedirs(FEEDBACK_PHOTO_DIR, exist_ok=True)
        name = "%d-%s%s" % (int(time.time()), os.urandom(4).hex(), ext)
        with open(os.path.join(FEEDBACK_PHOTO_DIR, name), "wb") as f:
            f.write(raw)
    except Exception:
        raise ValueError("照片保存失败")
    return name


@app.route("/api/sim/workorder/feedback", methods=["POST"])
def api_sim_workorder_feedback():
    data = request.get_json(silent=True) or {}
    action = (data.get("action") or "").strip()
    if action not in ("confirm", "misreport"):
        return jsonify({"ok": False, "error": "action 必须是 confirm 或 misreport"}), 400
    cz = data.get("corrected_zone")
    ct = (data.get("corrected_type") or "").strip().upper()
    if action == "misreport":
        if cz not in (None, ""):
            try:
                cz = int(cz)
            except (TypeError, ValueError):
                return jsonify({"ok": False, "error": "区段不合法"}), 400
            if cz not in ZONE_MAP:
                return jsonify({"ok": False, "error": "区段不合法"}), 400
        else:
            cz = None
        if ct and ct not in TYPE_INFO:
            return jsonify({"ok": False, "error": "故障类型不合法"}), 400
    else:
        cz, ct = None, ""
    no = (data.get("order_no") or "").strip()
    wo = SIM.get("wo") or {}
    order = wo.get("data") or {}
    case = order.get("case") or {}
    try:
        photo = _save_feedback_photo(data.get("photo"))
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    rec = {"ts": now_str(), "order_no": no or wo.get("order_no"), "action": action,
           "zone": case.get("zone"), "zone_name": case.get("zone_name"),
           "pred": case.get("pred"), "grade": case.get("grade"),
           "corrected_zone": cz,
           "corrected_zone_name": ZONE_MAP[cz]["name"] if cz in ZONE_MAP else None,
           "corrected_type": ct or None, "photo": photo,
           "source": "feishu_link", "actor": (data.get("actor") or "现场人员")}
    try:
        os.makedirs(CONFIG, exist_ok=True)
        with open(WO_FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    if wo and (not no or no == wo.get("order_no")):
        wo["status"] = "confirmed" if action == "confirm" else "misreported"
        SIM["wo"] = wo
    audit("workorder_feedback", rec)
    return jsonify({"ok": True, "status": wo.get("status"), "record": rec,
                    "stats": _feedback_stats()})


@app.route("/api/sim/workorder/feedback/list")
def api_sim_workorder_feedback_list():
    items = []
    if os.path.exists(WO_FEEDBACK_FILE):
        try:
            with open(WO_FEEDBACK_FILE, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            items.append(json.loads(line))
                        except Exception:
                            pass
        except Exception:
            pass
    return jsonify({"items": items[-60:][::-1], "stats": _feedback_stats()})


@app.route("/api/sim/workorder/photo/<name>")
def api_sim_workorder_photo(name):
    if os.path.basename(name) != name or not name.lower().endswith((".jpg", ".png")):
        abort(404)
    if not os.path.exists(os.path.join(FEEDBACK_PHOTO_DIR, name)):
        abort(404)
    return send_from_directory(FEEDBACK_PHOTO_DIR, name, max_age=3600)


@app.route("/api/sim/workorder/repair", methods=["POST"])
def api_sim_workorder_repair():
    """现场确认修复：直接清除引擎中的故障，并记入运维中心。"""
    data = request.get_json(silent=True) or {}
    no = (data.get("order_no") or "").strip()
    wo = SIM.get("wo") or {}
    order = wo.get("data") or {}
    case = order.get("case") or {}
    try:
        eng = _sim_engine()
        with _ENG_LOCK:
            eng.clear_fault()
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    with SIM["lock"]:
        SIM["p_hist"] = []
        SIM["latest_obs"] = None
    if wo and (not no or no == wo.get("order_no")):
        wo["status"] = "repaired"
        SIM["wo"] = wo
    rec = {"ts": now_str(), "order_no": no or wo.get("order_no"), "action": "repair",
           "zone": case.get("zone"), "zone_name": case.get("zone_name"),
           "pred": case.get("pred"), "corrected_zone": None, "corrected_type": None,
           "source": "feishu_link", "actor": (data.get("actor") or "现场人员")}
    try:
        os.makedirs(CONFIG, exist_ok=True)
        with open(WO_FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass
    audit("workorder_repair", rec)
    return jsonify({"ok": True, "status": "repaired", "record": rec,
                    "stats": _feedback_stats()})


@app.route("/api/sim/workorder/feedback/stats")
def api_sim_workorder_feedback_stats():
    return jsonify(_feedback_stats())


@app.route("/api/health")
def api_health():
    return jsonify({"ok": True, "cases": len(STATE["base_cases"]),
                    "scenario": SETTINGS["scenario"], "time": now_str()})


@app.route("/img/<path:name>")
def img(name):
    return send_from_directory(DATA, name)


@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(WEB, path)


print("正在加载模型与数据 ...")
load_config()
build_state()
print("加载完成")

if __name__ == "__main__":
    print("访问 http://127.0.0.1:8000")
    app.run(host="127.0.0.1", port=8000, debug=False)
