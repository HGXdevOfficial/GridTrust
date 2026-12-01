# -*- coding: utf-8 -*-
"""
OpenDSS 实时仿真引擎 + 144 维特征提取
- 复现训练时的特征口径：每相 6 时域 + 6 频域 + 36 db4 小波 = 48 维，三相拼接 144 维
- 4 区段辐射电路（对应 zone 1~4），可在任意区段注入 11 类短路故障
- 取观测点三相电压 → 合成时域波形 → 提特征 → 供模型推理
"""
import math
import numpy as np
import pywt
from scipy import stats

# ----------------------------- 特征提取 -----------------------------
# 与 model_meta.json / detector_meta.json 的列顺序严格一致
TIME_BASES = ["norm_t", "mean_t", "std_t", "skew_t", "kurt_t", "max_t"]
FREQ_BASES = ["norm_f", "mean_f", "std_f", "skew_f", "kurt_f", "max_f"]
WAVE_SUBBANDS = ["a5", "cd1", "cd2", "cd3", "cd4", "cd5"]  # 列顺序
WAVE_STATS = ["norm", "mean", "std", "skew", "kurt", "max"]  # 每个子带内按统计量分组？
# 实际列顺序：先 a5,cd1..cd5 的 norm；再 a5,cd1..cd5 的 mean；...
WAVE_BASENAMES = [f"{st}_{sb}_db4" for st in WAVE_STATS for sb in WAVE_SUBBANDS]
PHASE48 = TIME_BASES + FREQ_BASES + WAVE_BASENAMES  # 48


def _six_stats(x):
    """对一维信号算 [norm, mean, std, skew, kurt, max]"""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    norm = float(np.sqrt(np.sum(x * x)))
    mean = float(np.mean(x))
    std = float(np.std(x))
    skew = float(stats.skew(x)) if std > 1e-12 else 0.0
    kurt = float(stats.kurtosis(x)) if std > 1e-12 else 0.0
    mx = float(np.max(np.abs(x)))
    return [norm, mean, std, skew, kurt, mx]


def features_1phase(v):
    """单相波形 → 48 维特征字典（键为无相位后缀的基名）"""
    v = np.asarray(v, dtype=float)
    v = v - np.mean(v)  # 去直流，与时域统计口径对齐（训练数据 mean_t 量级提示已中心化处理）
    out = {}
    # 时域 6
    tvals = _six_stats(v)
    for b, val in zip(TIME_BASES, tvals):
        out[b] = val
    # 频域 6：单边幅值谱
    spec = np.abs(np.fft.rfft(v))
    fvals = _six_stats(spec)
    for b, val in zip(FREQ_BASES, fvals):
        out[b] = val
    # 小波 db4 level5：[cA5, cD5, cD4, cD3, cD2, cD1]
    try:
        coeffs = pywt.wavedec(v, "db4", level=5)
    except Exception:
        coeffs = pywt.wavedec(v, "db4", level=4)
    # 建立名 -> 系数
    n = len(coeffs)  # level+1
    sub = {}
    sub["a5"] = coeffs[0]
    # cD_k 对应 coeffs[n - k]
    for k in range(1, n):
        sub[f"cd{k}"] = coeffs[n - k]
    # 按 WAVE_BASENAMES 顺序（先 norm 组，再 mean 组...）
    for st_i, st in enumerate(WAVE_STATS):
        for sb in WAVE_SUBBANDS:
            key = f"{st}_{sb}_db4"
            c = sub.get(sb)
            if c is None or c.size == 0:
                out[key] = 0.0
            else:
                s = _six_stats(c)
                out[key] = s[st_i]
    return out


def features_3phase(va, vb, vc):
    """三相波形 → 144 维字典，键为 model_meta 中的全名（带 _A/_B/_C）"""
    out = {}
    for ph, w in zip("ABC", (va, vb, vc)):
        f = features_1phase(w)
        for k, val in f.items():
            out[f"{k}_{ph}"] = val
    return out


def feature_order():
    """返回 144 维列名，顺序与 model_meta.json 一致"""
    return [f"{b}_{ph}" for ph in "ABC" for b in PHASE48]


# ----------------------------- OpenDSS 电路 -----------------------------
CIRCUIT_DSS = r"""
clear
Set DefaultBaseFrequency=50
New Circuit.GridModel basekv=0.4 pu=1.0 phases=3 bus1=swbus.1.2.3.0 angle=0
! 等值电源内阻 + 中性点接地（四线制，保证单相接地故障有电流通路）
New Reactor.Rs bus1=swbus.1.2.3.0 bus2=g0.1.2.3.0 phases=3 R=0.002 X=0.008
New Reactor.GND bus1=g0.0 bus2=0 phases=1 R=0.0001 X=0.0

! ---- 串联馈线：g0 -> z1 -> z2 -> z3 -> z4（4 个区段级联，四线制）----
! zone 1=城区主干(近端) 2=工业园区 3=沿海支线 4=山区末端(远端)
New Line.S1 bus1=g0.1.2.3.0 bus2=z1bus.1.2.3.0 phases=3 length=0.5 units=km r1=0.30 x1=0.35 r0=0.50 x0=1.40 c1=1.0e-8 c0=1.0e-8
New Line.S2 bus1=z1bus.1.2.3.0 bus2=z2bus.1.2.3.0 phases=3 length=0.7 units=km r1=0.28 x1=0.33 r0=0.48 x0=1.35 c1=1.0e-8 c0=1.0e-8
New Line.S3 bus1=z2bus.1.2.3.0 bus2=z3bus.1.2.3.0 phases=3 length=1.0 units=km r1=0.34 x1=0.40 r0=0.55 x0=1.55 c1=1.0e-8 c0=1.0e-8
New Line.S4 bus1=z3bus.1.2.3.0 bus2=z4bus.1.2.3.0 phases=3 length=1.5 units=km r1=0.42 x1=0.48 r0=0.65 x0=1.70 c1=1.0e-8 c0=1.0e-8

! 各区段母线负荷（三相带中性线）
New Load.Z1L bus1=z1bus.1.2.3.0 phases=3 kV=0.4 kW=120 pf=0.92
New Load.Z2L bus1=z2bus.1.2.3.0 phases=3 kV=0.4 kW=180 pf=0.90
New Load.Z3L bus1=z3bus.1.2.3.0 phases=3 kV=0.4 kW=90  pf=0.91
New Load.Z4L bus1=z4bus.1.2.3.0 phases=3 kV=0.4 kW=60  pf=0.88

Set VoltageBases=[0.4]
CalcVoltageBases
Solve
"""

# 每个 zone 对应的观测/故障节点
ZONE_BUS = {1: "z1bus", 2: "z2bus", 3: "z3bus", 4: "z4bus"}

# 11 类故障 → 一组连接。每条连接 (p, q)：p,q ∈ {A,B,C} 或 'G'(接地)。
# 每个连接单独建一个单相 Fault 对象，避免 OpenDSS 多相接 Bus2=0 时只短接首相的问题。
PHASE_NODE = {"A": 1, "B": 2, "C": 3}
FAULT_CONNECTIONS = {
    "AG":   [("A", "G")],
    "BG":   [("B", "G")],
    "CG":   [("C", "G")],
    "AB":   [("A", "B")],
    "BC":   [("B", "C")],
    "AC":   [("A", "C")],
    "ABG":  [("A", "B"), ("A", "G")],
    "BCG":  [("B", "C"), ("B", "G")],
    "ACG":  [("A", "C"), ("A", "G")],
    "ABC":  [("A", "B"), ("B", "C")],
    "ABCG": [("A", "B"), ("B", "C"), ("A", "G")],
}


class SimEngine:
    def __init__(self):
        import opendssdirect as dss
        self.dss = dss
        self._compiled = False
        self._fault_on = None  # (zone, ftype, R) or None
        self._jit = None       # 三相小幅随机游走（标幺偏移），让正常电压有真实波动
        self._baseline = None  # {zone: 健康标称三相电压}，用于判定受影响程度

    def _run_script(self, text):
        """逐行执行 DSS 脚本（Text.Command 一次只接受一条命令）"""
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("!"):
                continue
            self.dss.Text.Command(s)

    # ---- 电路 ----
    def compile(self):
        self.dss.Text.Command("clear")
        self._run_script(CIRCUIT_DSS)
        self._compiled = True
        self._fault_on = None
        self._jit = None
        # 记录各区段健康标称电压，作为“受影响”判定基线
        self._solve_snapshot()
        self._baseline = {
            str(z): self.bus_voltage_polar(b)[0].copy()
            for z, b in ZONE_BUS.items()
        }
        return True

    def _solve_snapshot(self):
        self.dss.Text.Command("Set Mode=SnapShot")
        self.dss.Text.Command("Solve")
        # 收敛检查
        conv = self.dss.Solution.Converged()
        return conv

    # ---- 取数 ----
    def bus_voltage_polar(self, busname):
        """返回 (mag_abc, angle_abc)，单位 kV / 度"""
        self.dss.Circuit.SetActiveBus(busname)
        va = self.dss.Bus.VMagAngle()
        # va: [magA, angA, magB, angB, magC, angC]（节点相数可能为1或3）
        mags = []
        angs = []
        for i in range(0, len(va), 2):
            mags.append(va[i])
            angs.append(va[i + 1])
        # 补全三相
        while len(mags) < 3:
            mags.append(0.0)
            angs.append(0.0)
        return np.array(mags[:3]), np.array(angs[:3])

    @staticmethod
    def synthesize_wave(mag, angle_deg, n=256, cycles=3, noise=0.004, harm=0.015):
        """
        从相量合成时域波形（标幺值，以 mag 最大值归一）。
        mag: 三相幅值 kV；angle_deg: 三相相角 度
        加少量高斯噪声与 3/5 次谐波，使波形统计特征接近真实录波。
        """
        mag = np.asarray(mag, dtype=float)
        base = np.max(mag) if np.max(mag) > 0 else 1.0
        mag_pu = mag / base
        ang = np.deg2rad(np.asarray(angle_deg, dtype=float))
        t = np.linspace(0, cycles, n, endpoint=False)  # cycles 个周期采样点
        waves = []
        rng = np.random.default_rng()
        for m, a in zip(mag_pu, ang):
            v = np.sqrt(2) * m * np.sin(2 * np.pi * t + a)
            # 谐波畸变（故障时更明显，这里给统一基底）
            v = v + harm * np.sin(2 * np.pi * 3 * t + a * 0.5)
            v = v + harm * 0.6 * np.sin(2 * np.pi * 5 * t + a * 0.7)
            v = v + rng.normal(0, noise, n)
            waves.append(v)
        return waves

    def _step_jitter(self, k=3):
        """每帧推进一次小幅随机游走（限制 ±0.8%），模拟系统电压的自然波动"""
        if self._jit is None or len(self._jit) != k:
            self._jit = np.zeros(k)
        self._jit = self._jit + np.random.normal(0, 0.0022, k)
        self._jit = np.clip(self._jit, -0.012, 0.012)
        return self._jit

    def _zones_display(self, jit):
        """一次求解后读取全部区段电压，并相对健康基线计算跌落 → 判定是否受故障影响"""
        out = {}
        for z, b in ZONE_BUS.items():
            mag, _ = self.bus_voltage_polar(b)
            mag = np.asarray(mag, dtype=float)
            if jit is not None and len(jit) == len(mag):
                mag = mag * (1.0 + jit)
            key = str(z)
            base = self._baseline.get(key) if self._baseline else None
            drop = 0.0
            if base is not None and len(base) == len(mag):
                bavg = float(np.mean(base))
                navg = float(np.mean(mag))
                if bavg > 1e-6:
                    drop = max(0.0, (bavg - navg) / bavg)
            out[key] = {
                "mag": [round(float(x), 3) for x in mag],
                "drop": round(drop, 4),
                "affected": drop >= 0.05,  # 三相平均电压跌落 ≥5% 视为受故障影响
            }
        return out

    def observe(self, zone, n=256):
        """取指定区段观测点三相波形 → 144 维特征 dict + 相量信息 + 全区段电压"""
        if not self._compiled:
            self.compile()
        ok = self._solve_snapshot()
        bus = ZONE_BUS.get(int(zone), "z1bus")
        mag_raw, ang = self.bus_voltage_polar(bus)
        mag_raw = np.asarray(mag_raw, dtype=float)
        jit = self._step_jitter(len(mag_raw))
        # 特征用“未扰动相量”合成，保持与训练口径一致，避免波动抬高故障概率造成误报；
        # 显示用 mag 叠加小幅扰动，让读数与看板有真实的小幅波动
        va, vb, vc = self.synthesize_wave(mag_raw, ang, n=n)
        mag = mag_raw * (1.0 + jit)
        feats = features_3phase(va, vb, vc)
        return {
            "features": feats,
            "mag": mag.tolist(),
            "angle": ang.tolist(),
            "bus": bus,
            "converged": bool(ok),
            "wave": {"A": va.tolist(), "B": vb.tolist(), "C": vc.tolist()},
            "zones": self._zones_display(jit),
        }

    # ---- 故障注入 ----
    def _disable_all_faults(self):
        """禁用当前电路中所有 Fsim* 故障对象（忽略不存在错误）"""
        dss = self.dss
        try:
            names = dss.Circuit.AllElementNames() or []
        except Exception:
            names = []
        for full in names:
            if full.lower().startswith("fault.fsim"):
                nm = full.split(".", 1)[1]
                try:
                    dss.Text.Command(f"Fault.{nm}.Enabled=False")
                except Exception:
                    pass

    def inject_fault(self, zone, ftype, R=0.01):
        """在指定区段注入故障（覆盖旧故障）。每条连接单独建一个单相 Fault。"""
        if not self._compiled:
            self.compile()
        self._disable_all_faults()
        bus = ZONE_BUS.get(int(zone), "z1bus")
        conns = FAULT_CONNECTIONS.get(ftype)
        if not conns:
            return False
        dss = self.dss
        for p, q in conns:
            self._fault_seq = getattr(self, "_fault_seq", 0) + 1
            fname = f"Fsim{self._fault_seq}"
            pn = PHASE_NODE[p]
            if q == "G":
                dss.Text.Command(f"New Fault.{fname} Bus1={bus}.{pn} Bus2=0 Phases=1 R={R}")
            else:
                qn = PHASE_NODE[q]
                dss.Text.Command(f"New Fault.{fname} Bus1={bus}.{pn} Bus2={bus}.{qn} Phases=1 R={R}")
        self._solve_snapshot()
        self._fault_on = (int(zone), ftype, float(R))
        return self.dss.Solution.Converged()

    def clear_fault(self):
        if self._compiled:
            self._disable_all_faults()
            self.dss.Text.Command("Solve")
        self._fault_on = None

    def status(self):
        return {"fault": self._fault_on, "compiled": self._compiled}
