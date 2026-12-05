const GRADE_TEXT = {
  green: "绿灯 · 可直接采用",
  yellow: "黄灯 · 建议人工复核",
  red: "红灯 · 建议拦截",
};

const GRADE_SHORT = { green: "绿", yellow: "黄", red: "红" };
const GRADE_COLOR = { green: "#34d399", yellow: "#fbbf24", red: "#f87171" };

/* ============================================================ 明暗主题 */
const THEME_KEY = "gridmodel-theme";

function currentTheme() {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem(THEME_KEY, theme); } catch (e) { /* 忽略 */ }
  const label = document.getElementById("theme-label");
  if (label) label.textContent = theme === "light" ? "日间" : "夜间";
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", theme === "light" ? "#f3f3f0" : "#101114");
}

function toggleTheme() {
  applyTheme(currentTheme() === "light" ? "dark" : "light");
}

const state = {
  view: "overview",
  overview: null,
  cases: [],
  filtered: [],
  page: 1,
  size: 10,
  grade: "all",
  lastResult: null,
  scene: null,
  geo: null,
  topology: null,
  history: [],
  frame: 0,
  playing: false,
  timer: null,
  evidence: null,
  adviceToken: 0,
  config: null,
  reviewCase: null,
  live: { running: false, pollTimer: null, latest: null, audioCtx: null,
          faultStreak: 0, normalStreak: 0, alarmActive: false },
};

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);
}

function list(value) {
  return Array.isArray(value) ? value : [];
}

function metricCards(items) {
  return items.map(([label, value, color = ""]) => `
    <div class="metric-card"><span>${esc(label)}</span><b${color ? ` style="color:${color}"` : ""}>${esc(value)}</b></div>`).join("");
}

function pct(v, digits = 1) {
  return (Number(v) * 100).toFixed(digits) + "%";
}

function gradeClass(g) {
  return g === "green" ? "grade-green" : g === "yellow" ? "grade-yellow" : "grade-red";
}

function gradeColor(g) {
  return GRADE_COLOR[g] || "#94a3b8";
}

async function getJSON(url, timeoutMs = 12000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(url, { cache: "no-store", signal: ctrl.signal });
    if (!r.ok) throw new Error(`${url} -> ${r.status}`);
    return r.json();
  } finally {
    clearTimeout(timer);
  }
}

async function postJSON(url, body, timeoutMs = 60000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
      signal: ctrl.signal,
    });
    if (!r.ok) throw new Error(`${url} -> ${r.status}`);
    return r.json();
  } finally {
    clearTimeout(timer);
  }
}

let toastTimer = null;
function toast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

/* ============================================================ 导航 */
function switchView(name) {
  state.view = name;
  $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  if (name === "scene") {
    ensureScene().then(() => {
      if (state.live.running && state.live.latest) {
        syncSceneLive(state.live.latest);
      } else if (state.lastResult) {
        syncScene(state.lastResult);
      }
    });
  }
  if (name === "geo") {
    ensureGeo().then(() => {
      if (state.live.latest) syncGeoFrame(state.live.latest);
    });
  }
  if (name === "judge") {
    loadJudgeStatus().catch(() => {});
    if (!judgeTimer) {
      judgeTimer = setInterval(() => {
        if (state.view === "judge") loadJudgeStatus().catch(() => {});
      }, 3000);
    }
  }
  if (name === "backtest") setTimeout(drawBacktestChart, 40);
  if (name === "evidence") {
    loadEvidence().then(() => setTimeout(redrawEvidenceCharts, 40));
  }
  if (name === "operations") {
    loadOperations().catch((e) => toast("运维数据加载失败：" + e.message));
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

/* ============================================================ 总览 */
function renderKpis(o) {
  const avgRisk = o.zones.length
    ? o.zones.reduce((s, z) => s + z.risk, 0) / o.zones.length
    : 0;
  const cards = [
    {
      label: '故障类型识别 <span class="tip" data-tip="综合“判得准”和“找得全”的得分，越接近 1 越好。">macro-F1</span>',
      value: pct(o.type_f1),
      sub: `准确率 ${pct(o.type_acc)} · 11 类故障`,
    },
    {
      label: '故障区段定位 <span class="tip" data-tip="判断故障落在哪一个区段，同样是综合得分。">macro-F1</span>',
      value: pct(o.zone_f1),
      sub: `准确率 ${pct(o.zone_acc)} · 4 个区段`,
    },
    {
      label: '可信度校准误差 <span class="tip" data-tip="衡量“说的把握”和“实际正确率”相差多少，越小越可信。">ECE</span>',
      value: pct(o.ece, 2),
      sub: `校准前 ${pct(o.ece_before, 2)} · 温度 ${o.temperature}`,
    },
    {
      label: '错误拦截率 <span class="tip" data-tip="所有判断错误的样本中，有多少被红灯提前拦下。">红灯拦截</span>',
      value: pct(o.capture_rate),
      sub: `证据冲突率 ${pct(o.conflict_rate)}`,
    },
    {
      label: '数据健康度 <span class="tip" data-tip="公开仿真数据的完整性与一致性评分。">质量分</span>',
      value: o.data_health.score.toFixed(1),
      sub: `缺失率 ${pct(o.data_health.missing_rate, 2)}`,
    },
    {
      label: '平均环境风险 <span class="tip" data-tip="由湿度、雷暴日、污秽等级、海拔与覆冰折算，越高越需要复核。">风险指数</span>',
      value: avgRisk.toFixed(1),
      sub: `${o.scenario.name} · 4 个区段`,
    },
  ];
  $("#kpis").innerHTML = cards
    .map(
      (c) => `
    <div class="kpi">
      <div class="label">${c.label}</div>
      <div class="value">${c.value}</div>
      <div class="sub">${c.sub}</div>
    </div>`
    )
    .join("");
}

function renderDonut(o) {
  const total = o.grades.green + o.grades.yellow + o.grades.red || 1;
  const g = (o.grades.green / total) * 100;
  const y = (o.grades.yellow / total) * 100;
  const r = (o.grades.red / total) * 100;
  $("#donut").style.background =
    `conic-gradient(#34d399 0 ${g}%, #fbbf24 ${g}% ${g + y}%, #f87171 ${g + y}% ${g + y + r}%)`;
  $("#donut-total").textContent = total;
  $("#legend").innerHTML = [
    ["green", "绿色 · 高可信", o.grades.green, g],
    ["yellow", "黄色 · 待复核", o.grades.yellow, y],
    ["red", "红色 · 建议拦截", o.grades.red, r],
  ]
    .map(
      ([k, name, n, p]) => `
    <div class="item">
      <span class="swatch" style="background:${gradeColor(k)}"></span>
      ${name} <b>${n}</b> 条 · ${p.toFixed(1)}%
    </div>`
    )
    .join("");
}

function renderBars(o) {
  const entries = Object.entries(o.per_class).sort((a, b) => b[1] - a[1]);
  $("#bars").innerHTML = entries
    .map(([k, v]) => {
      const color = v >= 0.9 ? "#34d399" : v >= 0.7 ? "#22d3ee" : v >= 0.5 ? "#fbbf24" : "#f87171";
      return `
      <div class="bar-row">
        <span class="name">${k}</span>
        <span class="track"><span class="fill" style="width:${v * 100}%;background:${color}"></span></span>
        <span class="val">${pct(v)}</span>
      </div>`;
    })
    .join("");
}

function sparkline(trend, color) {
  if (!trend || !trend.length) return "";
  const w = 100;
  const h = 26;
  const xs = trend.map((_, i) => (i / Math.max(1, trend.length - 1)) * w);
  const ys = trend.map((t) => h - Math.min(1, t.red_rate) * (h - 4) - 2);
  const d = xs.map((x, i) => `${i ? "L" : "M"}${x.toFixed(1)},${ys[i].toFixed(1)}`).join(" ");
  return `<svg class="zone-spark" viewBox="0 0 100 26" preserveAspectRatio="none"><path d="${d}" fill="none" stroke="${color}" stroke-width="1.6"/></svg>`;
}

function renderZoneHealth(data) {
  const scenario = data.scenario;
  $("#zone-health").innerHTML = data.zones
    .map((z) => {
      const riskColor = z.risk >= 80 ? "#f87171" : z.risk >= 65 ? "#fbbf24" : "#34d399";
      const map = state.topology?.zones?.find((x) => x.id === z.zone);
      const env = map ? map.env : {};
      return `
      <div class="zone-card">
        <div class="zc-head">
          <b>${z.zone} 号 · ${z.name}</b>
          <span class="tag" style="color:${riskColor};border-color:${riskColor}55">风险 ${z.risk}</span>
        </div>
        <div class="zc-sub">${env.pollution || ""} · 湿度 ${env.humidity ?? "-"}% · 雷暴 ${env.thunder_days ?? "-"} 天 · 光伏 ${env.pv != null ? Math.round(env.pv * 100) + "%" : "-"}</div>
        <div class="risk-bar"><span style="width:${z.risk}%;background:${riskColor}"></span></div>
        <div class="zc-metrics">
          <span>红灯率<b style="color:#fca5a5">${pct(z.red_rate)}</b></span>
          <span>识别准确率<b>${pct(z.accuracy)}</b></span>
          <span>下游用户<b>${map ? map.impact.users : z.users}</b></span>
        </div>
        ${sparkline(z.trend, riskColor)}
        <div class="zc-sub">${z.trend.length ? "近 30 条滚动红灯率趋势 · " + scenario : "样本不足 30 条，暂无趋势"}</div>
      </div>`;
    })
    .join("");
}

async function loadOverview() {
  const o = await getJSON("/api/overview");
  state.overview = o;
  renderKpis(o);
  renderDonut(o);
  renderBars(o);
  $("#env-pill").textContent = o.scenario.name;
  const zh = await getJSON("/api/zone-health");
  renderZoneHealth(zh);
}

/* ============================================================ 样本库 */
async function loadCases() {
  const data = await getJSON("/api/cases?grade=all&page=1&size=500");
  state.cases = data.items;
  applyFilter();
}

function applyFilter() {
  state.filtered =
    state.grade === "all" ? state.cases.slice() : state.cases.filter((c) => c.grade === state.grade);
  state.page = 1;
  renderTable();
}

function renderTable() {
  const start = (state.page - 1) * state.size;
  const items = state.filtered.slice(start, start + state.size);
  $("#case-body").innerHTML = items
    .map(
      (c) => `
    <tr data-id="${c.case_id}">
      <td class="mono">#${c.case_id}</td>
      <td>${c.true}</td>
      <td>${c.pred}</td>
      <td>${c.zone} 号</td>
      <td>${pct(c.confidence, 0)}</td>
      <td><span class="grade-pill ${gradeClass(c.grade)}">${GRADE_SHORT[c.grade]}</span></td>
    </tr>`
    )
    .join("");
  $$("#case-body tr").forEach((tr) => {
    tr.addEventListener("click", () => openCase(Number(tr.dataset.id)));
  });
  const pages = Math.max(1, Math.ceil(state.filtered.length / state.size));
  $("#page-info").textContent = `${state.page} / ${pages}`;
  $("#prev").disabled = state.page <= 1;
  $("#next").disabled = state.page >= pages;
}

async function openCase(cid) {
  try {
    const c = await getJSON(`/api/case/${cid}`);
    state.lastResult = c;
    renderResult(c);
    loadAttribution(cid);
    loadSimilar(cid);
    loadAdvice(c);
    syncScene(c);
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (e) {
    toast("读取样本失败：" + e.message);
  }
}

/* ============================================================ 研判结果 */
function gaugeHtml(conf, grade) {
  const r = 56;
  const c = 2 * Math.PI * r;
  const offset = c * (1 - Math.max(0, Math.min(1, conf)));
  return `
    <div class="gauge">
      <svg width="132" height="132">
        <circle cx="66" cy="66" r="${r}" stroke="rgba(255,255,255,0.07)" stroke-width="9" fill="none"/>
        <circle cx="66" cy="66" r="${r}" stroke="${gradeColor(grade)}" stroke-width="9" fill="none"
          stroke-linecap="round" stroke-dasharray="${c}" stroke-dashoffset="${offset}"
          style="transition: stroke-dashoffset .8s ease, stroke .4s ease"/>
      </svg>
      <div class="gauge-text"><b style="color:${gradeColor(grade)}">${(conf * 100).toFixed(0)}%</b><span>模型置信度</span></div>
    </div>`;
}

function checkHtml(ck) {
  const st = { pass: "通过", warn: "存疑", fail: "不通过" }[ck.status] || ck.status;
  return `
    <div class="check ${ck.status}">
      <div class="check-head"><span>${ck.name}</span><span class="st ${ck.status}">${st}</span></div>
      <div class="check-note">${ck.note}</div>
    </div>`;
}

function renderResult(r) {
  const d = r.domains || {};
  const checks = r.checks || [];
  const probs = (r.top3 || [])
    .map(
      (p) => `
    <div class="prob-row">
      <span class="name">${p.label}</span>
      <span class="track"><span class="fill" style="width:${Math.min(100, p.p * 100)}%"></span></span>
      <span class="pct">${pct(p.p)}</span>
    </div>`
    )
    .join("");
  const anomaly = r.anomaly && r.anomaly.type !== "none" ? r.anomaly : null;
  const anomalyBlock = anomaly
    ? `<div class="evidence" style="border-left-color:${GRADE_COLOR.yellow}">
         <b style="color:#fcd34d">注入异常：${anomaly.name}</b> · 数据质量 ${anomaly.quality} 分
         ${anomaly.affected_text.length ? "｜" + anomaly.affected_text.join("；") : ""}
         <br/>受影响特征 ${anomaly.affected_count} 项：${anomaly.affected_features.slice(0, 6).join("、")}${anomaly.affected_count > 6 ? " …" : ""}
       </div>`
    : `<div class="evidence" style="border-left-color:${GRADE_COLOR.green}">
         <b style="color:#6ee7b7">对照组：未注入现场异常</b> · 数据质量 ${r.anomaly ? r.anomaly.quality : 100} 分
       </div>`;
  const delta = r.delta
    ? `<div class="result-meta" style="margin-top:6px">
         <span>注入前 <b>${r.base ? r.base.grade_cn || GRADE_TEXT[r.base.grade] : "-"}</b></span>
         <span>当前 <b style="color:${gradeColor(r.grade)}">${GRADE_TEXT[r.grade]}</b></span>
         <span>可信度变化 <b>${r.delta.confidence > 0 ? "+" : ""}${(r.delta.confidence * 100).toFixed(1)} pt</b></span>
       </div>`
    : "";

  $("#sim-stage").innerHTML = `
    <div class="result">
      <div class="result-top">
        ${gaugeHtml(r.confidence, r.grade)}
        <div class="result-info">
          <span class="grade-pill ${gradeClass(r.grade)}">${GRADE_TEXT[r.grade]}</span>
          <h3>${r.pred} · ${r.zone} 号区段（${r.zone_name || ""}）</h3>
          <div class="result-meta">
            <span>样本编号 <b>#${r.case_id ?? "-"}</b></span>
            <span>真实类型 <b>${r.true || r.true_type || "-"}</b></span>
            <span>上报位置 <b>${r.true_zone ?? "-"} 号</b></span>
            <span>故障电阻 <b>${r.resistance != null ? r.resistance + " Ω" : "-"}</b></span>
            <span>环境工况 <b>${r.scenario ? r.scenario.name : "-"}</b></span>
            ${r.ood ? `<span>分布检测 <b style="color:${r.ood.is_ood ? "#fca5a5" : "#6ee7b7"}">${r.ood.is_ood ? "分布外样本" : "分布内"}</b></span>` : ""}
            ${r.latency_ms != null ? `<span>本次推理 <b>${Number(r.latency_ms).toFixed(1)} ms</b></span>` : ""}
            <span class="tip" data-tip="模型输出概率分布的分散程度，越大越不确定。">困惑度 <b>${r.entropy ?? "-"}</b></span>
          </div>
          ${delta}
        </div>
      </div>
      <div class="domain-row">
        ${["time", "freq", "wave"]
          .map(
            (k, i) => `
          <div class="domain ${d[k] === r.pred ? "ok" : "bad"}">
            <span>${["时域证据", "频域证据", "小波证据"][i]}</span><b>${d[k] || "-"}</b>
          </div>`
          )
          .join("")}
      </div>
      <div class="checks">${checks.map(checkHtml).join("")}</div>
      ${anomalyBlock}
      <div class="evidence">${r.evidence || ""}</div>
      <div class="prob-list">${probs}</div>
    </div>`;

  $("#panel-attribution").innerHTML = '<div class="placeholder">正在计算证据归因…</div>';
  $("#panel-similar").innerHTML = '<div class="placeholder">正在检索相似案例…</div>';
  renderImpact(r);
  // 设备信息 / GIS 选中跟随当前预测的故障区段（不依赖三维场景是否已构建）
  if (r.zone != null) selectTopologyZone(Number(r.zone));
  updateHeaderPill();
}

function updateHeaderPill() {
  const pill = $("#api-pill");
  if (state.config && state.config.has_key) {
    pill.innerHTML = '<i class="dot"></i> DeepSeek 已接入';
  } else {
    pill.innerHTML = '<i class="dot yellow"></i> 离线规则模式';
  }
}

/* ============================================================ 归因/相似/建议 */
async function loadAttribution(cid) {
  try {
    const a = await getJSON(`/api/attribution/${cid}`);
    const max = Math.max(...a.items.map((x) => Math.abs(x.delta)), 0.0001);
    $("#panel-attribution").innerHTML =
      `<div class="hint inline" style="margin-bottom:10px">以“移除该特征组后结论概率的变化”衡量贡献，正值支持当前结论，负值说明该组特征在削弱结论。</div>` +
      a.items
        .map((it) => {
          const pos = it.delta >= 0;
          const color = pos ? "var(--accent)" : "var(--danger)";
          const w = (Math.abs(it.delta) / max) * 100;
          return `
        <div class="attr-row">
          <div>
            <div class="attr-label">${it.feature}</div>
            <div class="attr-bar"><span style="width:${w.toFixed(1)}%;background:${color}"></span></div>
          </div>
          <div class="attr-val" style="color:${color}">${pos ? "+" : ""}${(it.delta * 100).toFixed(1)} pt</div>
        </div>`;
        })
        .join("");
  } catch (e) {
    $("#panel-attribution").innerHTML = '<div class="placeholder">归因计算失败</div>';
  }
}

async function loadSimilar(cid) {
  try {
    const s = await getJSON(`/api/similar/${cid}`);
    $("#panel-similar").innerHTML =
      `<div class="hint inline" style="margin-bottom:10px">在 144 维特征空间中距离最近的 ${s.items.length} 条历史样本，可作为现场判断参照。</div>` +
      s.items
        .map(
          (it) => `
      <div class="similar-item" data-id="${it.case_id}">
        <div>
          <b>#${it.case_id}</b> · ${it.true} → 判为 ${it.pred}
          <div class="s-sub">${it.zone} 号区段 · 可信度 ${pct(it.confidence, 0)} · 距离 ${it.distance}${it.same ? " · 同类型" : ""}</div>
        </div>
        <span class="grade-pill ${gradeClass(it.grade)}">${GRADE_SHORT[it.grade]}</span>
      </div>`
        )
        .join("");
    $$("#panel-similar .similar-item").forEach((el) =>
      el.addEventListener("click", () => openCase(Number(el.dataset.id)))
    );
  } catch (e) {
    $("#panel-similar").innerHTML = '<div class="placeholder">相似案例检索失败</div>';
  }
}

async function loadAdvice(r) {
  const token = ++state.adviceToken;
  $("#advice-source").textContent = "";
  $("#panel-advice").innerHTML = '<div class="advice-loading">正在生成处置建议…</div>';
  try {
    const a = await postJSON("/api/advice", {
      case_id: r.case_id,
      pred: r.pred,
      zone: r.zone,
      confidence: r.confidence,
      grade: r.grade,
      anomaly: r.anomaly ? r.anomaly.type : "none",
      scenario: r.scenario ? r.scenario.key : "normal",
      checks: r.checks,
    });
    if (token !== state.adviceToken) return;
    const op = a.operation || {};
    const transfer = op.transfer || {};
    const repairs = list(a.repair_steps);
    const isolation = list(op.isolation_steps);
    $("#advice-source").textContent = a.fallback ? "本地规则建议" : "DeepSeek";
    $("#panel-advice").innerHTML = `
      <div class="advice-summary">${esc(a.summary)}</div>
      <h4>诊断与现场处置</h4>
      <ol class="advice-list">${list(a.actions).map((x) => `<li>${esc(x)}</li>`).join("")}</ol>
      <div class="operation-decision ${op.trusted ? "allowed" : "blocked"}">
        <b>${op.trusted ? "可申请条件式隔离" : "暂缓隔离上游电源"}</b>
        <p>${esc(op.upstream_action || "请先人工复核故障结论")}</p>
        <span>${esc(op.voltage || "-")} · ${esc(op.breaker || "上游断路器待核对")}</span>
      </div>
      <h4>具体检修步骤</h4>
      <ol class="advice-list repair-list">${repairs.map((x) => `<li>${esc(x)}</li>`).join("")}</ol>
      <h4>隔离操作边界</h4>
      <ol class="advice-list">${isolation.map((x) => `<li>${esc(x)}</li>`).join("")}</ol>
      <div class="transfer-box ${transfer.allowed ? "allowed" : ""}">
        <b>联络转供：${transfer.allowed ? "隔离后可申请" : "当前不建议"}</b>
        <p>${esc(transfer.text || "需调度核算转供路径与容量")}</p>
      </div>
      <div class="spare-parts"><b>建议备件</b><div>${list(a.spare_parts).map((x) => `<span>${esc(x)}</span>`).join("")}</div></div>
      <div class="cautions">${list(a.cautions).map((x) => `<div class="caution">${esc(x)}</div>`).join("")}</div>
      <div class="advice-meta">风险等级 ${esc(a.risk_level || "-")} · 来源 ${esc(a.fallback ? "本地模板（网络不可用时自动兜底）" : a.model || "deepseek")}${a.latency_ms ? " · " + Number(a.latency_ms).toFixed(0) + " ms" : ""}</div>`;
  } catch (e) {
    if (token !== state.adviceToken) return;
    $("#panel-advice").innerHTML = '<div class="placeholder">处置建议生成失败，可稍后重试</div>';
  }
}

function renderImpact(r) {
  const imp = r.impact;
  const wrap = $("#impact-list");
  if (!wrap) return;
  if (!imp) {
    wrap.innerHTML = '<div class="placeholder">研判后展示下游区段与受影响用户</div>';
    return;
  }
  wrap.innerHTML = `
    <div class="impact-zone"><span>故障区段</span><b>${imp.zone} 号 · ${imp.zone_name}</b></div>
    ${imp.downstream
      .map(
        (d, i) =>
          `<div class="impact-zone"><span>下游 ${i + 1}</span><b>${d} 号 · ${imp.downstream_names[i]}</b></div>`
      )
      .join("")}
    <div class="impact-zone"><span>预估受影响用户</span><b>${imp.users} 户</b></div>
    <div class="impact-zone"><span>关联设备</span><b>${imp.devices.length} 台</b></div>`;
}

/* ============================================================ 模拟/修复/工单 */
async function simulate() {
  const btn = $("#btn-run");
  btn.disabled = true;
  btn.textContent = "分析中…";
  $("#panel-attribution").innerHTML = '<div class="placeholder">等待研判结果…</div>';
  $("#panel-similar").innerHTML = '<div class="placeholder">等待研判结果…</div>';
  $("#panel-advice").innerHTML = '<div class="placeholder">等待研判结果…</div>';
  $("#advice-source").textContent = "";
  $("#sim-stage").innerHTML = `
    <div class="sim-empty">
      <div class="radar"><span></span></div>
      <p>正在读取告警信号，执行电气 / 空间 / 环境三元校核…</p>
      <div class="loading-bar"><i></i></div>
    </div>`;
  try {
    const body = {
      fault_type: $("#sel-type").value,
      zone: $("#sel-zone").value,
      anomaly: $("#sel-anomaly").value,
      intensity: Number($("#rng-intensity").value) / 100,
    };
    const r = await postJSON("/api/simulate", body);
    state.lastResult = r;
    renderResult(r);
    loadAttribution(r.case_id);
    loadSimilar(r.case_id);
    loadAdvice(r);
    syncScene(r);
    if (r.delta && r.delta.dropped) {
      toast(`异常注入生效：${r.delta.grade}，数据质量 ${r.anomaly.quality} 分`);
    } else {
      toast("研判完成");
    }
  } catch (e) {
    $("#sim-stage").innerHTML = `<div class="sim-empty"><p>研判失败：${e.message}</p></div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = "模拟故障并研判";
  }
}

async function repair() {
  const r = state.lastResult;
  if (!r || !r.case_id) {
    toast("请先生成一条研判结果");
    return;
  }
  const btn = $("#btn-repair");
  btn.disabled = true;
  btn.textContent = "修复中…";
  try {
    const out = await postJSON("/api/repair", { case_id: r.case_id });
    state.lastResult = out;
    renderResult(out);
    loadAttribution(out.case_id);
    loadSimilar(out.case_id);
    loadAdvice(out);
    syncScene(out);
    toast("已剔除注入异常，使用原始量测重新研判");
  } catch (e) {
    toast("修复失败：" + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "修复异常";
  }
}

async function renderWorkorderFrom(url) {
  try {
    const d = await getJSON(url);
    const c = d.case;
    const checkRows = (c.checks || [])
      .map(
        (ck) =>
          `<tr><td>${ck.name}</td><td>${ck.status === "pass" ? "通过" : ck.status === "warn" ? "存疑" : "不通过"}</td><td>${ck.note}</td></tr>`
      )
      .join("");
    const attrRows = (d.attribution || [])
      .map((a) => `<tr><td>${a.feature}</td><td>${a.delta >= 0 ? "支持结论" : "削弱结论"}</td><td>${(a.delta * 100).toFixed(1)} pt</td></tr>`)
      .join("");
    const simRows = (d.similar || [])
      .map((s) => `<tr><td>#${s.case_id}</td><td>${s.true}</td><td>${s.pred}</td><td>${s.zone} 号</td><td>${(s.confidence * 100).toFixed(1)}%</td></tr>`)
      .join("");
    const op = d.operation || {};
    $("#print-root").innerHTML = `
      <div class="print-doc">
        <h1>配网故障可信度研判工单</h1>
        <div class="p-sub">工单编号 ${d.order_no} · 生成时间 ${d.created_at}<br/>模型版本 ${esc(d.versions?.model || "-")} · 数据版本 ${esc(d.versions?.data || "-")}</div>
        <h2>一、故障基本信息</h2>
        <table>
          <tr><th>样本编号</th><td>#${c.case_id ?? "实时仿真"}</td><th>故障类型</th><td>${c.pred}</td></tr>
          <tr><th>故障区段</th><td>${c.zone} 号（${c.zone_name}）</td><th>综合可信度</th><td>${(c.confidence * 100).toFixed(1)}%</td></tr>
          <tr><th>可信等级</th><td>${GRADE_TEXT[c.grade]}</td><th>环境工况</th><td>${c.scenario ? c.scenario.name : "-"}</td></tr>
          <tr><th>上报位置</th><td>${c.true_zone} 号</td><th>故障电阻</th><td>${c.resistance} Ω</td></tr>
        </table>
        <h2>二、三元校核结论</h2>
        <table><tr><th>校核维度</th><th>结论</th><th>说明</th></tr>${checkRows}</table>
        <h2>三、证据链</h2>
        <table><tr><td style="line-height:1.8">${c.evidence}</td></tr></table>
        <h2>四、关键特征归因</h2>
        <table><tr><th>特征组</th><th>方向</th><th>影响</th></tr>${attrRows}</table>
        <h2>五、相似历史案例</h2>
        <table><tr><th>编号</th><th>真实类型</th><th>模型判断</th><th>区段</th><th>可信度</th></tr>${simRows}</table>
        <h2>六、影响范围</h2>
        <table>
          <tr><th>受影响区段</th><td>${c.impact.downstream.length ? c.impact.downstream_names.join("、") : "无下游区段"}</td></tr>
          <tr><th>预估用户数</th><td>${c.impact.users} 户</td></tr>
          <tr><th>关联设备</th><td>${c.impact.devices.join("、")}</td></tr>
        </table>
        <h2>七、上游隔离与转供方案</h2>
        <table>
          <tr><th>上游电源结论</th><td>${esc(op.upstream_action || "需人工复核")}</td></tr>
          <tr><th>电压 / 断路器</th><td>${esc(op.voltage || "-")} / ${esc(op.breaker || "-")}</td></tr>
          <tr><th>隔离步骤</th><td><ol>${list(op.isolation_steps).map((x) => `<li>${esc(x)}</li>`).join("")}</ol></td></tr>
          <tr><th>联络转供</th><td>${esc(op.transfer?.text || "需调度核算")}</td></tr>
        </table>
        <h2>八、检修步骤与备品备件</h2>
        <table>
          <tr><th>检修步骤</th><td><ol>${list(op.repair_steps).map((x) => `<li>${esc(x)}</li>`).join("")}</ol></td></tr>
          <tr><th>建议备件</th><td>${list(op.spare_parts).map(esc).join("、") || "按现场缺陷配置"}</td></tr>
          <tr><th>安全联锁</th><td>${list(op.safety).map(esc).join("；")}</td></tr>
        </table>
        <div class="p-sign"><span>研判人：____________</span><span>复核人：____________</span><span>调度批准：____________</span></div>
        <div class="p-note">说明：本工单由《电盾明鉴》可信度评估引擎自动生成，已写入本地审计日志。基于公开仿真数据与注入扰动，仅用于辅助决策；任何停电、隔离、转供与送电均须执行工作票/操作票并经调度批准。</div>
      </div>`;
    window.print();
  } catch (e) {
    toast("工单生成失败：" + e.message);
  }
}

function exportWorkorder() {
  const r = state.lastResult;
  if (!r || !r.case_id) {
    toast("请先生成一条研判结果");
    return;
  }
  renderWorkorderFrom(`/api/workorder/${r.case_id}`);
}

function exportLiveWorkorder() {
  if (!state.live.alarmActive) {
    toast("当前未检测到故障，无法导出工单");
    return;
  }
  renderWorkorderFrom("/api/sim/workorder");
}

/* ============================================================ 实时证据归因 */
async function liveAttribution() {
  const box = $("#live-attr");
  if (!box) return;
  try {
    const a = await getJSON("/api/sim/attribution");
    const items = a.items || [];
    if (!items.length) {
      toast("暂无归因数据，请先启动仿真");
      box.hidden = true;
      return;
    }
    const max = Math.max(...items.map((x) => Math.abs(x.delta)), 0.0001);
    const head = a.available
      ? `实时归因：模型判断为 <b>${esc(a.detected || a.pred)}</b>，基线置信度 ${(a.baseline * 100).toFixed(1)}%。`
      : `当前为正常工况，以下为类型模型对当前特征的解释（参考）。`;
    box.innerHTML =
      `<div class="hint inline" style="margin-bottom:10px">${head}以“移除该特征组后结论概率的变化”衡量贡献：正值支持结论，负值削弱结论。</div>` +
      items
        .map((it) => {
          const pos = it.delta >= 0;
          const color = pos ? "var(--accent)" : "var(--danger)";
          const w = (Math.abs(it.delta) / max) * 100;
          return `
        <div class="attr-row">
          <div>
            <div class="attr-label">${it.feature}</div>
            <div class="attr-bar"><span style="width:${w.toFixed(1)}%;background:${color}"></span></div>
          </div>
          <div class="attr-val" style="color:${color}">${pos ? "+" : ""}${(it.delta * 100).toFixed(1)} pt</div>
        </div>`;
        })
        .join("");
    box.hidden = false;
    box.scrollIntoView({ behavior: "smooth", block: "nearest" });
    if (!a.available) toast("当前未检测到故障，归因结果仅供参考");
  } catch (e) {
    toast("归因计算失败：" + e.message);
  }
}

/* ============================================================ 三维场景 */
let scenePromise = null;
async function ensureScene() {
  if (state.scene) return state.scene;
  // 并发调用（轮询会在场景未就绪时连续触发）只创建一次，避免多个 canvas 叠加
  if (scenePromise) return scenePromise;
  const container = $("#scene-container");
  if (!container) return null;
  scenePromise = (async () => {
    try {
      container.querySelectorAll("canvas").forEach((c) => c.remove());
      const loading = container.querySelector(".scene-loading");
      const mod = await import("./scene3d.js");
      state.scene = mod.createScene(container, { onSelect: handleDeviceSelect });
      if (loading) loading.remove();
      if (state.lastResult) syncScene(state.lastResult);
      return state.scene;
    } catch (e) {
      container.innerHTML = `<div class="scene-error">三维场景加载失败：${e.message}<br/>其它功能不受影响，可返回总览继续演示。</div>`;
      return null;
    }
  })();
  return scenePromise;
}

/* ============================================================ GIS 地理态势 */
let geoPromise = null;
let judgeTimer = null;
async function ensureGeo() {
  if (state.geo) return state.geo;
  if (geoPromise) return geoPromise;
  const container = $("#geo-container");
  if (!container) return null;
  geoPromise = (async () => {
    try {
      container.querySelectorAll("canvas").forEach((c) => c.remove());
      const mod = await import("./geo3d.js");
      state.geo = mod.createGeoScene(container);
      return state.geo;
    } catch (e) {
      container.innerHTML = `<div class="scene-error">地理态势加载失败：${e.message}</div>`;
      return null;
    }
  })();
  return geoPromise;
}

function syncGeoFrame(payload) {
  if (!state.geo || !payload) return;
  const isFrame = !!payload.infer;
  const inf = isFrame ? payload.infer : {};
  const latest = state.live.latest || {};
  state.geo.setState({
    alarm: !!state.live.alarmActive,
    infer: inf,
    zones: (isFrame ? payload.zones : latest.zones) || {},
    mag: (isFrame ? payload.mag : latest.mag) || [],
    measloc: (isFrame ? payload.measloc : latest.measloc) || 0,
  });
}

function syncScene(r) {
  if (!state.scene || !r) return;
  // 三维始终标出“模型预测的故障点”，颜色与标注仅表示该预测的可信度
  state.scene.setZoneGrade(r.zone, r.grade);
  state.scene.setFault(r.zone, true, r.grade);
  renderImpact(r);
}

function handleDeviceSelect(info) {
  const zoneId = Number(info.zone);
  const zone = state.topology?.zones?.find((z) => z.id === zoneId);
  $("#device-info").innerHTML = `
    <div class="device-kv">
      <span>设备编号</span><b>${info.id || "未知设备"}</b>
      <span>设备类型</span><b>${info.type || "配电设备"}</b>
      <span>所在区段</span><b>${zone ? `${zone.id} 号 · ${zone.name}` : "未分配区段"}</b>
      <span>所在馈线</span><b>${zone ? zone.feeder : "-"}</b>
      <span>环境风险</span><b>${zone ? zone.risk : "-"}</b>
      <span>下游用户</span><b>${zone ? `${zone.impact.users} 户` : "-"}</b>
    </div>`;
  $("#env-profile").innerHTML = zone
    ? `<div class="device-kv">
        <span>海拔</span><b>${zone.env.altitude} m</b>
        <span>年均湿度</span><b>${zone.env.humidity}%</b>
        <span>污秽等级</span><b>${zone.env.pollution}</b>
        <span>雷暴日</span><b>${zone.env.thunder_days} 天</b>
        <span>覆冰</span><b>${zone.env.icing}</b>
        <span>光伏渗透</span><b>${Math.round(zone.env.pv * 100)}%</b>
      </div>`
    : '<div class="placeholder">暂无环境数据</div>';
}

/* ============================================================ 回测 */
async function initBacktest() {
  const data = await getJSON("/api/history");
  state.history = data.frames;
  $("#bt-slider").max = String(state.history.length - 1);
  setFrame(0);
  drawBacktestChart();
}

function setFrame(i) {
  if (!state.history.length) return;
  state.frame = Math.max(0, Math.min(state.history.length - 1, i));
  const f = state.history[state.frame];
  const upto = state.history.slice(0, state.frame + 1);
  const correct = upto.filter((x) => x.correct).length;
  const errs = upto.filter((x) => !x.correct);
  const captured = errs.filter((x) => x.grade === "red").length;
  const counts = { green: 0, yellow: 0, red: 0 };
  upto.forEach((x) => (counts[x.grade] += 1));
  $("#bt-slider").value = String(state.frame);
  $("#bt-stats").innerHTML = `
    <div class="bt-stat"><div class="k">当前帧</div><div class="v">${state.frame + 1} / ${state.history.length}</div></div>
    <div class="bt-stat"><div class="k">样本编号</div><div class="v mono">#${f.case_id}</div></div>
    <div class="bt-stat"><div class="k">真实 → 判断</div><div class="v">${f.true} → ${f.pred}</div></div>
    <div class="bt-stat"><div class="k">可信度</div><div class="v" style="color:${gradeColor(f.grade)}">${pct(f.confidence, 0)}</div></div>
    <div class="bt-stat"><div class="k">累计准确率</div><div class="v">${pct(correct / upto.length)}</div></div>
    <div class="bt-stat"><div class="k">错误拦截率</div><div class="v">${errs.length ? pct(captured / errs.length) : "-"}</div></div>`;
  $("#bt-frame").innerHTML = `
    <span>等级 <b style="color:${gradeColor(f.grade)}">${GRADE_TEXT[f.grade]}</b></span>
    <span>区段 <b>${f.zone} 号</b></span>
    <span>三元校核 <b>${f.checks.map((c) => (c === "pass" ? "✓" : c === "warn" ? "!" : "✕")).join(" ")}</b></span>
    <span>累计分布 <b style="color:#6ee7b7">绿 ${counts.green}</b> / <b style="color:#fcd34d">黄 ${counts.yellow}</b> / <b style="color:#fca5a5">红 ${counts.red}</b></span>`;
  drawBacktestChart();
}

function togglePlay() {
  if (state.playing) {
    clearInterval(state.timer);
    state.playing = false;
    $("#bt-play").textContent = "播放";
    return;
  }
  if (state.frame >= state.history.length - 1) setFrame(0);
  state.playing = true;
  $("#bt-play").textContent = "暂停";
  const speed = Number($("#bt-speed").value);
  state.timer = setInterval(() => {
    if (state.frame >= state.history.length - 1) {
      clearInterval(state.timer);
      state.playing = false;
      $("#bt-play").textContent = "播放";
      toast("回测结束");
      return;
    }
    setFrame(state.frame + 1);
  }, 520 / speed);
}

function drawBacktestChart() {
  const canvas = $("#bt-chart");
  if (!canvas || !state.history.length) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 30) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = rect.width;
  const h = rect.height;
  const pad = { l: 44, r: 14, t: 18, b: 26 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  ctx.clearRect(0, 0, w, h);

  const green = state.overview?.thresholds?.green ?? 0.9847;
  const red = 0.05;

  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (ih * i) / 4;
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.fillStyle = "#6f8798";
    ctx.font = "10px Consolas, monospace";
    ctx.fillText((100 - i * 25) + "%", 10, y + 3);
  }

  const n = state.history.length;
  const X = (i) => pad.l + (i / (n - 1 || 1)) * iw;
  const Y = (v) => pad.t + (1 - v) * ih;

  ctx.lineWidth = 1;
  ctx.strokeStyle = "rgba(251,191,36,0.5)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(pad.l, Y(green));
  ctx.lineTo(w - pad.r, Y(green));
  ctx.stroke();
  ctx.strokeStyle = "rgba(248,113,113,0.5)";
  ctx.beginPath();
  ctx.moveTo(pad.l, Y(red));
  ctx.lineTo(w - pad.r, Y(red));
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.lineWidth = 1.2;
  ctx.strokeStyle = "rgba(34,211,238,0.65)";
  ctx.beginPath();
  state.history.forEach(function (f, i) {
    const x = X(i);
    const y = Y(f.confidence);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  state.history.forEach(function (f, i) {
    if (f.grade === "red") {
      ctx.fillStyle = "rgba(248,113,113,0.85)";
      ctx.beginPath();
      ctx.arc(X(i), Y(f.confidence), 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
  });

  const cx = X(state.frame);
  ctx.strokeStyle = "rgba(45,212,191,0.85)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx, pad.t);
  ctx.lineTo(cx, h - pad.b);
  ctx.stroke();
  ctx.fillStyle = "#2dd4bf";
  ctx.beginPath();
  ctx.arc(cx, Y(state.history[state.frame].confidence), 4, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#6f8798";
  ctx.font = "10px Consolas, monospace";
  ctx.fillText("置信度", pad.l + 4, pad.t + 8);
  ctx.fillText("#" + state.history[0].case_id, pad.l, h - 8);
  ctx.fillText("#" + state.history[n - 1].case_id, w - pad.r - 42, h - 8);
}

/* ============================================================ 可信证据 */
function drawChart(canvas, cfg) {
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 60) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const w = rect.width;
  const h = rect.height;
  const pad = { l: 46, r: 16, t: 30, b: 32 };
  const iw = w - pad.l - pad.r;
  const ih = h - pad.t - pad.b;
  ctx.clearRect(0, 0, w, h);

  const xs = cfg.series.flatMap((s) => s.points.map((p) => p.x));
  const ys = cfg.series.flatMap((s) => s.points.map((p) => p.y));
  const xMin = cfg.xMin ?? Math.min(...xs);
  const xMax = cfg.xMax ?? Math.max(...xs);
  const yMin = cfg.yMin ?? 0;
  const yMax = cfg.yMax ?? 1;
  const X = (v) => pad.l + ((v - xMin) / (xMax - xMin || 1)) * iw;
  const Y = (v) => pad.t + (1 - (v - yMin) / (yMax - yMin || 1)) * ih;

  for (let i = 0; i <= 4; i++) {
    const yv = yMin + ((yMax - yMin) * i) / 4;
    const y = Y(yv);
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(w - pad.r, y);
    ctx.stroke();
    ctx.fillStyle = "#6f8798";
    ctx.font = "10px Consolas, monospace";
    ctx.fillText(cfg.yFmt ? cfg.yFmt(yv) : yv.toFixed(1), 8, y + 3);
  }
  for (let i = 0; i <= 4; i++) {
    const xv = xMin + ((xMax - xMin) * i) / 4;
    const x = X(xv);
    ctx.fillStyle = "#6f8798";
    ctx.font = "10px Consolas, monospace";
    ctx.fillText(cfg.xFmt ? cfg.xFmt(xv) : xv.toFixed(1), x - 12, h - 10);
  }

  if (cfg.diagonal) {
    ctx.strokeStyle = "rgba(148,163,184,0.35)";
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(X(yMin), Y(yMin));
    ctx.lineTo(X(yMax), Y(yMax));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  cfg.series.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.setLineDash(s.dash || []);
    ctx.beginPath();
    s.points.forEach((p, i) => {
      if (i === 0) ctx.moveTo(X(p.x), Y(p.y));
      else ctx.lineTo(X(p.x), Y(p.y));
    });
    ctx.stroke();
    ctx.setLineDash([]);
    s.points.forEach((p) => {
      ctx.fillStyle = s.color;
      ctx.beginPath();
      ctx.arc(X(p.x), Y(p.y), 2.6, 0, Math.PI * 2);
      ctx.fill();
    });
  });

  ctx.font = "11px 'Microsoft YaHei', sans-serif";
  let lx = pad.l + 4;
  cfg.series.forEach((s) => {
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, 8, 9, 9);
    ctx.fillStyle = "#9fb6c7";
    ctx.fillText(s.name, lx + 14, 17);
    lx += ctx.measureText(s.name).width + 30;
  });

  if (cfg.vertical) {
    ctx.strokeStyle = "rgba(45,212,191,0.75)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(X(cfg.vertical), pad.t);
    ctx.lineTo(X(cfg.vertical), h - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

async function loadEvidence() {
  if (!state.evidence) {
    state.evidence = await getJSON("/api/evidence");
  }
  redrawEvidenceCharts();
  const e = state.evidence;
  const o = state.overview || await getJSON("/api/overview");
  state.overview = o;
  $("#ev-summary").innerHTML = `
    <div class="panel-head"><h2>校准、分布检测与推理性能</h2><span class="tag">${e.ece.samples} 条测试样本</span></div>
    <div class="ev-kpis">
      <div class="ev-kpi"><span class="hint inline">校准前 ECE</span><b>${(e.ece.before * 100).toFixed(2)}%</b></div>
      <div class="ev-kpi"><span class="hint inline">校准后 ECE</span><b style="color:#6ee7b7">${(e.ece.after * 100).toFixed(2)}%</b></div>
      <div class="ev-kpi"><span class="hint inline">温度系数</span><b>${e.ece.temperature}</b></div>
      <div class="ev-kpi"><span class="hint inline">OOD 检出 AUROC</span><b>${pct(o.ood?.auroc || 0, 2)}</b></div>
      <div class="ev-kpi"><span class="hint inline">测试集分布外样本</span><b style="color:#fcd34d">${o.ood?.count ?? 0} 条</b></div>
      <div class="ev-kpi"><span class="hint inline">批量推理平均延迟</span><b>${Number(o.latency_ms || 0).toFixed(2)} ms</b></div>
      <div class="ev-kpi"><span class="hint inline">模型版本</span><b class="version-text">${esc(o.versions?.model || "-")}</b></div>
      <div class="ev-kpi"><span class="hint inline">数据版本</span><b class="version-text">${esc(o.versions?.data || "-")}</b></div>
    </div>`;
}

function redrawEvidenceCharts() {
  const e = state.evidence;
  if (!e) return;
  drawChart($("#ev-reliability"), {
    series: [
      {
        name: "校准前",
        color: "#fbbf24",
        dash: [5, 4],
        points: e.reliability_raw.map((p) => ({ x: p.confidence, y: p.accuracy })),
      },
      {
        name: "校准后",
        color: "#22d3ee",
        points: e.reliability_cal.map((p) => ({ x: p.confidence, y: p.accuracy })),
      },
    ],
    xMin: 0,
    xMax: 1,
    yMin: 0,
    yMax: 1,
    diagonal: true,
    xFmt: (v) => (v * 100).toFixed(0) + "%",
    yFmt: (v) => (v * 100).toFixed(0) + "%",
  });
  $("#ev-rel-note").textContent = e.notes.reliability;

  drawChart($("#ev-coverage"), {
    series: [
      {
        name: "采信准确率",
        color: "#34d399",
        points: e.risk_coverage.map((p) => ({ x: p.coverage, y: p.accuracy })),
      },
    ],
    xMin: 0.1,
    xMax: 1,
    yMin: 0,
    yMax: 1,
    xFmt: (v) => (v * 100).toFixed(0) + "%",
    yFmt: (v) => (v * 100).toFixed(0) + "%",
  });
  $("#ev-cov-note").textContent = e.notes.risk_coverage;

  drawChart($("#ev-sensitivity"), {
    series: [
      {
        name: "平均可信度",
        color: "#f87171",
        points: e.sensitivity.map((p) => ({ x: p.intensity, y: p.confidence })),
      },
      {
        name: "高可信占比",
        color: "#22d3ee",
        dash: [4, 3],
        points: e.sensitivity.map((p) => ({ x: p.intensity, y: p.high_trust_ratio })),
      },
    ],
    xMin: 0,
    xMax: 0.3,
    yMin: 0,
    yMax: 1,
    xFmt: (v) => (v * 100).toFixed(0) + "%",
    yFmt: (v) => (v * 100).toFixed(0) + "%",
  });
  $("#ev-sens-note").textContent = e.notes.sensitivity;
}

/* ============================================================ 健康体检 */
async function runHealthcheck() {
  const input = $("#health-file");
  const file = input.files && input.files[0];
  if (!file) {
    toast("请先选择 CSV 文件");
    return;
  }
  const btn = $("#btn-healthcheck");
  btn.disabled = true;
  btn.textContent = "体检中…";
  $("#health-report").innerHTML = '<div class="placeholder">正在检查数据质量并执行批量推理…</div>';
  try {
    const form = new FormData();
    form.append("file", file);
    const resp = await fetch("/api/healthcheck", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.message || `HTTP ${resp.status}`);
    const r = data.report;
    $("#health-report").innerHTML = `
      <div class="report-title"><b>${esc(data.file_name)}</b><span>${esc(data.created_at)} · ${esc(data.privacy)}</span></div>
      <div class="metric-strip">
        ${metricCards([
          ["体检行数", `${r.rows}${r.truncated ? "（已截断）" : ""}`],
          ["缺失 / 非法单元格", r.missing_cells, r.missing_cells ? "#fcd34d" : "#6ee7b7"],
          ["重复特征行", r.duplicate_rows, r.duplicate_rows ? "#fcd34d" : "#6ee7b7"],
          ["分布外样本", r.ood_count, r.ood_count ? "#fca5a5" : "#6ee7b7"],
          ["识别准确率", r.accuracy == null ? "无标签" : pct(r.accuracy), "#22d3ee"],
          ["红 / 黄 / 绿", `${r.grades.red} / ${r.grades.yellow} / ${r.grades.green}`],
        ])}
      </div>
      <div class="evidence">${esc(r.recommendation)}</div>
      <div class="advice-meta">模型 ${esc(data.versions?.model)} · 数据 ${esc(data.versions?.data)}</div>`;
    $("#health-body").innerHTML = data.items.map((x) => `
      <tr>
        <td>${x.row}</td><td class="mono">${esc(x.case_id)}</td>
        <td>${esc(x.true || "无标签")} / <b>${esc(x.pred)}</b></td>
        <td>${x.zone} 号</td><td>${pct(x.confidence)}</td><td>${Number(x.data_quality).toFixed(0)}</td>
        <td><span class="grade-pill ${gradeClass(x.grade)}">${GRADE_SHORT[x.grade]}</span>${x.is_ood ? '<span class="ood-badge">OOD</span>' : ""}</td>
        <td>${esc(x.issues.length ? x.issues.join("；") : "未发现高风险问题")}</td>
      </tr>`).join("");
    toast(`体检完成：${r.rows} 行，发现 ${r.ood_count} 条分布外样本`);
  } catch (e) {
    $("#health-report").innerHTML = `<div class="placeholder">体检失败：${esc(e.message)}</div>`;
    toast("体检失败：" + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "上传并体检";
  }
}

/* ============================================================ 告警归并与人工复核 */
async function loadOperations() {
  await Promise.all([loadIncidents(), loadReviews(), loadWoFeedback()]);
}

async function loadWoFeedback() {
  const data = await getJSON("/api/sim/workorder/feedback/list");
  const s = data.stats || {};
  $("#wo-feedback-stats").innerHTML = metricCards([
    ["累计反馈", s.total || 0],
    ["确认正确", s.confirm || 0, "#6ee7b7"],
    ["判定错误", s.misreport || 0, "#fca5a5"],
    ["确认修复", s.repair || 0, "#2dd4bf"],
  ]);
  $("#wo-feedback-list").innerHTML = data.items.length ? data.items.map((x) => {
    const repair = x.action === "repair";
    const ok = x.action === "confirm";
    const color = repair ? "#2dd4bf" : ok ? "#6ee7b7" : "#fca5a5";
    const label = repair ? "确认修复" : ok ? "确认派单" : "标记误报";
    const detail = repair
      ? `${x.zone || "?"} 号 · ${x.pred || "-"} 已清除`
      : ok
        ? `${x.zone} 号 · ${x.pred || "-"}`
        : `模型 ${x.zone} 号/${x.pred || "-"} → 纠正 ${x.corrected_zone || "?"} 号${x.corrected_type ? " / " + x.corrected_type : ""}`;
    const photo = x.photo
      ? `<a class="wo-photo" href="/api/sim/workorder/photo/${encodeURIComponent(x.photo)}" target="_blank" rel="noopener"><img src="/api/sim/workorder/photo/${encodeURIComponent(x.photo)}" alt="现场照片" /></a>`
      : "";
    return `<div class="review-record">${photo}<b style="color:${color}">${label} · 工单 ${esc(x.order_no || "-")}</b><span>${esc(x.ts)} · ${esc(x.actor || "现场人员")} · ${esc(detail)}</span></div>`;
  }).join("") : '<div class="placeholder">暂无现场反馈</div>';
}

async function loadIncidents() {
  const data = await getJSON("/api/incidents");
  const s = data.summary;
  $("#incident-summary").innerHTML = metricCards([
    ["原始告警", s.raw_alarms],
    ["归并事件", s.incidents, "#22d3ee"],
    ["告警压缩率", pct(s.compression_rate), "#6ee7b7"],
    ["P1 待复核", s.p1, s.p1 ? "#fca5a5" : "#6ee7b7"],
    ["未复核事件", s.unreviewed, "#fcd34d"],
  ]);
  $("#incident-body").innerHTML = data.items.map((x) => `
    <tr data-case-id="${x.case_id}" tabindex="0" title="点击选择该事件进行复核">
      <td><span class="grade-pill ${gradeClass(x.grade)}">${esc(x.priority)}</span></td>
      <td>${x.zone} 号 · ${esc(x.zone_name)}</td><td><b>${esc(x.pred)}</b></td>
      <td>${x.count} 条</td><td>${x.red} / ${x.yellow} / ${x.green}</td>
      <td>${pct(x.avg_confidence)}</td><td>${x.reviewed ? "已留痕" : "待复核"}</td>
      <td><button class="ghost-btn small-btn" data-review-case="${x.case_id}">复核 #${x.case_id}</button></td>
    </tr>`).join("");
  // 选中态按 state.reviewCase 恢复（刷新列表后保留高亮）
  if (state.reviewCase) highlightReviewRow(state.reviewCase.case_id);
}

function highlightReviewRow(cid) {
  $$("#incident-body tr").forEach((tr) =>
    tr.classList.toggle("review-selected", Number(tr.dataset.caseId) === Number(cid))
  );
}

async function selectReviewCase(cid) {
  // 点击即刻给出选中反馈，不等接口返回
  highlightReviewRow(cid);
  try {
    const c = await getJSON(`/api/case/${cid}`);
    state.reviewCase = c;
    $("#review-corrected").value = "";
    $("#review-case").innerHTML = `
      <div><span class="grade-pill ${gradeClass(c.grade)}">${GRADE_TEXT[c.grade]}</span><b>#${c.case_id} · ${esc(c.pred)}</b></div>
      <p>${c.zone} 号区段（${esc(c.zone_name)}） · 模型可信度 ${pct(c.confidence)} · 原始标签 ${esc(c.true)}</p>`;
    $("#review-case").scrollIntoView({ behavior: "smooth", block: "center" });
  } catch (e) {
    toast("读取复核样本失败：" + e.message);
  }
}

async function submitReview(verdict) {
  const c = state.reviewCase;
  if (!c) {
    toast("请先从事件表选择复核样本");
    return;
  }
  const corrected = $("#review-corrected").value;
  if (verdict === "incorrect" && !corrected) {
    toast("判定结论错误时，请选择纠正后的故障类型");
    return;
  }
  try {
    await postJSON("/api/review", {
      case_id: c.case_id,
      verdict,
      corrected_type: corrected,
      reviewer: $("#review-reviewer").value.trim() || "调度员",
      note: $("#review-note").value.trim(),
    });
    $("#review-note").value = "";
    toast("复核结果已留痕");
    await Promise.all([loadIncidents(), loadReviews(), loadAudit()]);
  } catch (e) {
    toast("复核提交失败：" + e.message);
  }
}

async function loadReviews() {
  const data = await getJSON("/api/reviews");
  const s = data.stats;
  $("#review-stats").innerHTML = metricCards([
    ["累计复核", s.total], ["确认正确", s.correct, "#6ee7b7"],
    ["纠正错误", s.incorrect, "#fca5a5"], ["可导出样本", data.feedback_ready, "#22d3ee"],
  ]);
  $("#review-history").innerHTML = data.items.length ? data.items.slice(0, 8).map((x) => {
    const label = { correct: "正确", incorrect: "错误", uncertain: "待确认" }[x.verdict] || x.verdict;
    return `<div class="review-record"><b>#${x.case_id} · ${esc(x.pred)} · ${label}</b><span>${esc(x.ts)} · ${esc(x.reviewer)}${x.corrected_type ? " · 纠正为 " + esc(x.corrected_type) : ""}</span>${x.note ? `<p>${esc(x.note)}</p>` : ""}</div>`;
  }).join("") : '<div class="placeholder">暂无复核记录</div>';
}

/* ============================================================ 离线 GIS 拓扑 */
function renderGisTopology() {
  if (!state.topology) return;
  const zones = Object.fromEntries(state.topology.zones.map((z) => [z.id, z]));
  const node = (id, x, y) => {
    const z = zones[id];
    return `<g class="gis-node" data-zone="${id}" tabindex="0" role="button" aria-label="选择 ${id} 号区段">
      <title>${id} 号 ${esc(z.name)} · ${esc(z.feeder)}</title>
      <rect x="${x}" y="${y}" width="130" height="66" rx="12"></rect>
      <text class="gis-node-title" x="${x + 65}" y="${y + 27}">${id} 号 · ${esc(z.name)}</text>
      <text class="gis-node-sub" x="${x + 65}" y="${y + 49}">${esc(z.feeder)} · 风险 ${z.risk}</text>
    </g>`;
  };
  $("#gis-topology").innerHTML = `
    <svg viewBox="0 0 850 330" role="img" aria-label="四区段配网单线拓扑图">
      <defs><marker id="gis-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z"></path></marker></defs>
      <path class="gis-line" d="M115 168 L190 168 M320 145 L430 84 M320 191 L430 252"></path>
      <path class="gis-line tie" d="M560 84 L670 145 M560 252 L670 191"></path>
      <g class="gis-source"><rect x="20" y="138" width="95" height="60" rx="10"></rect><text x="67" y="163">10 kV</text><text x="67" y="183">上级母线</text></g>
      ${node(1, 190, 135)}${node(2, 430, 51)}${node(3, 430, 219)}${node(4, 670, 135)}
      <text class="gis-note" x="610" y="70">虚线：联络 / 转供边界</text>
    </svg>`;
  $$("#gis-topology .gis-node").forEach((el) => {
    const choose = () => selectTopologyZone(Number(el.dataset.zone));
    el.addEventListener("click", choose);
    el.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); choose(); }
    });
  });
  selectTopologyZone(1);
}

// 区段代表设备：优先取出线（FDR，故障隔离的关键设备），没有则取区段首台设备
function pickZoneDevice(z) {
  return z.devices.find((id) => typeof id === "string" && id.startsWith("FDR")) || z.devices[0];
}

function selectTopologyZone(zid) {
  const z = state.topology?.zones.find((x) => x.id === zid);
  if (!z) return;
  $$("#gis-topology .gis-node").forEach((el) => el.classList.toggle("selected", Number(el.dataset.zone) === zid));
  const op = z.operation || {};
  $("#topology-detail").innerHTML = `
    <div class="device-kv">
      <span>当前区段</span><b>${z.id} 号 · ${esc(z.name)}</b>
      <span>线路长度</span><b>${z.length_km} km · ${z.users} 户</b>
      <span>上游断路器</span><b>${esc(op.breaker || "-")}</b>
      <span>联络开关</span><b>${esc(op.tie || "-")}</b>
      <span>运行参数</span><b>${esc(op.voltage || "-")} · 负荷 ${op.load_kw ?? "-"} kW</b>
      <span>关联设备</span><b>${z.devices.join("、")}</b>
    </div>`;
  const devId = pickZoneDevice(z);
  const asset = state.topology.devices.find((d) => d.id === devId) || {};
  handleDeviceSelect({ id: devId, zone: z.id, type: asset.type || "配电设备" });
}

/* ============================================================ 设置 */
async function loadConfig() {
  try {
    const cfg = await getJSON("/api/config");
    state.config = cfg;
    $("#inp-model").value = cfg.model || "deepseek-chat";
    $("#key-state").innerHTML = cfg.has_key
      ? `已配置：<b style="color:#6ee7b7">${cfg.masked}</b> · 来源 ${
          cfg.source === "env" ? "环境变量" : "本地配置文件"
        }`
      : `未配置 API Key，将使用<b style="color:#fcd34d">本地规则模板</b>`;
    updateHeaderPill();
  } catch (e) {
    $("#key-state").textContent = "读取配置失败";
  }
}

async function saveConfig() {
  try {
    const body = { model: $("#inp-model").value.trim() || "deepseek-chat" };
    const key = $("#inp-key").value.trim();
    if (key) body.api_key = key;
    const cfg = await postJSON("/api/config", body);
    state.config = cfg;
    $("#inp-key").value = "";
    $("#key-state").innerHTML = cfg.has_key
      ? `已配置：<b style="color:#6ee7b7">${cfg.masked}</b> · 来源 ${
          cfg.source === "env" ? "环境变量" : "本地配置文件"
        }`
      : "未配置 API Key，将使用本地规则模板";
    updateHeaderPill();
    toast("配置已保存");
  } catch (e) {
    toast("保存失败：" + e.message);
  }
}

async function testKey() {
  const btn = $("#btn-test-key");
  btn.disabled = true;
  btn.textContent = "测试中…";
  try {
    const r = await postJSON("/api/config/test", {});
    toast(r.ok ? `连接正常 · ${r.latency_ms} ms` : `连接失败：${r.message}`);
  } catch (e) {
    toast("连接失败：" + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "测试连接";
  }
}

async function loadEnv() {
  const e = await getJSON("/api/environment");
  $("#env-cards").innerHTML = e.scenarios
    .map(
      (s) => `
    <div class="env-card ${s.key === e.current ? "active" : ""}" data-key="${s.key}">
      <b><span class="env-dot" style="background:${s.key === e.current ? "var(--accent)" : "var(--text-3)"}"></span>${s.name}</b>
      <p>${s.desc}</p>
    </div>`
    )
    .join("");
  $$("#env-cards .env-card").forEach((el) =>
    el.addEventListener("click", () => setEnv(el.dataset.key))
  );
}

async function setEnv(key) {
  try {
    await postJSON("/api/environment", { scenario: key });
    await loadEnv();
    await loadOverview();
    await loadTopology();
    await loadCases();
    renderTable();
    if (state.history.length) {
      const h = await getJSON("/api/history");
      state.history = h.frames;
      setFrame(Math.min(state.frame, state.history.length - 1));
    }
    toast("环境工况已切换，三色分布已更新");
  } catch (e) {
    toast("切换失败：" + e.message);
  }
}

async function loadAudit() {
  const data = await getJSON("/api/audit");
  $("#audit-body").innerHTML = data.items
    .slice(0, 40)
    .map((it) => {
      const detail = typeof it.detail === "string" ? it.detail : JSON.stringify(it.detail);
      return `<tr style="cursor:default"><td class="mono">${it.ts}</td><td>${it.kind}</td><td style="color:#8aa0b2">${detail}</td></tr>`;
    })
    .join("");
}

async function loadTopology() {
  state.topology = await getJSON("/api/topology");
  renderGisTopology();
  const corrected = $("#review-corrected");
  if (corrected && corrected.options.length <= 1) {
    Object.keys(state.overview?.per_class || {}).forEach((type) => {
      const option = document.createElement("option");
      option.value = type;
      option.textContent = type;
      corrected.appendChild(option);
    });
  }
  const th = state.overview?.thresholds;
  if (th) {
    $("#threshold-info").innerHTML = `
      <div class="ti">绿灯阈值（校准后置信度）<b>${pct(th.green, 2)}</b></div>
      <div class="ti">红灯阈值（原始置信度）<b>≤ ${pct(th.red, 2)}</b></div>
      <div class="ti">证据规则<b style="font-size:12px;line-height:1.7">三域不一致、空间不连通、环境不契合均触发降级</b></div>`;
  }
}

/* ============================================================ 事件绑定 */
function bindEvents() {
  $$(".tabs button").forEach((b) =>
    b.addEventListener("click", () => switchView(b.dataset.view))
  );
  $("#theme-toggle").addEventListener("click", toggleTheme);
  $("#btn-logout").addEventListener("click", function () {
    try {
      sessionStorage.removeItem("gm-auth");
      localStorage.removeItem("gm-auth");
    } catch (e) { /* 忽略 */ }
    location.replace("/login.html");
  });

  $("#btn-run").addEventListener("click", simulate);
  $("#btn-repair").addEventListener("click", repair);
  $("#btn-report").addEventListener("click", exportWorkorder);

  $("#rng-intensity").addEventListener("input", (e) => {
    $("#intensity-val").textContent = e.target.value + "%";
  });

  $$("#filters .chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $$("#filters .chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      state.grade = chip.dataset.grade;
      applyFilter();
    });
  });
  $("#prev").addEventListener("click", () => {
    if (state.page > 1) {
      state.page--;
      renderTable();
    }
  });
  $("#next").addEventListener("click", () => {
    const pages = Math.max(1, Math.ceil(state.filtered.length / state.size));
    if (state.page < pages) {
      state.page++;
      renderTable();
    }
  });

  $$(".scene-tools [data-preset]").forEach((b) =>
    b.addEventListener("click", () => {
      $$(".scene-tools [data-preset]").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      if (state.scene) state.scene.setPreset(b.dataset.preset);
    })
  );
  $("#btn-scene-reset").addEventListener("click", () => {
    if (state.live.running) { liveClear(); return; }   // 仿真运行中：复位 = 清除 OpenDSS 故障
    if (state.scene) state.scene.reset();
  });
  $("#btn-scene-fault").addEventListener("click", async () => {
    if (state.live.running) { liveInject(); return; }  // 仿真运行中：注入 = 向 OpenDSS 注入故障
    if (!state.lastResult) {
      toast("请先在总览页执行一次故障研判");
      switchView("overview");
      return;
    }
    const r = state.lastResult;
    state.scene?.setZoneGrade(r.zone, r.grade);
    state.scene?.setFault(r.zone, true, r.grade);
    state.scene?.focusZone(r.zone);
    renderImpact(r);
    toast(`已在高亮 ${r.zone} 号区段故障点`);
  });

  $("#bt-play").addEventListener("click", togglePlay);
  $("#bt-prev").addEventListener("click", () => {
    if (state.playing) togglePlay();
    setFrame(state.frame - 1);
  });
  $("#bt-next").addEventListener("click", () => {
    if (state.playing) togglePlay();
    setFrame(state.frame + 1);
  });
  $("#bt-speed").addEventListener("change", () => {
    if (state.playing) {
      togglePlay();
      togglePlay();
    }
  });
  $("#bt-slider").addEventListener("input", (e) => {
    if (state.playing) togglePlay();
    setFrame(Number(e.target.value));
  });

  $("#btn-healthcheck").addEventListener("click", runHealthcheck);
  $("#btn-incidents-refresh").addEventListener("click", () =>
    loadOperations().catch((e) => toast("刷新失败：" + e.message)));
  $("#wo-feedback-refresh").addEventListener("click", () =>
    loadWoFeedback().then(() => toast("现场反馈已刷新")).catch((e) => toast(e.message)));
  // 事件委托：整行可点（含行内按钮），不再依赖逐个按钮绑定；tbody 不重建，绑定一次即可
  const incidentBody = $("#incident-body");
  const pickReviewRow = (e) => {
    const tr = e.target.closest("tr[data-case-id]");
    if (tr) selectReviewCase(Number(tr.dataset.caseId));
  };
  incidentBody.addEventListener("click", pickReviewRow);
  incidentBody.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      const tr = e.target.closest("tr[data-case-id]");
      if (tr) { e.preventDefault(); selectReviewCase(Number(tr.dataset.caseId)); }
    }
  });
  $$("[data-verdict]").forEach((btn) =>
    btn.addEventListener("click", () => submitReview(btn.dataset.verdict))
  );

  $("#btn-save-key").addEventListener("click", saveConfig);
  $("#btn-test-key").addEventListener("click", testKey);
  $("#btn-audit-refresh").addEventListener("click", loadAudit);

  // OpenDSS 实时仿真
  $("#live-start").addEventListener("click", liveStart);
  $("#live-stop").addEventListener("click", liveStop);
  $("#live-inject").addEventListener("click", liveInject);
  $("#live-clear").addEventListener("click", liveClear);
  $("#judge-start").addEventListener("click", startJudgeMode);
  $("#judge-stop").addEventListener("click", stopJudgeMode);
  $("#live-attr-btn").addEventListener("click", liveAttribution);
  $("#live-wo").addEventListener("click", exportLiveWorkorder);
  $("#feishu-save").addEventListener("click", saveFeishu);
  $("#feishu-test").addEventListener("click", testFeishu);
  $("#wo-close").addEventListener("click", () => { $("#wo-modal").hidden = true; });
  $("#wo-confirm").addEventListener("click",
    () => submitFeedback("confirm", new URLSearchParams(location.search).get("wo")));
  $("#wo-misreport").addEventListener("click",
    () => submitFeedback("misreport", new URLSearchParams(location.search).get("wo")));
  $("#wo-modal").addEventListener("click", (e) => {
    if (e.target.id === "wo-modal") $("#wo-modal").hidden = true;
  });

  window.addEventListener("resize", () => {
    if (state.view === "backtest") drawBacktestChart();
    if (state.view === "evidence") redrawEvidenceCharts();
  });
}

/* ============================================================ OpenDSS 实时仿真 */
const LIVE_ZONE_NAME = { 1: "城区主干", 2: "工业园区", 3: "沿海支线", 4: "山区末端" };

function setLiveStateTag(text, color) {
  const t = $("#live-state-tag");
  if (!t) return;
  t.textContent = text;
  t.style.background = color || "var(--surface-3)";
  t.style.color = color ? "#fff" : "var(--text-2)";
  t.style.borderColor = color ? "transparent" : "var(--hairline)";
}

function liveBeep(kind) {
  try {
    if (!state.live.audioCtx) state.live.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const ctx = state.live.audioCtx;
    const now = ctx.currentTime;
    [0, 0.18, 0.36].forEach((off, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "square";
      osc.frequency.value = kind === "clear" ? 880 : i === 1 ? 920 : 700;
      gain.gain.setValueAtTime(0.0001, now + off);
      gain.gain.exponentialRampToValueAtTime(0.18, now + off + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + off + 0.14);
      osc.connect(gain).connect(ctx.destination);
      osc.start(now + off);
      osc.stop(now + off + 0.16);
    });
  } catch (e) { /* 音频不可用则静默 */ }
}

function drawLiveWave(wave) {
  const cv = $("#live-canvas");
  if (!cv || !wave) return;
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(71,85,105,0.35)";
  ctx.lineWidth = 1;
  for (let x = 0; x <= W; x += 60) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
  for (let y = 0; y <= H; y += 30) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
  const colors = { A: "#f87171", B: "#34d399", C: "#60a5fa" };
  const mid = H / 2;
  let max = 1;
  ["A", "B", "C"].forEach((ph) => (wave[ph] || []).forEach((v) => { max = Math.max(max, Math.abs(v)); }));
  ["A", "B", "C"].forEach((ph) => {
    const arr = wave[ph] || [];
    if (!arr.length) return;
    ctx.beginPath();
    ctx.strokeStyle = colors[ph];
    ctx.lineWidth = 1.6;
    arr.forEach((v, i) => {
      const x = (i / (arr.length - 1)) * W;
      const y = mid - (v / max) * (mid - 8);
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  ctx.strokeStyle = "rgba(148,163,184,0.5)";
  ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(W, mid); ctx.stroke();
}

function syncSceneLive(payload) {
  if (!state.scene || !payload) return;
  const isFrame = !!payload.infer;
  const inf = isFrame ? payload.infer : payload;
  const latest = state.live.latest || {};
  const mag = isFrame ? payload.mag : latest.mag;
  const measloc = isFrame ? payload.measloc : latest.measloc;
  const zones = (isFrame ? payload.zones : latest.zones) || {};
  const alarm = !!state.live.alarmActive && !!inf.is_fault && inf.zone != null;
  if (alarm) {
    state.scene.setFault(inf.zone, true, inf.grade, { pred: inf.pred, prob: inf.fault_prob });
    state.scene.setAlarm(inf.zone, true);
  } else {
    state.scene.setAlarm(null, false);
    state.scene.setFault(null, false);
  }
  // 区段分级：故障区红、受故障影响区橙、正常区绿
  const gradeMap = {};
  [1, 2, 3, 4].forEach((z) => {
    const zi = zones[z] || zones[String(z)] || {};
    if (alarm && Number(inf.zone) === z) gradeMap[z] = "red";
    else if (zi.affected) gradeMap[z] = "yellow";
    else gradeMap[z] = "green";
  });
  if (state.scene.applyZoneGrades) state.scene.applyZoneGrades(gradeMap);
  else state.scene.setAllGrade("green");
  if (state.scene.updateTelemetry) {
    state.scene.updateTelemetry({ zones, mag, infer: inf, measloc });
  }
  syncGeoFrame({ infer: inf, zones, mag, measloc });
  // 三维场景整屏红色脉冲 + 顶部告警徽标
  const container = $("#scene-container");
  if (container) {
    container.classList.toggle("scene-alarm", alarm);
    let badge = container.querySelector(".scene-alarm-badge");
    if (alarm) {
      if (!badge) {
        badge = document.createElement("div");
        badge.className = "scene-alarm-badge";
        container.appendChild(badge);
      }
      badge.hidden = false;
      badge.textContent = `${inf.pred || "故障"} · ${inf.zone} 号区段${inf.zone_name ? "（" + inf.zone_name + "）" : ""}`;
    } else if (badge) {
      badge.remove();
    }
  }
}

function onLiveFrame(frame) {
  if (!frame) return;
  state.live.latest = frame;
  if (frame.error) {
    $("#live-pred").textContent = "仿真错误";
    $("#live-grade").textContent = frame.error;
    return;
  }
  const inf = frame.infer || {};
  const mag = frame.mag || [];
  const fmt = (v) => (v == null || Number.isNaN(Number(v)) ? "--" : Number(v).toFixed(1));
  $("#v-a").textContent = fmt(mag[0]);
  $("#v-b").textContent = fmt(mag[1]);
  $("#v-c").textContent = fmt(mag[2]);
  const pf = Number(inf.fault_prob) || 0;
  $("#prob-fill").style.width = (pf * 100).toFixed(1) + "%";
  $("#prob-fill").style.background = inf.is_fault ? "var(--danger)" : "var(--ok)";
  $("#prob-val").textContent = (pf * 100).toFixed(1) + "%";

  $("#live-pred").textContent = inf.pred || "-";
  $("#live-pred").style.color = inf.is_fault ? "var(--danger)" : "var(--ok)";
  $("#live-zone-res").textContent = inf.zone != null
    ? `${inf.zone} 号 · ${inf.zone_name || LIVE_ZONE_NAME[inf.zone] || ""}`
    : "全网正常";
  const zmap = frame.zones || {};
  const aff = [];
  [1, 2, 3, 4].forEach((z) => {
    const zi = zmap[z] || zmap[String(z)] || {};
    const isFaultZone = inf.is_fault && Number(inf.zone) === z;
    if (zi.affected && !isFaultZone) aff.push(z);
  });
  const affEl = $("#live-affected");
  if (affEl) {
    affEl.textContent = aff.length ? aff.map((z) => `${z} 号`).join("、") : "无";
    affEl.style.color = aff.length ? "#fb923c" : "#e6f1f6";
  }
  $("#live-grade").textContent = inf.grade_cn || GRADE_TEXT[inf.grade] || "-";
  $("#live-grade").style.color = gradeColor(inf.grade);

  drawLiveWave(frame.wave);

  // 去抖：连续 2 帧同向才确认告警/恢复，避免单帧噪声导致红绿闪烁；
  // 遥测数值与概率条仍每帧实时刷新，3D 着色跟随“确认态”。
  if (inf.is_fault) {
    state.live.faultStreak += 1; state.live.normalStreak = 0;
  } else {
    state.live.normalStreak += 1; state.live.faultStreak = 0;
  }
  if (state.live.faultStreak >= 1) state.live.alarmActive = true;
  else if (state.live.normalStreak >= 2) state.live.alarmActive = false;
  ensureScene().then(() => syncSceneLive(frame));

  const alert = $("#live-alert");
  if (state.live.alarmActive && alert.hidden) {
    $("#live-alert-text").textContent = `${inf.pred} @ ${inf.zone} 号区段（${inf.grade_cn || ""}）`;
    alert.hidden = false;
    setLiveStateTag("故障告警", "var(--danger)");
    liveBeep("alert");
    toast(`实时检测到故障：${inf.pred}（${inf.zone} 号区段）`);
    if (state.view !== "scene") switchView("scene");
  } else if (!state.live.alarmActive && !alert.hidden) {
    alert.hidden = true;
    setLiveStateTag("运行中", "var(--ok)");
    liveBeep("clear");
    toast("故障已清除，系统恢复正常");
  }
}

async function livePoll() {
  try {
    const data = await getJSON("/api/sim/state", 5000);
    if (!data.running) return;
    onLiveFrame(data.frame);
  } catch (e) { /* 单次失败忽略 */ }
}

async function liveStart() {
  try {
    const measloc = Number($("#live-measloc").value) || 1;
    const r = await postJSON("/api/sim/start", { measloc });
    if (!r.ok) throw new Error("后端返回失败");
    state.live.running = true;
    state.live.faultStreak = 0; state.live.normalStreak = 0; state.live.alarmActive = false;
    $("#live-start").disabled = true;
    $("#live-stop").disabled = false;
    setLiveStateTag("启动中…", "var(--warn)");
    await livePoll();
    if (!state.live.pollTimer) state.live.pollTimer = setInterval(livePoll, 1000);
    setLiveStateTag("运行中", "var(--ok)");
    toast("OpenDSS 实时仿真已启动，模型持续自动识别");
    ensureScene();
  } catch (e) {
    toast("启动仿真失败：" + e.message);
  }
}

function resetLivePanel() {
  state.live.latest = null;
  state.live.alarmActive = false;
  ["#v-a", "#v-b", "#v-c"].forEach((s) => {
    const el = $(s);
    if (el) el.textContent = "--";
  });
  const bar = $("#prob-fill");
  if (bar) { bar.style.width = "0%"; bar.style.background = "var(--ok)"; }
  const pv = $("#prob-val");
  if (pv) pv.textContent = "0.0%";
  const pred = $("#live-pred");
  if (pred) { pred.textContent = "-"; pred.style.color = ""; }
  const zone = $("#live-zone-res");
  if (zone) zone.textContent = "全网正常";
  const aff = $("#live-affected");
  if (aff) { aff.textContent = "无"; aff.style.color = "#e6f1f6"; }
  const grade = $("#live-grade");
  if (grade) { grade.textContent = "—"; grade.style.color = ""; }
  $("#live-alert").hidden = true;
  const attrBox = $("#live-attr");
  if (attrBox) { attrBox.hidden = true; attrBox.innerHTML = ""; }
  const cv = $("#live-canvas");
  if (cv) cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
}

function liveStop() {
  state.live.running = false;
  if (state.live.pollTimer) { clearInterval(state.live.pollTimer); state.live.pollTimer = null; }
  postJSON("/api/sim/stop", {}).catch(() => {});
  $("#live-start").disabled = false;
  $("#live-stop").disabled = true;
  setLiveStateTag("已停止", "");
  state.live.faultStreak = 0; state.live.normalStreak = 0; state.live.alarmActive = false;
  resetLivePanel();
  const c = $("#scene-container");
  if (c) {
    c.classList.remove("scene-alarm");
    const b = c.querySelector(".scene-alarm-badge");
    if (b) b.remove();
  }
  ensureScene().then((s) => {
    if (!s) return;
    s.setAlarm && s.setAlarm(null, false);
    s.setFault && s.setFault(null, false);
    s.setAllGrade && s.setAllGrade("green");
  });
  if (state.geo) {
    state.geo.setState({ alarm: false, infer: {}, zones: {}, mag: [], measloc: 0 });
  }
  toast("实时仿真已停止");
}

async function liveInject() {
  try {
    const body = {
      type: $("#live-type").value,
      zone: Number($("#live-zone").value) || 1,
      resistance: Number($("#live-R").value) || 0.02,
    };
    if (!state.live.running) await liveStart();
    const r = await postJSON("/api/sim/inject", body);
    if (!r.ok) throw new Error("后端返回失败");
    onLiveFrame(r.frame);
    toast(`已注入 ${r.type} 故障 @ ${r.zone} 号区段（${r.resistance}Ω），等待模型识别…`);
  } catch (e) {
    toast("注入故障失败：" + e.message);
  }
}

async function liveClear() {
  try {
    const r = await postJSON("/api/sim/clear", {});
    onLiveFrame(r.frame);
    // 清除故障后同步收起证据归因面板，避免残留旧的故障归因
    const attrBox = $("#live-attr");
    if (attrBox) { attrBox.hidden = true; attrBox.innerHTML = ""; }
    toast("已清除故障，模型正在重新评估…");
  } catch (e) {
    toast("清除故障失败：" + e.message);
  }
}

/* ============================================================ 飞书推送与工单回写 */
async function loadFeishuStatus() {
  try {
    const s = await getJSON("/api/feishu/status");
    const tag = $("#feishu-tag");
    if (!tag) return;
    tag.textContent = s.configured ? (s.signed ? "已配置 · 签名" : "已配置") : "未配置";
    tag.style.background = s.configured ? "var(--ok)" : "var(--surface-3)";
    tag.style.color = s.configured ? "#fff" : "var(--text-2)";
    tag.style.borderColor = s.configured ? "transparent" : "var(--hairline)";
    const url = $("#feishu-url");
    if (url && s.webhook_masked) url.placeholder = s.webhook_masked;
  } catch (e) { /* 忽略 */ }
}

async function saveFeishu() {
  const url = ($("#feishu-url").value || "").trim();
  const secret = ($("#feishu-secret").value || "").trim();
  if (!url && !secret) { toast("请填写 Webhook 地址"); return; }
  const body = {};
  if (url) body.webhook = url;
  if (secret) body.secret = secret;
  try {
    await postJSON("/api/feishu/config", body);
    $("#feishu-url").value = "";
    $("#feishu-secret").value = "";
    await loadFeishuStatus();
    toast("飞书配置已保存");
  } catch (e) { toast("保存失败：" + e.message); }
}

async function testFeishu() {
  try {
    const r = await postJSON("/api/feishu/test", {});
    if (r.ok) toast("测试消息已发送，请查看飞书群");
    else toast("发送失败：" + (r.error || "请检查 Webhook 与签名"));
  } catch (e) { toast("发送失败：" + e.message); }
}

function woField(k, v) {
  return `<div><span>${esc(k)}</span><b>${v}</b></div>`;
}

async function openWorkorder(no, act) {
  const modal = $("#wo-modal");
  const body = $("#wo-body");
  modal.hidden = false;
  body.innerHTML = `<div class="hint inline">正在加载工单…</div>`;
  let d;
  try {
    const q = no ? `?no=${encodeURIComponent(no)}` : "";
    d = await getJSON(`/api/sim/workorder/current${q}`);
  } catch (e) {
    body.innerHTML = `<div class="wo-status warn">工单 ${esc(no || "")} 已失效或已恢复，无法查看。</div>`;
    $("#wo-confirm").disabled = true;
    $("#wo-misreport").disabled = true;
    return;
  }
  const w = d.data || {};
  const c = w.case || {};
  const op = w.operation || {};
  const attrs = (w.attribution || []).slice(0, 3);
  const vol = Array.isArray(c.mag) && c.mag.length >= 3
    ? c.mag.map((x) => Number(x).toFixed(1)).join(" / ") + " V" : "—";
  const statusText = d.status === "confirmed" ? "已确认派单"
    : d.status === "misreported" ? "已标记误报" : "待处理：请确认派单或标记误报";
  body.innerHTML = `
    <div class="wo-status ${d.status === "pending" ? "warn" : "ok"}">${statusText} · ${esc(d.order_no)}</div>
    <div class="wo-kv">
      ${woField("故障类型", esc(c.pred))}
      ${woField("定位区段", `${esc(c.zone)} 号 · ${esc(c.zone_name)}`)}
      ${woField("可信等级", esc(c.grade_cn))}
      ${woField("故障概率", `${Math.round(Number(c.fault_prob || 0) * 100)}%`)}
      ${woField("三相电压", vol)}
      ${woField("影响用户", `${(c.impact || {}).users ?? "—"} 户`)}
    </div>
    <div class="hint inline">证据归因 Top3</div>
    <ul style="margin:6px 0 14px;padding-left:18px">${
      attrs.map((a) => `<li>${esc(a.feature)}：${(a.delta * 100).toFixed(1)} pt</li>`).join("") || "<li>—</li>"
    }</ul>
    <div class="hint inline">处置建议</div>
    <p style="margin:6px 0 12px">${esc(op.upstream_action || "—")}</p>
    <div class="hint inline">隔离步骤</div>
    <ol style="margin:6px 0 0;padding-left:18px">${
      (op.isolation_steps || []).map((s) => `<li>${esc(s)}</li>`).join("") || "<li>—</li>"
    }</ol>`;
  const pending = d.status === "pending";
  $("#wo-confirm").disabled = !pending;
  $("#wo-misreport").disabled = !pending;
  if (pending && (act === "confirm" || act === "misreport")) {
    await submitFeedback(act, d.order_no || no);
  }
}

async function submitFeedback(action, no) {
  try {
    const r = await postJSON("/api/sim/workorder/feedback",
      { order_no: no || "", action, actor: "飞书值班员" });
    const st = document.querySelector("#wo-body .wo-status");
    if (st) {
      st.className = "wo-status ok";
      st.textContent = `${action === "confirm" ? "已确认派单" : "已标记误报"} · ${r.record?.order_no || no}`;
    }
    $("#wo-confirm").disabled = true;
    $("#wo-misreport").disabled = true;
    const s = r.stats || {};
    toast(`已回写：${action === "confirm" ? "确认派单" : "标记误报"}（累计确认 ${s.confirm || 0} / 误报 ${s.misreport || 0}）`);
  } catch (e) {
    toast("回写失败：" + e.message);
  }
}

async function handleWorkorderUrl() {
  const p = new URLSearchParams(location.search);
  const no = p.get("wo");
  if (!no) return;
  await openWorkorder(no, p.get("act") || "view");
}

/* ============================================================ 评委互动 */
async function loadJudgeStatus() {
  const j = await getJSON("/api/judge/status");
  const active = !!j.active;
  const online = !!j.online;
  const code = active ? j.code : "";
  $("#judge-start").disabled = active;
  $("#judge-stop").disabled = !active;
  $("#judge-live-tag").textContent = active ? (online ? "评委已接入" : "等待扫码") : "未开启";
  $("#judge-online").textContent = active ? (online ? "评委已接入" : "等待扫码") : "—";
  $("#judge-code").textContent = code || "------";
  $("#judge-code-2").textContent = code || "—";
  $("#judge-last").textContent = j.last
    ? `${j.last.type} · ${j.last.name}`
    : "暂无";
  const img = $("#judge-qr");
  const empty = $("#judge-qr-empty");
  const urlEl = $("#judge-url");
  if (active) {
    if (img.dataset.code !== code) {
      img.dataset.code = code;
      img.src = "/api/judge/qr.svg?code=" + encodeURIComponent(code) + "&t=" + Date.now();
    }
    img.hidden = false;
    empty.hidden = true;
    urlEl.textContent = `${location.origin}/judge.html?code=${code}`;
  } else {
    img.hidden = true;
    img.removeAttribute("src");
    img.dataset.code = "";
    empty.hidden = false;
    urlEl.textContent = "—";
  }
}

async function startJudgeMode() {
  try {
    await postJSON("/api/judge/start", {});
    toast("评委模式已开启，请让评委扫码");
    await loadJudgeStatus();
  } catch (e) {
    toast("开启失败：" + e.message);
  }
}

async function stopJudgeMode() {
  try {
    await postJSON("/api/judge/stop", {});
    toast("已结束评委模式并清除故障");
    await loadJudgeStatus();
  } catch (e) {
    toast("结束失败：" + e.message);
  }
}

/* ============================================================ 启动 */
function dismissEnterOverlay() {
  const el = document.getElementById("page-enter");
  if (!el) return;
  window.setTimeout(function () {
    el.classList.add("done");
    window.setTimeout(function () { el.remove(); }, 620);
  }, 180);
}

async function init() {
  bindEvents();
  applyTheme(currentTheme());
  dismissEnterOverlay();
  try {
    await loadConfig();
    await loadEnv();
    await loadOverview();
    await loadTopology();
    renderZoneHealth(await getJSON("/api/zone-health"));
    await loadCases();
    await initBacktest();
    await loadAudit();
    await loadFeishuStatus();
    await handleWorkorderUrl();
  } catch (e) {
    toast("初始化失败：" + e.message);
  }
  try {
    const d = await getJSON("/api/sim/state", 5000);
    if (d && d.running) {
      state.live.running = true;
      $("#live-start").disabled = true;
      $("#live-stop").disabled = false;
      setLiveStateTag("运行中", "var(--ok)");
      if (!state.live.pollTimer) state.live.pollTimer = setInterval(livePoll, 1000);
    } else {
      resetLivePanel();
    }
  } catch (e) { /* 忽略仿真状态读取失败 */ }
}

init();

