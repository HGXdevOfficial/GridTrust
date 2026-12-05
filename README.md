# 电盾明鉴 · 故障可信度评估与防误报引擎

> 面向高比例新能源配网的故障诊断系统：不只告诉你「哪里故障」，还告诉你「这次判断有多可信」。

传统配网故障定位模型往往只给一个预测结果，现场无法判断该不该信。本项目在故障类型识别与区段定位之外，增加**可信度校准、三色分级、三域证据校核、物理/空间/环境约束、OOD 检测**，并配合 OpenDSS 实时仿真、三维配电室与 GIS 卫星地形做端到端演示。

- 覆盖 **11 类故障**（AB / ABC / ABCG / ABG / AC / ACG / AG / BC / BCG / BG / CG）× **4 个供电区段**
- 输出 **绿 / 黄 / 红** 三级可信度：绿灯可直接采用、黄灯人工复核、红灯拦截
- 默认密码：`admin` / `admin`

---

## 功能特性

| 模块 | 说明 |
|---|---|
| 总览研判 | KPI（类型 F1、区段 F1、ECE、红灯拦截率、数据健康度、环境风险）、三色分布、各故障类型识别率、区段健康与地理环境 |
| OpenDSS 实时仿真 | 启动仿真后持续输出三相电压波形，前置二分类器判「正常 / 故障」，故障才进入类型与区段模型 |
| 一键故障注入 | 选择故障类型、区段、过渡电阻后注入，模型自动识别并联动三维与地理视图 |
| 三维配电室 | Three.js 场景还原变压器、开关柜、出线、杆塔；故障时标红、脉冲、生成**故障电流路径流光** |
| 地理态势 | 卫星底图 + 逐像素反推高程的三维地形，区段看板实时显示电压、状态、故障类型与电压跌落；叠加轻量雷暴效果 |
| 可信证据 | 三域（时域 / 频域 / 小波）投票、Top3 概率、证据归因、相似案例 |
| 健康体检 | 上传 CSV 批量推理，统计缺失、异常与风险分布，输出逐行风险清单 |
| 运维中心 | 告警归并、人工复核闭环、飞书工单反馈（确认 / 纠正 / 现场照片 / 确认修复）、复核记录与资产导出 |
| 评委互动 | 电脑端生成二维码，单入口只允许一位评委扫码；手机选择区段与故障类型提交，自动注入并联动三维与地理视图 |
| 历史回测 | 按时间轴回放测试样本，实时刷新可信度、分级与拦截情况 |
| 智能处置建议 | 调用 DeepSeek 生成结构化处置方案；网络异常时自动降级为本地模板并标注 |
| 飞书机器人 | 故障时推送告警卡片；卡片按钮跳转手机反馈页，提交后回写运维中心并支持一键确认修复 |
| 明暗主题 / 登录页 | 深色与日间两套主题；独立登录页与进场动画 |

主要能力：

- **实时链路**：OpenDSS 四线制配电网模型 → 三相波形 → 144 维特征 → 检测器 → 类型/区段模型 → 校准分级 → 三维 + GIS 同步渲染
- **防误报闭环**：温度缩放校准、三域一致性降级、电气/空间/环境三元约束、IsolationForest 离群检测
- **旁路只读**：系统仅做辅助决策，不控制一次设备；停电、隔离、转供、送电须经调度批准与两票

---

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | Python + Flask（单文件 `app.py`，约 2500 行，50+ REST 接口） |
| 故障类型模型 | CatBoost（11 类，`data/processed/model_cat_type.cbm`） |
| 区段模型 | scikit-learn HistGradientBoosting（4 类，`model_hgb_zone.joblib`） |
| 前置检测器 | 二分类模型（正常 / 故障，`model_detector.joblib`） |
| 证据与 OOD | RandomForest（时域 / 频域 / 小波三域投票）+ IsolationForest |
| 置信度校准 | 温度缩放（Temperature Scaling，自实现） |
| 仿真 | OpenDSSDirect.py（四线制 IEEE 风格 4 区段馈线，`scripts/sim_engine.py`） |
| 前端 | 原生 ES Module，无构建、无框架 |
| 三维 | Three.js r160（本地 `web/vendor/three/`，不依赖 CDN） |
| 图表 | 纯 SVG / Canvas 自绘 |
| 大模型 | DeepSeek（可配置 Key）+ 本地模板兜底 |
| 消息 | 飞书自定义机器人（可配置 Webhook 与签名密钥） |
| 二维码 | Python `qrcode`，服务端生成 SVG，用于评委单入口扫码 |
| 审计 | JSONL 追加日志，零数据库依赖 |

---

## 目录结构

```
GridModel/
├─ app.py                     Flask 服务与全部 REST 接口
├─ run.bat                    Windows 一键启动（自动检查依赖）
├─ config/                    本地配置（secrets/settings 已在 .gitignore 中）
│  ├─ settings.json           当前环境工况、模型名
│  ├─ secrets.json            DeepSeek Key、飞书 Webhook（不提交）
│  ├─ audit.jsonl             审计日志
│  ├─ reviews.jsonl           人工复核记录
│  ├─ wo_feedback.jsonl       工单反馈记录（含纠正区段/类型、照片文件名）
│  └─ feedback_photos/        现场反馈照片
├─ data/processed/            特征数据、模型、校准与评估结果
│  ├─ model_cat_type.cbm      故障类型模型
│  ├─ model_hgb_zone.joblib   区段模型
│  ├─ model_detector.joblib   正常/故障前置检测器
│  ├─ model_meta.json         144 维特征顺序与类别映射
│  ├─ calibration_results.json 温度与分级阈值
│  └─ faulty_sim_*.csv        OpenDSS 同源训练/验证/测试集
├─ scripts/
│  ├─ sim_engine.py           OpenDSS 电路模型、波形合成、区段电压观测
│  ├─ prepare_data_3phase.py  数据准备
│  ├─ train_* / calibrate_and_grade.py  训练、校准、分级
│  └─ physics_check.py        物理一致性校验
├─ web/
│  ├─ index.html              控制台页面
│  ├─ login.html              独立登录页
│  ├─ style.css               玻璃拟态 UI、明暗主题
│  ├─ app.js                  状态管理、接口调用、视图切换
│  ├─ scene3d.js              三维配电室与故障电流路径
│  ├─ geo3d.js                GIS 卫星地形、区段看板、雷暴叠加
│  ├─ judge.html              评委扫码手机页（单入口控制）
│  ├─ feedback.html           工单反馈手机页（确认/纠正/照片/确认修复）
│  ├─ assets/terrain_satellite.jpg  卫星底图
│  └─ vendor/three/           Three.js 本地文件
├─ docs/
│  ├─ 开发文档.md
│  └─ 路演汇报脚本.md
└─ README.md
```

---

## 快速开始

### 环境要求

- Windows 10/11
- Python 3.10 及以上
- 浏览器需支持 WebGL（Chrome / Edge 新版）

### 方式一：双击启动

双击 `run.bat`，脚本会检查依赖、自动安装缺失包并启动服务，约 12 秒后自动打开浏览器。

### 方式二：命令行

```bash
python -m pip install flask numpy pandas catboost scikit-learn joblib qrcode
python app.py
```

启动后访问：<http://127.0.0.1:8000>

登录账号：`admin` / `admin`

线上演示：<http://114.55.64.27/>（账号同上）

> 首次启动需要加载模型并计算测试集指标，约 5–10 秒。

### 启用实时仿真（可选）

OpenDSS 实时仿真依赖 `opendssdirect`，未安装时其余功能不受影响：

```bash
python -m pip install opendssdirect.py scipy PyWavelets
```

---

## 配置

### DeepSeek 处置建议

按优先级读取：

1. 环境变量 `DEEPSEEK_API_KEY`
2. `config/secrets.json` 中的 `api_key`
3. 页面「设置 → 大模型接口」手动填写并保存

模型名默认 `deepseek-chat`，可在设置页修改。调用超时（8 秒）或失败时自动切换本地模板，界面会标注「离线规则建议」。

### 飞书机器人

按优先级读取：

1. 环境变量 `FEISHU_WEBHOOK`、`FEISHU_WEBHOOK_SECRET`
2. `config/secrets.json` 中的 `feishu_webhook`、`feishu_secret`

卡片中的工单链接基于 `PUBLIC_BASE_URL`（默认 `http://127.0.0.1:8000`）。若需让手机或评委访问，请改为公网地址或内网可达地址。反馈页为 `{PUBLIC_BASE_URL}/feedback.html?wo=工单号`，评委入口为 `{PUBLIC_BASE_URL}/judge.html?code=入口码`。

安全约束：Key 与 Webhook 不会写入日志、不会返回前端，页面仅显示掩码。

---

## 演示流程

1. 打开「总览研判」，点击 **启动仿真**
2. 选择 **注入区段**（1–4）与故障类型，点击 **一键注入故障**
3. 查看实时推理：三相波形、故障概率、类型、区段、受影响区段
4. 页面自动切到「三维配电室」：故障设备标红，出现故障电流路径流光
5. 切到「地理态势」：故障区段看板变红，受影响区段变橙，并画出电流路径
6. 打开「评委互动」→ **开启评委模式**，投屏二维码；第一位评委扫码后可选择区段与故障类型提交，第二台手机会被拒绝
7. 飞书收到告警卡片，点「确认派单 / 标记误报」进入手机反馈页；判定错误时选区段与类型，可附现场照片后提交
8. 回到「运维中心 → 现场反馈」查看记录；评委在反馈页点 **确认修复**，故障立即清除
9. 也可在控制台点击 **清除故障**，三维与 GIS 恢复绿色常驻态；点击 **停止仿真** 完全复位

---

## 模型与指标

| 项 | 说明 |
|---|---|
| 特征 | 144 维 = 3 相 ×（时域 6 + 频域 6 + db4 小波 36） |
| 类型模型 | CatBoost，11 类，测试准确率 **85.62%**，macro-F1 **86.79%** |
| 区段模型 | HistGradientBoosting，4 类，测试准确率 **72.92%**，macro-F1 **70.30%** |
| 校准 | 类型温度 T=0.6042，校准后 ECE 约 **4.13%**（验证集） |
| 分级阈值 | 绿灯 ≥ 0.9993（校准后置信度），红灯 ≤ 0.5646（原始置信度） |
| 绿灯 | 测试集占比 35.83%，准确率 **100%** |
| 红灯 | 测试集占比 14.79%，捕获 **57.97%**（40/69）的错误预测 |
| 前置检测器 | 正常 / 故障二分类，推荐阈值见 `data/processed/detector_meta.json` |
| 测试集 | 480 条，4 个区段均衡分布 |

> 指标随所加载模型与测试集在启动时重新计算，页面「总览研判」与 `GET /api/overview` 的数值为准。

---

## 主要 API

### 系统与分析

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务健康检查 |
| GET | `/api/overview` | 总体指标、三色分布、各类识别率 |
| GET | `/api/cases` | 样本列表（等级筛选、分页） |
| GET | `/api/case/<id>` | 单条样本完整研判 |
| GET | `/api/random` | 随机一条样本 |
| GET | `/api/history` | 回测帧数据 |
| GET | `/api/topology` | 区段拓扑、设备、环境、影响 |
| GET | `/api/evidence` | 可信证据汇总 |
| GET | `/api/attribution/<id>` | 单样本特征归因 |
| GET | `/api/similar/<id>` | 相似案例 |
| GET | `/api/zone-health` | 区段健康与风险趋势 |
| GET | `/api/workorder/<id>` | 生成工单（非实时链路） |
| GET/POST | `/api/environment` | 查看 / 切换环境工况 |
| GET/POST | `/api/audit` | 查看 / 追加审计记录 |
| GET | `/api/incidents` | 告警归并与复核优先级 |
| GET | `/api/model-package` | 导出模型包 |
| POST | `/api/simulate` | 基于数据集的一键模拟故障 |
| POST | `/api/repair` | 剔除异常后重判 |
| POST | `/api/advice` | DeepSeek / 模板处置建议 |
| POST | `/api/healthcheck` | CSV 批量健康体检 |
| POST | `/api/review` | 人工复核提交 |
| GET | `/api/reviews` | 复核记录 |
| GET | `/api/feedback/export` | 反馈数据导出 |

### 实时仿真

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/sim/state` | 当前帧（波形、量测、区段电压、推理结果） |
| POST | `/api/sim/start` | 启动仿真，参数 `measloc` |
| POST | `/api/sim/stop` | 停止仿真 |
| POST | `/api/sim/inject` | 注入故障，参数 `type`、`zone`、`resistance` |
| POST | `/api/sim/clear` | 清除故障 |
| GET | `/api/sim/attribution` | 当前帧特征归因 |
| GET | `/api/sim/workorder` | 当前实时工单 |
| GET | `/api/sim/workorder/current` | 当前工单快照 |
| POST | `/api/sim/workorder/feedback` | 工单反馈回写（支持纠正区段/类型与照片） |
| GET | `/api/sim/workorder/feedback/list` | 现场反馈记录与统计 |
| GET | `/api/sim/workorder/feedback/stats` | 反馈统计 |
| GET | `/api/sim/workorder/photo/<name>` | 现场反馈照片 |
| POST | `/api/sim/workorder/repair` | 确认修复，直接清除当前故障 |

### 评委互动

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/judge/start` | 开启评委模式，返回入口码与访问地址 |
| GET | `/api/judge/status` | 当前会话、连接状态与最近提交 |
| POST | `/api/judge/claim` | 扫码接管控制权（仅第一位成功） |
| POST | `/api/judge/heartbeat` | 控制权心跳，空闲 180 秒自动释放 |
| POST | `/api/judge/submit` | 评委提交故障区段与类型，自动注入 |
| POST | `/api/judge/release` | 主动释放控制权 |
| POST | `/api/judge/stop` | 结束评委模式并复位 |
| GET | `/api/judge/qr.svg` | 当前入口二维码（SVG） |

### 飞书

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/feishu/status` | 配置状态 |
| POST | `/api/feishu/config` | 保存 Webhook 与密钥 |
| POST | `/api/feishu/test` | 发送测试卡片 |

### 配置

| 方法 | 路径 | 说明 |
|---|---|---|
| GET/POST | `/api/config` | 查看（掩码）/ 保存 DeepSeek 配置 |
| POST | `/api/config/test` | 测试大模型连通性 |

---

## 设计说明与边界

- **旁路只读**：本系统不直接控制一次设备。红灯语义是「拦截、先复核」，不是「自动跳闸」。
- **示意场景**：三维配电室与 GIS 地理态势均为方法演示场景，设备与实际接线不必一致。
- **卫星底图**：`web/assets/terrain_satellite.jpg` 为 AI 生成的示意遥感图，地形高程由图像亮度与植被指数反推，仅用于展示「地形 + 电网 + 故障」的空间关系。
- **扫码入口**：评委页凭 6 位入口码接管，同一时间只允许一位评委操作；反馈页凭工单号访问，仅能提交反馈与确认修复。
- **鉴权**：当前登录为前端演示级（`localStorage` / `sessionStorage` 标记），生产环境需替换为后端鉴权与会话管理。
- **数据**：模型训练与测试数据来自 OpenDSS 仿真与公开配网数据，指标为演示口径，不代表现场实测。

---

## 相关文档

- [开发文档](docs/开发文档.md)：功能清单、3D 场景设计、接口与开发阶段
- [路演汇报脚本](docs/路演汇报脚本.md)：五层架构、技术选型、答辩口播稿

---

版本：`MODEL_VERSION = catboost-type+hgb-zone v1.0` ｜ `DATA_VERSION = IEEE-13 faulty_3ph v1.0`
