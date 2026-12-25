<div align="center">

# RF Filter Designer

**开源、离线优先的射频/微波滤波器全链路工程设计平台**

*多项式与 N+2 耦合矩阵综合 · 解析尺寸与参数化 3D CAD · HFSS / openEMS / Palace 全波桥接 · 制造交付（STEP / DXF / Gerber / BOM）· VNA 实测 CME / CAT 调试 · 可靠性与容差分析*

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](./LICENSE)
[![CI](https://github.com/MingHu99/RF-Filter-Designer/actions/workflows/ci.yml/badge.svg)](https://github.com/MingHu99/RF-Filter-Designer/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](https://www.python.org/)
[![React 19 + TypeScript](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TS-61DAFB.svg)](https://react.dev/)
[![Tauri v2](https://img.shields.io/badge/Desktop-Tauri%20v2-FFC131.svg)](https://v2.tauri.app/)

<br/>

![Stage 1 — Synthesis & Real-Time Coupling Matrix Workbench (Obsidian Dark)](./docs/images/stage1_synthesis_dark.png)

</div>

---

> [!NOTE]
> **项目说明与免责提示（请先阅读）**
>
> 本项目是作者结合**个人射频工程经验**、采用**纯 Vibe Coding（AI 辅助开发）**方式构建的效率工具，初衷仅仅是**优化日常滤波器综合、建模、仿真与调试的工作流程**，减少在多个工具之间手工切换和重复劳动。
>
> - 本软件**不是**经过工业级全工况认证的商业 EDA 套件，**不保证在所有频段、阶数、拓扑、板材或加工场景下都适用或完全准确**。
> - 解析尺寸、参数化 3D/2D 图纸、Gerber、EM 脚本及螺钉调谐引导仅供**快速初值估算与工作流辅助**；任何正式开模、打样、制板或量产前，请务必自行通过全波 3D EM 仿真与实际机械/工艺评审独立复核。
> - 欢迎当作日常辅助工具试用、交流或提 Issue 一起打磨，请勿在未经人工核验的情况下直接用于生产交付。

---

## 为什么做 RF Filter Designer？

射频与微波滤波器的工程研发往往割裂在多个工具之间：综合工具算完耦合矩阵，再手工查表算尺寸、手动在 CAD / HFSS 里建腔体、导出加工图和制板 Gerber、上矢网调试时再凭经验拧螺钉。

**RF Filter Designer** 将这五个环节打通在一个**默认离线、单机即可全功能运行**的现代桌面/Web 工作台里：

- **端到端工程闭环**：输入电性能指标即可实时综合拓扑与耦合矩阵、自动生成水密 3D 参数化模型与 2D 工程图、驱动商业（HFSS）或开源（openEMS / Palace）全波求解器，并直接对接矢网实测提取与螺钉调试引导。
- **纯原创与纯公开文献算法**：核心求解引擎位于零 IO 纯数学内核 `backend/app/core/`，基于 Cameron 耦合矩阵综合、Matthaei-Young-Jones / Hong & Lancaster 解析模型、Gustavsen Vector Fitting、Bandler Aggressive Space Mapping、Amari 稀疏优化及 Kajfez/Guillon 介质谐振器理论独立编写。
- **只保留物理可加工的真实结构**：覆盖 13+ 主流射频/微波工艺族与 7 种物理可实现耦合拓扑，全面配套 DFM 机加工/制板红线检查。
- **零门槛离线使用**：未安装 HFSS、openEMS 或真实 VNA 时，全部综合、3D/2D 建模、CAD/Gerber/BOM 导出、虚拟 VNA 盲调演练及可靠性分析均可 100% 离线零报错运行。

---

## 五阶段工程工作流

```mermaid
flowchart LR
    S1["① 综合与实时调谐<br/>N+2 矩阵 / 7 拓扑 / 双工器"] --> S2["② 物理尺寸与 3D 建模<br/>同轴 / 微带 / SIW / 波导 / 介质 / 带阻"]
    S2 --> S3["③ 全波 EM 与制造交付<br/>HFSS / openEMS / Palace<br/>STEP / DXF / Gerber / BOM / ZIP"]
    S3 --> S4["④ 实测诊断与 CAT 调谐<br/>CME / 色散 CME / SCPI VNA / 螺钉引导"]
    S4 --> S5["⑤ 可靠性与容差分析<br/>TDR / 蒙特卡洛 / 灵敏度 / 寄生模 / 功率 / CTE"]
```

---

## 实机仿真与工作台界面一览

### 1. 综合、实时调谐与双主题工作台（Stage ①）

支持 **Obsidian Dark（曜石深色）** 与 **Cleanroom Light（洁净浅色）** 双语义主题与液态玻璃/极简外观切换。左侧支持拖拽微调核心指标、自定义有限传输零点与群时延均衡零点、实时 Spec Mask 裕量判读；中部实时绘制 S11/S21/S22、群时延、相位、极零点复平面与交互式 Smith 圆图；右侧联动耦合拓扑图、N+2 耦合矩阵热力表、矩阵相似旋转变换以及毫秒级 WebSocket 实时调谐滑块。

![Stage 1 — Cleanroom Light Theme Workbench](./docs/images/stage1_synthesis_light.png)

---

### 2. 同轴腔体参数化 3D 装配、单/双腔标定与 DFM 联动（Stage ②）

覆盖直杆、顶帽、空心杆、阶梯 SIR、圆形/方形圆角腔、顶部介质加载环、隔墙感性窗、无隔墙开槽交指、Z 形抽头/玻珠以及飞杆/反向起杆/窗螺钉跨耦合。内置实时 Three.js 水密 3D 装配视图（支持剖切顶盖、线框与电磁场分布切换）、单腔 $f_0/Q_u$ 与双腔耦合窗 $k_{ij}(w_{\text{iris}})$ 标定曲线，底部实时监控 CNC 加工与装配 DFM 规则并提供一键修复建议。

![Stage 2 — Coaxial Cavity 3D Assembly & Iris Calibration](./docs/images/stage2_coax_3d.png)

---

### 3. 波导 / 介质 / 带阻 / 平面电路多工艺族 3D 与加工尺寸表（Stage ②）

在同一工作台无缝切换**矩形波导感性膜片（TE₁₀）**、**圆波导直连膜片腔（TE₁₁₁ 单/双模）**、**SIW 基片集成波导（矩形/圆形/六边形）**、**微带带通/低通电路**、**TE₀₁δ 介质谐振器**以及**同轴/微带带阻陷波器**。右侧实时联动单谐振单元本征模 S 参数仿真（含理论 $Q_u$、首个高次杂散模频率与尺寸灵敏度），下方一键输出完整中文加工尺寸表并可直出 3D STEP / 2D DXF / PCB 蓝图 SVG / Gerber。

![Stage 2 — Circular Waveguide TE111 3D Cutaway & Machining Dimensions](./docs/images/stage2_waveguide_3d.png)

---

### 4. 实测耦合矩阵提取（CME）、腔体热力诊断与公制螺钉调谐引导（Stage ④）

支持导入实测 `.s2p`、一键同步 HFSS 仿真结果或使用内置合成失谐样本进行演练。通过 Vector Fitting + 有损 LM + 端口相位去嵌在百毫秒内反演 N+2 耦合矩阵与各腔无载 $Q_u$，直观展示实测 vs 重构曲线拟合、各腔失谐热力图、逐腔频偏 $\Delta f$ 与耦合误差 $\Delta M$ 柱状图，并直接换算为**具体公制螺钉的旋转方向与圈数/毫米数（如“逆时针旋出 R2 0.24 圈 / -0.12 mm”）**，同时提供在线矢网 CAT 自动调谐闭环与宽带频率色散 CME。

![Stage 4 — CME Extraction, Detuning Heatmap & Metric Screw Guidance](./docs/images/stage4_cme_diagnosis.png)

---

### 5. 蒙特卡洛良率与工程可靠性套件（Stage ⑤）

内置 6 大工程可靠性与容差模块：**加窗 IFFT 时域反射（TDR）**、**参数/物理 CNC/PCB 蚀刻与钻偏蒙特卡洛良率统计（P05/P50/P95/Worst 包络）**、**龙卷风灵敏度排序与单参数扫描**、**宽带高次杂散模评估（含矩形/圆波导贝塞尔模式、同轴 3f₀ 与带阻奇次谐波）**、**峰值电场/空气击穿/微放电与热温升功率容量分析**，以及 **CTE 温度漂移仿真**。

![Stage 5 — Monte Carlo Tolerance Yield Envelope](./docs/images/stage5_reliability.png)

---

### 6. 统一工程交付导出中心（Release Pack & CAD / CAM / 报告）

交付前自动执行工程预检清单（耦合矩阵、目标指标、3D 装配、最小击穿间隙、ASM 收敛状态），支持单项直出或**一键打包标准工程交付包（`Release Pack .zip`）**——自动汇总离线可打印 HTML 设计评审签核报告、水密 3D `.step`、GB/T 2D `.dxf`、PCB Gerber RS-274X + Excellon 钻孔包、CNC/波导/PCB 加工 BOM 与钻孔 `.csv`、Touchstone `.s2p`/`.s3p`、Ansys HFSS `pyAEDT` 参数脚本及 SHA-256 文件校验清单。

![Export Center — Unified Engineering Handoff & Release Pack](./docs/images/export_center.png)

---

## 支持的工艺族、拓扑与求解器

### 支持的 7 种物理可实现耦合拓扑
| 拓扑 | 典型适用阶数 | 交叉耦合与传输零点特性 |
| :--- | :--- | :--- |
| **Inline（直连）** | $N \ge 2$ | 全极点无交叉耦合，结构最紧凑、插损最低 |
| **Folded（规范折叠）** | $N \ge 3$ | 对称/非对称多零点通用标准腔体与 SIW 布局 |
| **CQ（四元组）** | 偶阶 $N \ge 4$ | 一对对称有限传输零点或实轴群时延均衡零点 |
| **CT（三元组）** | $N \ge 3$ | 单侧非对称陡峭传输零点（高频侧或低频侧） |
| **Box（盒型）** | 偶阶 $N \ge 4$ | 仅需单一类型耦合即可在 2×K 阵列中构造非对称零点 |
| **Extended Box（扩展盒型）** | 偶阶 $N \ge 6$ | 级联多盒单元构造多个独立非对称传输零点 |
| **Cul-de-Sac（盲端对称）** | 偶阶 $N \ge 4$ | 仅利用中心对称交叉路径实现多零点，布局对称度高 |

### 支持的 13+ 滤波器工艺族与交付能力
| 工艺族类别 | 具体结构 | 3D STEP | 2D DXF / SVG | Gerber + 钻孔 | BOM / DFM | EM 仿真脚本 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **同轴腔体** | 梳状隔墙窗 / 无隔墙开槽交指（直杆 / 顶帽 / 空心杆 / 阶梯 SIR / 顶部介质环） | ✅ | ✅ GB/T 剖视图 | — | ✅ CNC BOM + DFM | HFSS Auto-ASM / openEMS / Palace |
| **平面微带带通** | 平行耦合线 / 发夹线 / 开环谐振器 / 交指线 / 支节 LC BPF | ✅ | ✅ 分层 DXF + SVG | ✅ RS-274X + Excellon | ✅ PCB BOM + DFM | HFSS Auto-ASM / openEMS / Palace |
| **平面微带低通** | 高低阻抗阶跃 LPF / 扇形支节 LPF / 环形半集总 LC LPF | ✅ | ✅ 分层 DXF + SVG | ✅ RS-274X + Excellon | ✅ PCB BOM + DFM | HFSS Auto-ASM / openEMS / Palace |
| **SIW 集成波导** | 矩形 / 圆形 / 六边形腔（直排/折叠/CT/Box/Cul-de-Sac，微带/GCPW/探针馈电） | ✅ | ✅ 分层 DXF + SVG | ✅ RS-274X + Excellon | ✅ PCB BOM + DFM | HFSS Auto-ASM / openEMS / Palace |
| **金属波导** | 矩形波导感性膜片（TE₁₀）/ 圆波导直连膜片腔（TE₁₁₁ 单/双模） | ✅ | ✅ 工程三视图 | — | ✅ 波导加工清单 | HFSS / openEMS / Palace |
| **特种工艺族** | TE₀₁δ 介质谐振器 / 同轴陷波带阻 / 微带支节带阻 / 星形结双工器（3-Port `.s3p`） | ✅ | ✅（微带带阻含 SVG） | ✅（微带带阻） | ✅（微带带阻） | openEMS / Palace / 脚本 |

### 实测 VNA 与硬件接口兼容
- **原生 LAN TCP SCPI（Port 5025，零额外驱动）** & **PyVISA SCPI**：自动识别 Keysight PNA / ENA、Rohde & Schwarz ZNB / ZVA / ZNL、Ceyear 思仪 3672/3656、Siglent SNA5000A/6000A、Anritsu ShockLine、Copper Mountain。
- **便携仪表**：NanoVNA / LiteVNA USB 串口采集。
- **内置虚拟物理失谐 VNA**：无硬件仪表时可一键演练完整 CAT 盲调闭环。

---

## 技术架构与代码结构

```text
RF-Filter-Designer/
├── backend/
│   ├── app/core/          # 严格零 IO 纯数学内核（综合 / 响应 / 尺寸 / CME / CAT / 容差 / 功率 / 寄生模）
│   ├── app/services/      # 工程工作区、Touchstone、SCPI VNA、HFSS/Planar ASM、Release Pack 编排
│   ├── app/routers/       # FastAPI REST & WebSocket 路由层
│   └── tests/             # 430+ 后端物理与回归自动化测试
├── bridge_em/             # 独立 3D 参数化建模、水密 STEP / GB/T DXF / Gerber / BOM 与 EM 求解器桥接
├── frontend/
│   ├── src/               # React 19 + TypeScript + ECharts + React Flow + Three.js + Zustand 工作台（101+ Vitest）
│   └── src-tauri/         # Tauri v2 Rust 原生桌面端宿主（自动拉起鉴权 sidecar 并在退出时清理进程树）
├── packaging/             # PyInstaller 离线绿色包与 Cython 核心编译配置
└── scripts/               # 一键验收 (verify_all.ps1) 与 Windows 发行打包 (build_release.ps1)
```

---

## 快速上手

### 方式一：直接下载 Windows 发行包（推荐射频工程师，零环境配置）

前往 [GitHub Releases](https://github.com/MingHu99/RF-Filter-Designer/releases) 下载：
- **Tauri v2 桌面安装程序**（`.exe` / `.msi`），或
- **免安装绿色便携包**（`RF_Filter_Designer_Portable_win64.zip`）

安装或解压后双击即可离线启动，无需安装 Python 或 Node.js。

### 方式二：源码一键启动（Windows 开发模式）

前置工具：[Python 3.12 + uv](https://docs.astral.sh/uv/)、[Node.js 22 + pnpm 10](https://pnpm.io/)。

```powershell
git clone https://github.com/MingHu99/RF-Filter-Designer.git
cd RF-Filter-Designer
.\dev.ps1
```

启动后访问 `http://localhost:5173`（后端 API `http://127.0.0.1:8000`）。

### 方式三：跨平台手动启动（Windows / macOS / Linux）

```bash
# 1. 启动核心后端（端口 8000）
cd backend
uv sync --frozen
uv run uvicorn app.main:app --reload --port 8000

# 2. 另开终端启动前端工作台（端口 5173）
cd frontend
pnpm install --frozen-lockfile
pnpm dev
```

### 运行全量自动化验收与本地打包

```powershell
# 7 步全量质量门禁（Vitest + Vite Build + V7 UI 门禁 + Ruff + 430+ Pytest + 离线自检 + Tauri cargo check）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/verify_all.ps1

# 本地构建 Windows 绿色包与 Tauri v2 安装包（需安装 Rust 工具链）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/build_release.ps1 -Target all
```

---

## 平台支持与工程免责声明

- **开发方式与适用边界**：本项目基于作者个人工程经验以**纯 Vibe Coding** 方式开发，核心定位是**优化射频滤波器研发与调试的工作流效率**，并非商业级认证 EDA 软件，**不保证适用于所有工程工况与边界条件**，代码中亦可能存在尚未发现的数值边界问题或 Bug。
- **Windows 10/11 x64**：完整支持 Tauri v2 桌面端、绿色便携包、Ansys HFSS 原生 COM 自动优化及硬件 VNA 采集。
- **macOS / Linux**：完整支持 Web 开发模式下的全部综合、3D/2D 建模、CAD/Gerber/BOM 导出、CME/CAT 与 openEMS/Palace 脚本生成；Ansys HFSS COM 自动化仅限 Windows。
- **工程复核要求**：解析尺寸模型、参数化 CAD/Gerber 导出、快速代理优化及螺钉引导均用于**快速初值与辅助迭代**；正式开模、制板或量产前请务必使用全波 3D EM 求解器（HFSS / CST / openEMS / Palace 等）及容差、功率、热可靠性与工艺评审进行独立核验。
- **免责声明**：本软件按 GPL-3.0 协议以“现状（AS IS）”提供，不附带任何明示或暗示的适用性或准确性保证；使用本软件输出图纸、脚本或数据产生的任何打样、加工或工程风险需由使用者自行评估并承担。

---

## 反馈 Issue 与参与贡献

- **提交 Bug**：欢迎前往 [GitHub Issues](https://github.com/MingHu99/RF-Filter-Designer/issues) 反馈，建议随手附上软件右上角 **「交付签核包 → 故障诊断包 .JSON」** 或复现用 `.rfproj.json`。
- **参与开发**：请先阅读 [CONTRIBUTING.md](./CONTRIBUTING.md) 了解零 IO 数学内核与前端静态门禁规范。

## 开源协议

本项目基于 **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** 开源发布，完整条款见 [LICENSE](./LICENSE)。
