# 贡献指南 / Contributing to RF Filter Designer

感谢你对 **RF Filter Designer** 的关注！欢迎所有射频/微波工程师、电磁仿真开发者与前端/桌面端开发者提交 Issue 与 Pull Request。

## 架构红线（提交 PR 前请先了解）

1. **纯数学内核零 IO 隔离（`backend/app/core/`）**
   - `backend/app/core/` 目录必须保持纯数学计算，**禁止**导入 `os`、`pathlib`、`io`、`subprocess`、`fastapi`、`skrf`、`bridge_em` 或 `app.services`。
   - 自动化测试 `test_phase0.py` 与 `test_p2_waveguide_dr_refactor.py` 会强制校验该边界。
2. **仅保留物理可实现拓扑**
   - 软件面向实际加工与仿真交付，所有新增拓扑结构须具备工程可实现性及配套物理/3D 建模路径。
3. **前端主题语义 Token 规范（V7 UI 静态门禁）**
   - 所有界面必须同时适配浅色（Cleanroom Light）与深色（Obsidian Dark）主题。
   - `frontend/src/` 内禁止使用裸写深色 Tailwind 类（如 `bg-slate-950`、`text-slate-100`）与 CSS `!important`，禁止 TypeScript `any` / `@ts-ignore`。
4. **纯公开学术文献与合规实现**
   - 所有新增算法与物理公式须来源于公开教材、IEEE/IET 公开论文或原创推导，严禁引入任何闭源商业软件的源码、专有数据、资产或商标文案。

## 本地开发环境与全量验证

```powershell
# 启动开发工作台（Windows）
.\dev.ps1

# 提交 PR 前运行 7 步全量质量验收（Vitest / Vite Build / V7 UI 门禁 / Ruff / Pytest / 离线自检 / Cargo Check）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/verify_all.ps1
```

Linux / macOS 开发环境可分别运行：

```bash
# 后端
cd backend
uv sync --frozen
uv run ruff check app tests run_server.py ../bridge_em ../packaging
uv run pytest -q

# 前端
cd frontend
pnpm install --frozen-lockfile
pnpm test
pnpm run build
```

## 开源许可说明

本项目采用 **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** 许可协议。你向本项目提交的贡献将默认按同一协议开源发布。
