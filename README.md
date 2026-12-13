# Product Consistency Harness · 商品一致性视频质检

商品实拍和分镜脚本进入同一套生成与复核流程。99 分是内部放行阈值，真实商品的合格率需要用独立验收数据衡量。

**从已确认的商品母版开始**　查看[操作说明](docs/reviewed_masters.md)和[虚构服装事实卡](examples/reviewed_masters/product_truth.example.json)。整组复核后再生成，待审任务可以原地恢复。缺少源图、关键帧不合格或成片缺失时，任务无法通过。

**Agent 负责执行，看板只展示进度。** 把商品素材和脚本交给宿主 Agent。它选择已授权的模型、规划分镜、核算预算、组织独立复核、返工和交付核验。付费和启用新渠道前在对话里确认。打开看板无需上传素材、填写参数或点击重试。

```bash
.venv/bin/consistency-harness dashboard
```

浏览器打开 [本地只读看板](http://127.0.0.1:8765/)。看板每 5 秒读取一次 `runs/`，展示任务进度、缺少的参考图、待复核镜头、返工次数、分数、预算和成片。关闭看板不会取消运行中的任务。Agent 使用 [执行说明](skills/product-consistency-harness/SKILL.md) 和 [模型配置](docs/model_profiles.md) 接手工作。

---

## 1. 团队默认底层工具栈 (Strict Verified Base Stack — SSOT)

默认端点、模型 ID、参数限额与安全护栏见 [`config/base_stack.yaml`](./config/base_stack.yaml)，可选方案见 [`config/model_profiles.yaml`](./config/model_profiles.yaml)，分发版验证说明见 [`docs/base_stack_verification.md`](./docs/base_stack_verification.md)：

| 能力层 | 默认授权工具 / 模型 ID | 严格工程护栏 |
| --- | --- | --- |
| **1. 编排 / 字幕 / 成片导出** | **Hypit 本地模式** (`@hypit/media-local` + `@hypit/provider-html-local`) + FFmpeg 确定性兜底 | **严禁 HypiHub** (`forbid_hypihub: true` → `HypiHubForbiddenError`)，绝不登录或回落至 HypiHub；所有字幕/CTA 仅在 Stage 7 本地合成 (`METH-05`) |
| **2. 视频理解 (Video Understanding)** | **首选：宿主 Agent 原生 Gemini 多模态** (`--vlm-mode agent-native`, `¥0`) → **兜底：沧元算力 Gemini VLM** (`gemini-3.8-flash` / `gemini-4-hydrogen`) | 严格区分 **视频理解**、**语音转写 (ASR)** 与 **词级时间对齐 (WhisperX)**；单附件 ≤12 MB / ≤180s |
| **3. 生图 / 改图 (2K 关键帧锚点)** | **沧元算力 GPT Image 2.6** (`gpt-image-2.6-sunburst` 默认 `2448×3264` PNG, `¥0.015/张`) → **自动备选：Nano Banana 3** (`gemini-nano-banana-3`, `quality="2k"`, 最多 14 图, `¥0.075/张`) | `https://direct-api.cangyuansuanli.cn` 原生 Base64 多参考图；先过 Stage 3 `≥99.0%` 关键帧门禁再花视频预算 |
| **4. 生视频 (Multi-Ref Video)** | **AutoDL Hosted ComfyUI**：默认 **`minimax_h3_zm_u24`**；仅当显式指定 **`--fast` / "高速版"** 时切 **`minimax_h3_zm_u08`** | 严格校验扁平参数 (`ref_image_0..8` 1–9 图、`ref_audio_0..2` 0–3 音频、`1–15s`、`480p/768p` 横竖方屏) — **绝不静默丢图或降级** (`CapabilityMismatchError`)；先落盘 `task_id` 再轮询 |
| **5. 第三方隔离** | `allow_extra_providers: false`（默认拦截未授权第三方供应商 → `UnauthorizedProviderError`） | 仅当用户显式加 `--allow-extra-providers` 时才开启会话级例外 |

---

## 2. 7 阶段闭环架构与 99% 硬门禁 (7-Stage Closed-Loop DAG)

```text
Product Photos + Constraints + Script
  │
  ▼ [Stage 1 · Product Bible & Gate G1]
    Extract immutable invariants: exact OCR text, CIELAB D65 hex palette, silhouette aspect ratios,
    front/back zone ownership, canonical multi-view sheet, alpha cutout & SHA-256 manifest.
  │
  ▼ [Stage 2 · Consistency-Aware Script-to-Shot Planner]
    Slice script into 3–6s atomic shots, classify risk tiers (L1_LOW / L2_MEDIUM / L3_HIGH),
    bind ordered reference slots, inject 24 empirical methodology rules & negative locks, estimate CNY cost.
  │  [STOP: Present cost estimate before any paid --live run!]
  ▼ [Stage 3 · Pre-Video 2K Keyframe Anchor Gate (Cangyuan)]
    Synthesize 2K keyframes (GPT Image 2.6 default -> Nano Banana 3 fallback) & audit >= 99.0% first.
  │
  ▼ [Stage 4 · Video Generation + Anti-Duplicate Receipt Ledger (AutoDL)]
    AutoDL minimax_h3_zm_u24 (or --fast minimax_h3_zm_u08), persist task_id BEFORE polling,
    normalize case-insensitive status, honest capability guard (zero silent drops).
  │
  ▼ [Stage 5 · Multi-Layer 99% Consistency Inspector + Agent-Native VLM Hook]
    Layer A+B (¥0): FFmpeg dense frames + contact_sheet.jpg + macOS Vision/Tesseract OCR + CIEDE2000 ΔE00
                    + silhouette/aspect IoU + adjacent SSIM flicker + ffprobe spec
    Layer C: Host agent-native Gemini (`--vlm-mode agent-native` -> `apply-verdict`) or Cangyuan Gemini VLM
    Layer D: 99% weighted scorer with NON-OVERRIDABLE deterministic hard-fail vetoes (<= 85.0).
  │
  ▼ [Stage 6 · Per-Shot L1 -> L5 Self-Iteration Controller (Pareto Anti-Regression)]
    L1 Prompt Patch -> L2 Keyframe Re-Anchor -> L3 Temporal Tighten -> L4 Strategy/Model Switch
    -> L5 Deterministic Local Hybrid Alpha Composite / Front+Back Split.
  │
  ▼ [Stage 7 · Local Hypit Assembly (NO HypiHub) + HTML Diff Report & Read-Only Dashboard]
    Local SVML/SVS/SVRun Hypit build (`assemble-hypit`) + FFmpeg fallback + `audit_report.html` + FastAPI UI.
```

### 99% 通过门禁公式 (Hard-Fail Veto Gate)
- **加权维度**：品牌/Logo/文字 (`25%`) + 几何轮廓与结构 (`25%`) + 色彩材质 ΔE00 (`20%`) + 细节与正背区归属 (`15%`) + 时序稳定 SSIM (`15%`)。
- **一票否决（Hard-Fail Veto，不可被 VLM 覆盖）**：任何 `LOGO_GARBLE`、`BRAND_TEXT_CORRUPTION`、`FORBIDDEN_TEXT`、`HALLUCINATED_OVERLAY_TEXT`、`SHAPE_MUTATION`、超标 `COLOR_SHIFT`、`STRUCTURAL_HALLUCINATION`、`FRONT_BACK_INVERSION` 或 `ZONE_VIOLATION` 均会强制 `hard_fail_triggered=true` 并将分数封顶 `≤ 85.0`；存在 `major` 缺陷封顶 `≤ 96.5`。
- **PASS 条件**：`composite_score >= 99.0` **且** `critical == 0` **且** `major == 0`。

---

## 3. 多环境 3-Mode Agent QA Kit (通用智能体接入套件)

无论你在 **Gemini `/swarm`**、**Antigravity / Claude Code / Codex / Cursor / OpenCode** 还是**单 Agent 终端**中运行，均可开箱即用：

| 模式 | 适用环境 | 核心机制 | 操作手册 |
| :---: | --- | --- | --- |
| **Mode 1** | Gemini `/swarm` | 5 角色并发质检蜂群（`bible-planner` / `producer-1..N` / `qa-metrology` / `qa-buyer-eyes` / `composer`），生成者绝不自评 | [`skills/product-consistency-harness/references/swarm_qa_playbook.md`](./skills/product-consistency-harness/references/swarm_qa_playbook.md) |
| **Mode 2** | Subagent / Workflow 工具 | 按镜头并发 `producer` + 每镜全新零历史 `auditor` 子智能体冷审 | [`skills/product-consistency-harness/references/subagent_serial_sop.md`](./skills/product-consistency-harness/references/subagent_serial_sop.md) (Section A) |
| **Mode 3** | 单 Agent 串行终端 | 严格 CLI 状态机（`init-bible` → `plan` → `inspect --vlm-mode agent-native` → `apply-verdict` → `iterate` → `assemble-hypit`） | [`skills/product-consistency-harness/references/subagent_serial_sop.md`](./skills/product-consistency-harness/references/subagent_serial_sop.md) (Section B) |

通用入口手册见 [`AGENTS.md`](./AGENTS.md) 与可安装技能 [`skills/product-consistency-harness/SKILL.md`](./skills/product-consistency-harness/SKILL.md)。

---

## 4. 一键初始化与快速开始 (Clean Repo Bootstrap & Quickstart)

### 4.1 一键幂等部署与 ¥0 离线自愈冒烟测试
```bash
# 1. 自动校验 Python>=3.11 / uv / ffmpeg / ffprobe / hypit，同步 .venv 并运行体检
./scripts/bootstrap.sh

# 2. 运行 ¥0 离线端到端自愈验证（注入 logo_garble / color_shift / aspect_stretch，自动修复至 >=99.0%）
./scripts/bootstrap.sh --smoke
# 生成报告位于 runs/bootstrap_smoke/audit_report.html 与 runs/bootstrap_smoke/final/assembled.mp4
```

### 4.2 严格底座体检 (`doctor --strict-base-stack`)
```bash
# 零密钥泄露校验：检查 config/base_stack.yaml、Hypit CLI & Skill、零 HypiHub 路由、
# ~/.config/cangyuan/ 与 ~/.config/autodl/ 私密凭据文件存在性、FFmpeg/Vision OCR
.venv/bin/consistency-harness doctor --strict-base-stack
```

### 4.3 生产前先预估预算

示例素材只含四个视角。示例脚本会提示缺少顶视、细节和包装图。真实运行前先对自己的素材和脚本执行一次 dry-run，核对视角、商品事实、费用和素材托管权限。

私密凭证统一存放在仓库外的 `chmod 600` 文件（`~/.config/cangyuan/{credentials.env,image_keys.env}` 与 `~/.config/autodl/credentials.env`，配置方法见 [`skills/product-consistency-harness/references/base_stack_setup.md`](./skills/product-consistency-harness/references/base_stack_setup.md)）：

```bash
# 1. ¥0 Dry-Run 规划与 CNY 费用预估（默认 AutoDL minimax_h3_zm_u24；加 --fast 切换高速版 u08）
.venv/bin/consistency-harness run \
  --assets examples/sample_product/assets \
  --script examples/sample_product/script.md \
  --product-name "LUMIERE" \
  --brand "FLOWFIELD" \
  --must-text "FLOWFIELD" --must-text "LUMIERE" \
  --provider auto \
  --dry-run \
  --max-spend-cny 20.0 \
  --out runs/my_live_dryrun

# 2. 确认预算无误后，加 --live 启动真实生产（可选加 --fast 切换 AutoDL 高速版 minimax_h3_zm_u08）
.venv/bin/consistency-harness run \
  --assets /path/to/product_photos \
  --script /path/to/script.md \
  --product-name "MySKU" \
  --brand "MYBRAND" \
  --provider auto \
  --live \
  --max-spend-cny 20.0 \
  --out runs/my_live_run
```

### 4.4 Agent-Native 多模态冷审闭环 (`inspect --vlm-mode agent-native` → `apply-verdict`)
```bash
# 1. 先跑 ¥0 确定性抽帧/OCR/ΔE00/IoU/SSIM，并输出 deterministic_report.json + contact_sheet.jpg + agent_vlm_prompt.md
.venv/bin/consistency-harness inspect \
  --bible runs/bootstrap_smoke/product_bible.json \
  --video runs/bootstrap_smoke/final/assembled.mp4 \
  --vlm-mode agent-native \
  --out runs/bootstrap_smoke/final/audit_pending.json
# 输出 Status: NEEDS_AGENT_VLM_REVIEW

# 2. 宿主 Gemini / 零历史审计 Agent 原生读取 canonical_sheet.png 与候选 MP4 后写入 buyer_verdict.json，再合并判分：
.venv/bin/consistency-harness apply-verdict \
  --report runs/bootstrap_smoke/final/deterministic_report.json \
  --verdict runs/bootstrap_smoke/final/buyer_verdict.json \
  --out runs/bootstrap_smoke/final/audit_report.json
```

### 4.5 CLI 子命令速查

| 命令 | 功能说明 | 示例 |
| --- | --- | --- |
| `verify-delivery` | 交付前只读核验母版、关键帧、单镜和成片 | `consistency-harness verify-delivery --run-dir "$RUN_DIR"` |
| `lock-masters` | 记录整组母版与事实卡复核 | `consistency-harness lock-masters --assets "$ASSETS" --reviewed-by "$REVIEWER"` |
| `resume` | 继续已提交复核结论的任务 | `consistency-harness resume --run-dir "$RUN_DIR"` |
| `doctor` | 零密钥泄露主机与底座体检（支持 `--strict-base-stack` / `--json`） | `.venv/bin/consistency-harness doctor --strict-base-stack` |
| `init-bible` | Stage 1：提取不可变 `product_bible.json`、规范多视图、透明抠图并校验 Gate G1 | `.venv/bin/consistency-harness init-bible --assets examples/sample_product/assets --product-name LUMIERE --brand FLOWFIELD --out runs/b1` |
| `plan` | Stage 2：编译 `shot_plan.json` 与 CNY 预算表（支持 `--fast` 切换 `minimax_h3_zm_u08`） | `.venv/bin/consistency-harness plan --bible runs/b1/product_bible.json --script examples/sample_product/script.md --fast --out runs/b1/shot_plan.json` |
| `run` | 端到端 7 阶段执行（支持 `--dry-run` / `--live` / `--fast` / `--allow-extra-providers`） | 见上方 4.3 |
| `inspect` | Stage 5 独立质检（支持 `--vlm-mode agent-native\|cangyuan\|mock\|none`） | `.venv/bin/consistency-harness inspect --bible ... --video ... --vlm-mode agent-native --out ...` |
| `apply-verdict` | Stage 5b：合并 Agent-Native VLM 裁决并强制执行不可覆盖 Hard-Fail Veto (`≤85.0`) | `.venv/bin/consistency-harness apply-verdict --report det.json --verdict buyer.json --out merged.json` |
| `iterate` | Stage 6：单镜外科重迭代（支持 L1–L5 强制升级、Prompt/策略覆写与 `--fast`） | `.venv/bin/consistency-harness iterate --run-dir runs/bootstrap_smoke --shot shot_01 --force-level L5_HYBRID_COMPOSITE_OR_SPLIT` |
| `assemble-hypit` | Stage 7：生成零 HypiHub 本地 Hypit SVML/SVS/SVRun 工程并导出终片（内置 FFmpeg 兜底） | `.venv/bin/consistency-harness assemble-hypit --run-dir runs/bootstrap_smoke` |
| `report` | 生成/刷新独立 `audit_report.html` 并打印终端一致性轨迹表 | `.venv/bin/consistency-harness report --run-dir runs/bootstrap_smoke` |
| `models` | 供 Agent 比较模型、价格与能力限制 | `consistency-harness models --json` |
| `status` | 查询任务当前阶段和 Agent 下一步动作 | `consistency-harness status --run-dir "$RUN_DIR" --json` |
| `dashboard` 或 `ui` | 本地只读看板，旧网页的上传和返工接口已移除 | `consistency-harness dashboard --host 127.0.0.1 --port 8765` |

---

## 5. 110 篇实战方法论沉淀与仓库目录结构 (Repository Map)

```text
.
├── AGENTS.md                                    # 通用智能体操作手册（含底座铁律与 3-Mode 路由）
├── README.md                                    # 本项目总览与快速指南
├── pyproject.toml                               # Python 包配置与 CLI 入口
├── config/
│   ├── model_profiles.yaml                      # 可复用的模型方案
│   └── base_stack.yaml                          # 团队默认底层工具栈 SSOT（零密钥）
├── scripts/
│   └── bootstrap.sh                             # 一键幂等部署 + ¥0 离线自愈冒烟脚本
├── skills/product-consistency-harness/          # 可安装通用 Agent Skill（含 3-Mode Playbooks）
├── examples/sample_product/                     # 轻量合成测试素材与双语脚本（已入库）
├── docs/
│   ├── base_stack_verification.md               # Hypit + 沧元 + AutoDL 验证范围
│   ├── architecture.md                          # 7 阶段系统架构与模块契约
│   ├── methodology.md                           # 方法论规则摘要
│   ├── methodology_rules.json                   # 24 条机读规则 (METH-01..METH-24)
│   └── local_capabilities.md                    # 本机多模态能力基线文档
├── schemas/                                     # Draft 2020-12 严格 JSON Schema
├── src/consistency_harness/
│   ├── config.py                                # BaseStackSpec + 严禁 HypiHub + 私有凭据加载器
│   ├── providers/{cangyuan,autodl,registry}.py  # 沧元生图/VLM + AutoDL ComfyUI + 严格路由
│   ├── assembly/{hypit_composer,composer}.py    # 本地 Hypit（零 HypiHub）与 FFmpeg 合成
│   ├── bible/ planner/ inspector/ controller/   # Stage 1–6 核心引擎 + agent-native VLM 钩子
│   ├── reporting/ web/ cli.py                   # HTML Diff 报告、只读看板 与 CLI
└── tests/                                       # 全离线自动化测试套件（¥0，零外网付费调用）
```

运行全量离线测试套件（¥0 费用，零外网付费请求）：
```bash
.venv/bin/pytest -v
```
