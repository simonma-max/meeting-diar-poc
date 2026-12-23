# Meeting Diar — FunASR raw vs 我的管线 任务清单（tasks.md）

> 阶段划分与出口标准见 `plan.md`；技术设计见 `spec.md`。
> 日期：2026-12-23；完整项目分支 `feat/funasr-raw`；公开仓库 commit `88a8837`（已推送）。
> 本仓库没有自动化测试套件；验收以 8 数据集结果、脚本 CLI smoke 与文档一致性为准，不虚构 pytest 结果。

## Phase 1 — FunASR raw baseline（P0）

- [x] **1.1 配置 FunASR 默认 diarization**
  - 记录 FunASR `1.4.15`、ASR `paraformer-zh`（SeacoParaformer）、FSMN-VAD、CT-Punc、CAM++；
  - 采用 `spk_mode=punc_segment`、`vad_kwargs={}`、`batch_size_s=300`、CPU/ncpu=4，无自定义阈值。

- [x] **1.2 跑完 8 数据集 raw baseline**
  - 数据集：R8001_M8004 / R8003_M8001 / R8007_M8010 / R8007_M8011 / R8008_M8013 / R8009_M8018 / R8009_M8019 / R8009_M8020；
  - 结果写入 `docs/funasr-default-8datasets.json`。

- [x] **1.3 指标与配置记录**
  - 平均：标准 DER **34.90%**、重叠感知 **24.61%**、Coverage **91.39%**；
  - 模型、device、ncpu、hub、模型路径与默认参数均写入结果 JSON 的 `config`。

**Phase 1 出口**（2026-12-23）：8 个数据集 raw baseline 结果与配置已落盘。

## Phase 2 — stage 5 FunASR provider（P0）

- [x] **2.1 新增 FunASRService**
  - `src/meeting_minutes_agent/services/funasr_service.py`；
  - 实现与 MOSSService 同契约的 `transcribe_single()`：`sentence_info` → `segments`；
  - `start/end` 毫秒转秒；`spk + 1` 映射为 1-based `speaker_id`；异常按 chunk 隔离。

- [x] **2.2 配置字段与 provider 分支**
  - `config.py` 新增 `provider` 和 `funasr_*` 字段；
  - `config.yaml` 设置 `provider: funasr`；
  - `MossRawStage.moss_service` 按 provider 选择 FunASRService / MOSSService。

- [x] **2.3 单数据集验证**
  - R8007_M8010 跑通 stage 1–10，确认各 stage 可衔接、输出 `08_final/final_transcript.json`；
  - 之后全量跑 8 数据集。

- [x] **2.4 全量 B 对比**
  - 完整管线 = stage 1–4 + FunASR raw + stage 6–10；
  - 结果：标准 DER **24.22%**、重叠感知 **15.72%**、Coverage **97.41%**；
  - 标准 DER 8/8 下降；重叠感知 7/8 下降；R8007_M8010 35.36 → 36.81 轻微回退已保留；
  - 配置沿用 `denoise.enabled=false`、`bridge.enabled=false`、`embedding.service=redimnet2`。

**Phase 2 出口**（2026-12-23）：B 的 8 数据集结果写入 `docs/funasr-pipeline-8datasets.json`（含 `rows`、`summary`、`config`）。

## Phase 3 — 附录 A：chunk raw 后处理消融（P1）

- [x] **3.1 读取 stage 5 chunk raw**
  - 从 B 运行目录的 `03_moss_raw/chunk_*_moss_raw.json` 读取 segments；
  - 时间加 `chunk_start`；speaker 标签加 `C{chunk_id}` 前缀，避免把不同 chunk 的 S01 误当成同一人。

- [x] **3.2 输出 A 对照**
  - chunk raw：标准 DER **95.77%**、重叠感知 **94.88%**、Coverage **93.69%**；
  - stage 6–10 后：24.22 / 15.72 / 97.41；
  - 与主表整段 FunASR raw（34.90 / 24.61）分开说明，不混算。

**Phase 3 出口**（2026-12-23）：附录 A 数字与 B 结果均写入 `docs/funasr-pipeline-8datasets.json`。

## Phase 4 — 仓库、结果与文档（P0/P1）

- [x] **4.1 公开仓库本地化**
  - 新本地仓库 `F:\learn\poc\meeting-diar-poc-v2`，本地 commit `88a8837`；
  - `README.md` 仅保留“FunASR raw → 我的程序”两行主表与附录 A；
  - `config.yaml` 使用 `provider: funasr`；不包含模型/音频/数据库。

- [x] **4.2 旧 POC 撤下**
  - 旧公开仓库改为私有并重命名为 `meeting-diar-poc-retired`；
  - 旧简化实现不再作为公开作品，旧 82.86 / 77.34 结果不作为本次结论；
  - 已确认新仓库名 `meeting-diar-poc` 可用于发布。

- [x] **4.3 写入本次开发文档**
  - 本目录 `plan.md`、`spec.md`、`tasks.md` 已创建；
  - 数字、配置、阶段名、文件路径与仓库结果对应。

- [x] **4.4 发布与遗留清理（部分完成）**
  - [x] 新仓库远端 push 成功，`main` 已上线（含 docs/ 与任务清单）；
  - [x] GitHub profile 与 6 份简历中的 Meeting 指标已在本地同步；
  - [x] profile 仓库远端 push 与最终远端确认（commit ed52dff）；
  - [ ] `meeting-diar-poc-retired` 的彻底删除需 `delete_repo` 权限，尚未完成。

**Phase 4 出口**：文档已落盘；新仓库已推送；GitHub profile 已推送、6 份简历已本地同步；旧仓库删除仍以未完成状态明确记录，不伪装为已删除。

## 收尾

- [x] **文档落盘**
  - [x] `plan.md`
  - [x] `spec.md`
  - [x] `tasks.md`

- [x] **结果一致性检查**
  - [x] `docs/funasr-default-8datasets.json` 与 `docs/funasr-pipeline-8datasets.json` 存在；
  - [x] 主表 34.90/24.61 → 24.22/15.72 与 JSON 一致；
  - [x] 附录 A 95.77/94.88 → 24.22/15.72 与 JSON 一致；
  - [x] 未把旧 POC 的 39.73/24.50 或 82.86/77.34 写成当前主表。

- [ ] **最终质量门禁（按当前仓库能力）**
  - [x] `scripts/funasr_default_baseline.py --help` 可加载；
  - [x] `scripts/eval_funasr_pipeline.py --help` 可加载；
  - [x] `main.py --help` 可加载；
  - 说明：本仓库没有 `tests/`；本次不新增自动化测试，未运行 `pytest`，不声明测试通过。

- [x] **Git 操作**
  - [x] 新仓库本地 commit `88a8837` 已创建；
  - [x] 新仓库远端 push（main 已上线）；
  - [x] 文档本地提交（commit 0803495）；
  - [x] profile 仓库发布（commit ed52dff，已 push）；
  - [ ] 旧仓库 `meeting-diar-poc-retired` 彻底删除（需 `delete_repo` 权限）。