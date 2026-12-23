# Meeting Diar — FunASR raw vs 我的管线 实施计划（plan.md）

> 日期：2026-12-23
> 分支：`feat/funasr-raw`（完整项目工作分支）；公开仓库本地 commit `88a8837`
> 权威规范：`docs/2026-12-23-funasr-raw-vs-pipeline/spec.md`（下称“规范文档”）
> 问题来源：旧精简 POC 的失真结果（8 数据集平均 82.86 / 77.34）与 FunASR 默认 raw 基线；结果文件为 `docs/funasr-default-8datasets.json`、`docs/funasr-pipeline-8datasets.json`

## 1. 目标

将“会议说话人分离”的项目叙事从“自研简化 diarization 系统”改为“**在 FunASR raw 结果之上做降 DER 的后处理**”，落地为可复现的 8 数据集对比：

1. **撤下旧 POC**：旧 `meeting-diar-poc` 的简化实现平均 DER 82.86 / 77.34，差于 FunASR raw（34.90 / 24.61），不再作为公开作品。
2. **建立 FunASR raw 基线**：使用 FunASR 1.4.15 默认 diarization（ASR + FSMN-VAD + PUNC + CAM++），在 8 个数据集上得到 34.90 / 24.61。
3. **接入 stage 5**：把完整管线 stage 5 `moss_raw` 的 raw provider 换成 FunASR，其他阶段 1–4、6–10 保留；得到 24.22 / 15.72。
4. **保留下处理消融**：同一份 stage 5 chunk raw（95.77 / 94.88）经过 stage 6–10 后为 24.22 / 15.72，用于单独说明后处理增益。
5. **新仓库与文档落盘**：新仓库提交本地 commit `88a8837`，结果、配置、复现命令与文档可对应；远端发布与旧仓库清理的未完成状态单独记录；MOSS raw 不纳入本次比较。

## 2. 范围

### 2.1 范围内

| 层 | 变更 |
|----|------|
| 模型接入 | 新增 `services/funasr_service.py`，将 FunASR `sentence_info` 映射为 stage 5 的 `moss_segments` |
| 配置 | `config.py` 新增 `provider` 与 `funasr_*` 字段；`config.yaml` 设置 `provider: funasr` |
| stage 5 | `MossRawStage.moss_service` 按 `provider` 选择 MOSSService 或 FunASRService；其余 stage 不变 |
| 评测 | 新增 `scripts/metrics.py`、`scripts/funasr_default_baseline.py`、`scripts/eval_funasr_pipeline.py` |
| 结果 | 输出 8 数据集 raw baseline、B 与附录 A 的 JSON；README 记录最终口径 |
| 仓库 | 新 `meeting-diar-poc` 本地仓库；旧 POC 改为私有并重命名为 `meeting-diar-poc-retired` |

### 2.2 范围外

- MOSS-TD raw 单独基线：不做 raw 对比，也不放进主表；
- bridge 启用效果：本次 B 沿用 post-fix 配置 `bridge.enabled=false`；
- denoise、模型微调、阈值调优、新音频/新标注；
- 已发现基础设施收尾：新仓库远端推送、旧仓库彻底删除、GitHub profile / 简历链接同步；
- 旧 POC 的简化实现继续维护。

## 3. 阶段划分

### Phase 1 — FunASR raw baseline（P0）

| # | 任务 | 对应问题 |
|---|------|---------|
| 1.1 | 配置 FunASR 1.4.15 默认 diarization 参数并保存配置 | baseline |
| 1.2 | 在 8 数据集上运行 raw baseline | 8 数据集 |
| 1.3 | 用原项目 DER 口径输出标准 DER / 重叠感知 DER / Coverage | 口径 |
| 1.4 | 记录模型、device、ncpu、spk_mode、vad_kwargs 等配置 | 可复现 |

**Phase 1 出口**：FunASR raw 8 数据集平均 34.90 / 24.61，Coverage 91.39；配置与逐数据集结果写入 JSON。

### Phase 2 — stage 5 FunASR provider（P0）

| # | 任务 | 对应问题 |
|---|------|---------|
| 2.1 | 新增 `FunASRService`，实现与 MOSSService 同契约的 `transcribe_single()` | 接口 |
| 2.2 | `config.py` 增加 `provider` / `funasr_*` 字段；`config.yaml` 切换 provider | 配置 |
| 2.3 | `MossRawStage` 按 provider 选择 raw 服务 | stage 5 |
| 2.4 | 单数据集 R8007_M8010 验证后，运行 8 数据集 B | 回归 |

**Phase 2 出口**：B（完整管线 stage 1–4 + FunASR raw + stage 6–10）8 数据集平均 24.22 / 15.72，Coverage 97.41；标准 DER 8/8 下降，重叠感知 DER 7/8 下降。

### Phase 3 — 附录 A：同一 chunk raw 的后处理消融（P1）

| # | 任务 | 对应问题 |
|---|------|---------|
| 3.1 | 从 B 的 `03_moss_raw` 读取 stage 5 chunk raw，计算 raw chunk DER | 附录 A |
| 3.2 | 将 chunk raw 与 B 最终结果对照，明确与整段 raw 的区别 | 口径 |

**Phase 3 出口**：chunk raw 95.77 / 94.88 → stage 6–10 后 24.22 / 15.72；结果写入 `docs/funasr-pipeline-8datasets.json`。

### Phase 4 — 仓库与文档（P0/P1）

| # | 任务 | 对应问题 |
|---|------|---------|
| 4.1 | 新公开仓库包含 8 数据集结果、README、脚本与配置 | 仓库 |
| 4.2 | 旧 POC 改为私有并重命名为 `meeting-diar-poc-retired` | 撤下 |
| 4.3 | 写入本目录 `plan.md / spec.md / tasks.md` | 文档 |
| 4.4 | 记录新仓库推送、旧仓库删除、profile/简历同步的未完成状态 | 收尾 |

**Phase 4 出口**：本地 commit `88a8837` 可追踪；文档与结果 JSON 一致；未完成项如实写明。

## 4. 关键设计决策（摘要，详见 spec.md）

1. **主表用 B，附录 A 单列**：主表是整段 FunASR raw（34.90 / 24.61）到完整管线 B（24.22 / 15.72）；附录 A 用同一份 chunk raw（95.77 / 94.88）到 stage 6–10（24.22 / 15.72），不能与主表 raw 混用。
2. **不比较 MOSS raw**：本次 POC 只保留 FunASR raw 与我的程序；MOSS 结果不作为本次表格行。
3. **不自定义 FunASR 阈值**：使用 FunASR 1.4.15 默认 `spk_mode=punc_segment`、`vad_kwargs={}`、`batch_size_s=300`；CPU、`ncpu=4`。
4. **沿用 post-fix 管线配置**：`denoise.enabled=false`、`bridge.enabled=false`、`embedding.service=redimnet2`；不把 bridge 修复混入本次增益归因。
5. **接口约定**：`FunASRService` 返回 `segments`（start/end 秒、speaker_id、text），由 stage 5 的既有格式化逻辑生成 `local_speaker=Sxx`；不改变下游阶段接口。
6. **旧 POC 不再作为公开作品**：旧结果（82.86 / 77.34）只作为“为什么需要重做”的背景，不写入主表。

## 5. 验收标准（固定用例）

| 用例 | 输入 | 预期 |
|------|------|------|
| A. FunASR raw | 8 个音频 + TextGrid | 平均标准 DER 34.90、重叠感知 24.61、Coverage 91.39 |
| B. B 管线 | 8 个音频 + config.yaml（provider=funasr） | 平均标准 DER 24.22、重叠感知 15.72、Coverage 97.41 |
| C. 附录 A | B 的 stage 5 chunk raw | raw chunk 95.77 / 94.88 → stage 6–10 24.22 / 15.72 |
| D. 文档 | docs/2026-12-23-funasr-raw-vs-pipeline/ | 三个文件齐全、数字与 JSON 一致 |

回归案例：

- R8007_M8010：标准 DER 60.29 → 42.93（改善）；重叠感知 35.36 → 36.81（轻微回退，记录不改写）。
- R8008_M8013：标准 DER 58.24 → 25.01；重叠感知 52.64 → 17.48。
- R8009_M8020：标准 DER 17.54 → 14.20；重叠感知 13.08 → 9.43。
- R8003_M8001：标准 DER 26.75 → 23.33；重叠感知 15.33 → 11.17。

## 6. 风险与缓解

| 风险 | 缓解 |
|------|------|
| 主表不是单变量 ablation：整段 raw vs chunk raw + 完整管线 | 附录 A 单列同一 chunk raw 的 stage 6–10 增益；文档写明不能混用 |
| B 沿用 `bridge.enabled=false`，桥接效果未被验证 | 在 README/spec 明确配置；启用 bridge 另做实验 |
| 音频、模型、评估集不随仓库分发 | 文档给出原项目路径/模型名与命令；结果 JSON 保留配置 |
| 新仓库远端 push 失败、旧仓库删除受 `delete_repo` 权限限制 | 在 tasks 中标记未完成；不伪称已发布/已删除 |
| 新仓库无自动化测试 | 不虚构 pytest；验收以 8 数据集结果、CLI smoke 与文档一致性为准 |

## 7. 质量门禁（每阶段出口必过）

```bash
# 文档落盘与链接检查
Get-ChildItem docs\2026-12-23-funasr-raw-vs-pipeline

# 脚本/CLI 可加载（已执行）
python scripts/funasr_default_baseline.py --help
python scripts/eval_funasr_pipeline.py --help
python main.py --help

# 结果文件校验：数字与 docs/*.json 一致
# 说明：本仓库没有 tests/；本次不新增自动化测试，不声称 pytest 通过
```