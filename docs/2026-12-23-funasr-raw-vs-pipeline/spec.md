# Meeting Diar — FunASR raw vs 我的管线 技术规格（spec.md）

> 配套 `plan.md`（阶段划分）与 `tasks.md`（任务清单）。
> 规则语义与结果口径的唯一权威来源：`plan.md`；本文件描述**代码层落地设计**与实际配置。
> 本次工作只保留 FunASR raw 与我的管线；MOSS-TD raw 不在范围内。

## 1. 模块布局

```
F:\learn\poc\meeting-diar-poc-v2\
├── main.py                              # CLI 入口（原完整项目入口）
├── config.yaml                          # provider=funasr 的实验配置
├── pyproject.toml                       # 依赖与包配置
├── README.md                            # 最终两行主表与方法说明
├── src/meeting_minutes_agent/
│   ├── config.py                        # MOSSConfig 增加 provider / funasr_* 字段
│   ├── services/
│   │   ├── funasr_service.py            # 新增：FunASR raw 转写服务
│   │   └── moss_service.py              # 原 MOSS 服务（保留，未被本次配置使用）
│   ├── stages/moss_td/
│   │   ├── moss_raw_stage.py            # 新增 provider 分支
│   │   └── ...                          # stage 1-4 / 6-10 原实现
│   └── ...                              # 其余完整管线模块
├── scripts/
│   ├── funasr_default_baseline.py        # FunASR raw 8 数据集基线
│   ├── eval_funasr_pipeline.py           # B 与附录 A 指标
│   └── metrics.py                        # 标准 / 重叠感知 DER + Coverage
└── docs/
    ├── funasr-default-8datasets.json     # raw baseline 配置 + 逐数据集结果
    ├── funasr-pipeline-8datasets.json    # B / 附录 A 结果
    └── 2026-12-23-funasr-raw-vs-pipeline/
        ├── plan.md
        ├── spec.md
        └── tasks.md
```

新仓库只包含本次 benchmark 所需的源码、脚本与文档；不包含音频、模型、数据库、私有评估集。

## 2. 配置 schema

### 2.1 管线配置（`config.yaml`）

```yaml
denoise:
  enabled: false                 # 本次关闭

bridge:
  enabled: false                 # 沿用 2026-12-22 post-fix 验证配置
  compute_when_disabled: false

embedding:
  service: redimnet2             # redimnet2 ONNX embedding

split:
  target_len: 240.0
  min_len: 120.0
  max_len: 240.0
  search_window: 60.0
  prefer_silence_dur: 3.0
  fallback_silence_dur: 2.0
  hard_overlap: 3.0

moss:
  provider: funasr               # 本次开关：stage 5 使用 FunASR raw
```

实际 `config.yaml` 只显式设置 `provider: funasr`；其余 `funasr_*` 使用 `config.py` 中 `MOSSConfig` 的默认字段（本地运行时可覆盖为实际模型路径）：
`funasr_asr_model` = `./models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`、`funasr_vad_model` = `./models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch`、`funasr_punc_model` = `./models/iic/punc_ct-transformer_cn-en-common-vocab471067-large`、`funasr_spk_model` = `./models/iic/speech_campplus_sv_zh-cn_16k-common`、`funasr_device` = `cpu`、`funasr_ncpu` = 4。

**配置不变量**：`provider=funasr` 时，stage 5 必须使用 FunASRService；其他阶段顺序与接口不变。`denoise.enabled=false`、`bridge.enabled=false` 时，B 的结果不能归因于 denoise 或 bridge。模型路径必须存在，否则 FunASR 构造失败；本地运行前需把 `funasr_*` 路径指向实际模型目录。

### 2.2 FunASR raw baseline 配置（脚本参数）

- FunASR `1.4.15`；device=`cpu`；ncpu=`4`；hub=`ms`；
- ASR：`paraformer-zh` alias（`name_maps_from_hub.py` 映射到 `speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`）；
- VAD：`fsmn-vad`（FSMN-VAD，**不是** Silero）；
- PUNC：`ct-punc`；
- SPK：`cam++`（`iic/speech_campplus_sv_zh-cn_16k-common`）；
- `spk_mode=punc_segment`（默认）；`vad_kwargs={}`；`batch_size_s=300`；没有自定义聚类阈值或后处理。

## 3. 核心流程

### 3.1 FunASR raw baseline（`scripts/funasr_default_baseline.py`）

```
AutoModel(model=asr, vad_model=vad, punc_model=punc, spk_model=spk)
  → generate(audio)
  → result[0]["sentence_info"]
  → [{"start": ms/1000, "end": ms/1000, "spk": int, "text": ...}]
  → Segment(start, end, f"spk{spk}")
  → metrics() / JSON
```

脚本不经过本仓库的 VAD / 切分 / 聚类 / 桥接；输入整段音频（8 声道 WAV 先下混单声道）。

### 3.2 我的程序（B，stage 1–10）

```
denoise(off)
→ vad_silence_derivation (Silero)
→ three_level_split (target=240,min=120,max=240)
→ bridge_cache_builder (enabled=false)
→ moss_raw（provider=funasr；逐 chunk 调 FunASR）
→ merge_adjacent_segments
→ segment_embedding_extractor (redimnet2)
→ layer2_cluster (cAHC)
→ bridge_validation (enabled=false)
→ final_merge_dedup
→ 08_final/final_transcript.json
```

**stage 5 接入点**：

- `MossRawStage.moss_service` 读取 `cfg.provider`；为 `funasr` 时懒加载 `FunASRService`，否则使用 `MOSSService`；
- `FunASRService.transcribe_single()` 返回与 MOSS 相同的整体结构：`{"segments": [...], "error": None, "_inference_time", "_prefill_tokens": 0, "_truncated": False}`；
- `FunASRService` 将 `sentence_info` 的 `start/end` 毫秒转秒，`spk + 1` 作为 1-based `speaker_id`，文本放入 `text`；后续 `_format_segments` 生成 `local_speaker=S01…`；
- 单 chunk 失败被捕获并返回 `error` + 空 segments，不影响其他 chunk（与 MOSS 服务一致）。

**不变式**：stage 5 之外的阶段、接口、评分与顺序保持不变；B 不是只做后处理的 A 版，A 是单独消融。

### 3.3 附录 A：同一 chunk raw 的后处理消融

`scripts/eval_funasr_pipeline.py` 读取 B 运行目录：

1. `03_moss_raw/chunk_*_moss_raw.json` 的 stage 5 segments（start/end 相对 chunk，需加 `chunk_start`）；
2. 为 raw chunk 的每个 speaker 标签加 chunk 前缀 `C{chunk_id}`（因为每个 chunk 的 Sxx 独立）；
3. 计算 `funasr_raw_chunks`；
4. 读取 `08_final/final_transcript.json` 的 `global_speaker` 段，计算 `funasr_chunks_plus_program`；
5. 输出与整段 raw baseline 的对照，但**不混算**。

## 4. 数据层

### 4.1 stage 5 输出（`03_moss_raw/chunk_XXX_moss_raw.json`）

```json
{
  "chunk_id": 0,
  "chunk_start": 0.0,
  "chunk_end": 240.0,
  "raw_output": {
    "segments": [
      {"speaker_id": 1, "local_speaker": "S01", "start": 0.48, "end": 0.6, "text": "…", "confidence": 1.0}
    ]
  }
}
```

FunASR `sentence_info` 的 `spk=0/1/2` 被映射为 `speaker_id=1/2/3` → `S01/S02/S03`；时间相对 chunk 起点，下游按 `chunk_start` 加偏移。

### 4.2 最终输出（`08_final/final_transcript.json`）

```json
{
  "meeting_id": "…",
  "total_speakers": 4,
  "segments": [
    {"global_speaker": "G01", "start": 0.48, "end": 27.0, "text": "…", "source_chunk": 0}
  ]
}
```

### 4.3 结果 JSON schema

- `docs/funasr-default-8datasets.json`：`config`（FunASR 版本、模型路径/alias、device、ncpu、spk_mode、vad_kwargs、generate_kwargs）+ `rows`（每个数据集 n_segments、n_speakers、metrics）；
- `docs/funasr-pipeline-8datasets.json`：`rows`（每个数据集的 raw_full、raw_chunks、chunks_plus_program）+ `summary` + `config`；
- 指标键：`standard_der`、`overlap_aware_der`、`coverage`、`n_speakers` 等。

## 5. 评测模块（`scripts/metrics.py`）

10ms 帧；标准 DER 与重叠感知 DER 沿用原项目 `evaluation/scripts/ab_compare/core/der.py` 口径：

- **标准 DER**：真值每帧取 tier 顺序第一个说话人；分母是 GT 语音帧数；hyp 单标签；
- **重叠感知 DER**：重叠帧只要 hyp 命中任意一个 GT 说话人就正确；分母为 GT speaker-frames；
- **Coverage**：假设覆盖的参考语音帧 / 参考语音总帧；
- 说话人匹配使用贪心匹配（与原脚本一致）；未使用匈牙利匹配。

结果对照：

| 输入 | 标准 DER | 重叠感知 DER | Coverage |
|---|---:|---:|---:|
| FunASR raw（整段） | 34.90 | 24.61 | 91.39 |
| FunASR raw + B | 24.22 | 15.72 | 97.41 |
| 附录 A：chunk raw | 95.77 | 94.88 | 93.69 |
| 附录 A：chunk raw + stage 6–10 | 24.22 | 15.72 | 97.41 |

## 6. 失败与降级

- FunASR 模型路径不存在/依赖缺失：启动阶段直接失败，不静默降级到 MOSS；需修正 `funasr_*`；
- 单 chunk FunASR 推理异常：`FunASRService` 捕获异常，返回 `error` 与空 segments，与 MOSSService 的 per-chunk 容错一致；
- `provider` 未设置或为其他值：使用原 MOSS 路径（默认 `provider=moss`）；本次所有结果均为 `provider=funasr`；
- `bridge.enabled=false`：bridge cache/validation 不产生 merge/split；本次 B 的增益不能归因于 bridge。

## 7. 配置层

- `MOSSConfig` 新增 `provider: str = "moss"` 与 `funasr_*` 字段（默认选项）；
- `config.yaml` 设置 `provider: funasr`；
- `FunASRService` 从 `MOSSConfig` 读取模型路径与 CPU/ncpu；
- `MossRawStage` 不再硬编码 MOSSService，保留原 MOSS 路径作为可选 provider。

## 8. 测试与验证矩阵

| 文件 / 验证 | 变更或结果 |
|---|---|
| `scripts/funasr_default_baseline.py` | 8 数据集 raw baseline；已运行 |
| `scripts/eval_funasr_pipeline.py` | B / 附录 A；已运行 |
| `scripts/metrics.py` | 标准 / 重叠感知 DER / Coverage；与结果 JSON 共用 |
| `docs/funasr-default-8datasets.json` | 配置 + 8 行 raw 结果 |
| `docs/funasr-pipeline-8datasets.json` | B + 附录 A 结果与 summary |
| 单元测试 | **未新增**；新仓库没有 `tests/` 目录，不伪造 pytest 结果 |
| CLI smoke | `python scripts/... --help`、`python main.py --help` 已加载成功 |

## 9. 删除 / 遗留清单

| 位置 | 内容 |
|---|---|
| 旧 `meeting-diar-poc` | 简化实现不再对外；已改为私有并重命名为 `meeting-diar-poc-retired`；彻底删除待权限确认 |
| `moss_service.py` | 保留为可选 provider，本次不用于 B |
| `config_funasr_raw_1..3.yaml` | 运行用临时隔离配置，不在新仓库中提交 |
| `docs/funasr-...-8datasets.json` | 保留为结果证据，不删除 |
| 旧 POC 的 39.73 / 24.50 | 不写入本次主表，只在历史上下文中提及 |
