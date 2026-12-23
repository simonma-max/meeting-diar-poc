# Meeting Minutes Agent — `src/` 架构文档

> 将会议录音（上海话 + 普通话）自动转写为结构化 Markdown 会议纪要。
> 当前唯一主管线：`meeting_moss_v2`（MOSS-TD 跨 chunk 说话人一致性管线）

---

## 1. 架构总览

```
main.py (CLI 入口)
  │
  ▼
MeetingPipeline (pipeline.py)
  │
  ├── config.yaml ──→ Pydantic AppConfig 加载与校验 (config.py)
  │
  ├── PipelineStore (storage/db.py)
  │   └── SQLite: jobs / stage_runs / artifacts / metrics / logs / transcriptions
  │
  ├── StageRunner (orchestration/stage_runner.py)
  │   ├── UPSTREAM_DEPS: 阶段间产物依赖图
  │   ├── STAGE_OUTPUTS: 阶段结果 → context key 映射
  │   └── DAG Runner: 多变体并行运行管线 (run_pipeline)
  │
  ├── STAGE_REGISTRY (orchestration/stage_registry.py)
  │   └── {config_key → (stage_name, stage_class, config_section)}
  │
  ├── JobManager (orchestration/job_manager.py)
  │   └── job_key 生命周期管理 + 断点续传
  │
  ├── Self.stages (预实例化 stage dict)
  │   ├── stage0 → DenoiseStage
  │   ├── stage7_5 → CorrectionStage
  │   ├── stage8 → MinutesStage
  │   └── correction / minutes → 别名
  │
  └── Output modes (mode-based execution)
      ├── full   → 端到端音频→纪要
      ├── asr    → 音频→文字稿（跳过 LLM）
      ├── report → 文字稿→结构化纪要
      └── srt    → 全链路 + SRT 字幕
```

### 1.1 管线类型

| 类型 | 状态 | 说明 |
|------|------|------|
| **`meeting_moss_v2`** | **唯一可用** | 13 阶段完整管线（见 §2） |
| `meeting_baseline` | 废弃 | FunASR 全链路，已从配置移除 |
| `meeting_moss` | 废弃 | 旧版 MOSS CLI 管线，已从配置移除 |

### 1.2 执行模式

| Mode | 说明 | 流程 |
|------|------|------|
| `full` | 端到端 | 音频→denoise→VAD→split→bridge→MOSS→embedding→layer1→layer2→bridge_val→dedup→correction→minutes |
| `asr` | 快速转写 | 同上，跳过 correction + minutes |
| `report` | 基于已有转写 | 从 `sentences` 恢复 context → correction → minutes |
| `srt` | 字幕输出 | 全链路 + SRT 字幕生成 |

---

## 2. 阶段链（`meeting_moss_v2`）

```
denoise → vad_silence_derivation → three_level_split → bridge_cache_builder
  → moss_raw → merge_adjacent_segments → segment_embedding_extractor
  → layer1_repair → local_speaker_embedding → layer2_cluster
  → bridge_validation → final_merge_dedup → correction → minutes
```

| 阶段 | Registry Key | 配置段 | 输入 | 输出 |
|------|-------------|--------|------|------|
| 0 | `denoise` | `denoise` | `AudioInput` | `AudioInput` (去噪后) |
| 1 | `vad_silence_derivation` | `silero_vad` | `speech_segments` | `silence_segments` |
| 2 | `three_level_split` | `split` | `silence_segments` | `chunks`, `split_points` |
| 3 | `bridge_cache_builder` | `bridge` | `split_points`, `audio` | `bridge_caches` |
| 4 | `moss_raw` | `moss` | `chunks` | `chunks` (含 `moss_segments`) |
| 4.5 | `merge_adjacent_segments` | `merge_adjacent_segments` | `chunks` | `chunks` (合并相邻同说话人) |
| 5 | `segment_embedding_extractor` | `embedding` | `chunks`, `audio` | `segment_embeddings` (npz) |
| 6 | `layer1_repair` | `layer1_dbscan` | `chunks` | `chunks` (DBSCAN 修复) |
| 7 | `local_speaker_embedding` | `embedding` | `chunks`, `segment_embeddings` | `local_speaker_embeddings` |
| 8 | `layer2_cluster` | `layer2_cahc` | `local_speaker_embeddings` | `cluster_mapping`, `global_clusters` |
| 9 | `bridge_validation` | `bridge` | `split_points`, `cluster_mapping` | `cluster_mapping` (更新), `bridge_conflicts` |
| 10 | `final_merge_dedup` | `output` | `chunks`, `cluster_mapping` | `final_segments` |
| 11 | `correction` | `llm` | `final_segments` | 纠错后 `sentences` |
| 12 | `minutes` | `llm` | `sentences`, `speaker_map` | `MeetingReport` |

---

## 3. 产出物

### 3.1 文件系统产物（`output/<meeting_dir>/`）

```
output/<meeting_dir>/
├── 01_vad/                      # Stage 1: VAD 静音段
│   └── vad_silence_points.json
├── 02_split/                    # Stage 2: 音频分 chunk
│   ├── chunks/                  # 独立 chunk WAV 文件
│   ├── split_points.json
│   ├── chunks.json
│   └── split_quality_report.json
├── 03_moss_raw/                 # Stage 4: MOSS 原始转写
│   ├── chunk_XXX_moss_raw.json
│   └── moss_raw_manifest.json
├── 04_layer1_repair/            # Stage 6: DBSCAN 修复
│   ├── layer1_manifest.json
│   └── chunk_XXX_layer1.json
├── 05_embeddings/               # Stage 5+7: 声纹嵌入
│   ├── local_speaker_embeddings.npz      # 段级嵌入矩阵
│   ├── local_speaker_index.json          # 嵌入索引
│   ├── global_speaker_embeddings.npz     # 说话人聚合嵌入
│   └── local_speaker_aggregated.json     # Layer2 输入
├── 06_layer2_cluster/           # Stage 8: 全局聚类
│   ├── global_speaker_mapping.json       # local_speaker → global_cluster
│   ├── global_clusters.json              # 聚类中心与成员
│   └── cluster_centers.npz               # 聚类中心矩阵
├── 07_bridge_validation/        # Stage 9: Bridge 冲突检测
│   └── bridge_conflicts.json
├── 08_final/                    # Stage 10: 最终输出
│   ├── final_transcript.json           # 最终转录（排序、合并、去重）
│   ├── id_mapping_trace.json           # ID 映射追踪
│   └── anomalies.json                  # 异常检测（长段、空文本、快速切换）
├── 09_audit/                    # 审计日志
│   └── quality_report.json           # coverage + split_ratio 指标
├── internal/                    # LLM 中间数据
│   ├── stage_trace.json            # 各阶段产物统计
│   └── topics.json                 # 议题分割中间结果
├── _transcript.md               # 最终时间线转录稿
├── _raw_transcript.md           # 未纠错转录稿
├── _minutes.md                  # 结构化会议纪要
└── *.json                       # 其他中间产物
```

### 3.2 数据结构

| 类型 | 文件 | 说明 |
|------|------|------|
| `SpeechSegment` | `vad_silence_points.json` | VAD 检测到的语音区间 |
| `SplitPoint` | `split_points.json` | 切分点（含 level、bridge 相似度） |
| `BridgeCache` | 内存 / `bridge_conflicts.json` | 切分点左右声纹嵌入 + 相似度 |
| `TranscribedSegment` | `chunk_XXX_moss_raw.json` | MOSS 转写结果 |
| `Sentence` | `final_transcript.json` | 按说话人合并后的句子（含纠错） |
| `MeetingReport` | `_minutes.md` | 结构化纪要（meta + topics + summary） |

---

## 4. 数据库（`data/pipeline.db`）

SQLite 数据库，WAL 模式，封装于 `PipelineStore` 类。Schema 定义在 `scripts/schema.sql`。

### 4.1 表结构

| 表名 | 主键 | 说明 |
|------|------|------|
| **`jobs`** | `job_key` (TEXT) | 任务记录。`job_key = {content_hash}_{pipeline_type}_v{version}` |
| **`stage_runs`** | `run_id` (INTEGER) | 阶段运行历史。同 job+stage 可有多条（失败重试） |
| **`artifacts`** | `artifact_id` (INTEGER) | 阶段产物。UNIQUE(job_key, stage_name, model_scope)，UPSERT 语义 |
| **`metrics`** | `metric_id` (INTEGER) | 细粒度指标（duration_ms、cache_hit 等） |
| **`logs`** | `log_id` (INTEGER) | 结构化日志（INFO/ERROR，按 job_key 查询） |
| **`job_tags`** | (job_key, tag) | Job 标签（排除清理） |
| **`transcriptions`** | `job_key` (TEXT) | 两段式 Pipeline 的音频→文字产物持久化 |
| **`speaker_profiles`** | `profile_id` (TEXT) | 声纹档案（人） |
| **`speaker_embeddings`** | `embedding_id` (TEXT) | 声纹样本（多状态） |
| **`speaker_occurrences`** | `occurrence_id` (INTEGER) | 会议中 speaker 归属 |
| **`pending_replacements`** | `id` (INTEGER) | 待人工确认的声纹替换 |
| **`meeting_attendees`** | `id` (INTEGER) | 会议-参会人关系 |

### 4.2 Jobs 表详解

| 字段 | 说明 |
|------|------|
| `job_key` | `"570fc376_meeting_moss_v2__campplus_v3"` |
| `audio_content_hash` | 音频内容 SHA256 前 8 位 |
| `audio_version` | `--force` 递增版本号 |
| `pipeline_type` | `"meeting_moss_v2"` |
| `config_hash` | 配置变更指纹 |
| `config_json` | 完整配置快照（JSON） |
| `meta_input_json` | meta.yaml 内容 |
| `status` | `pending` / `running` / `success` / `failed` |
| `error` | 错误信息 |

### 4.3 Stage Runs 表详解

| 字段 | 说明 |
|------|------|
| `job_key` | 关联 jobs |
| `stage_name` | 阶段名（如 `"moss_raw"`） |
| `stage_key` | 阶段内容指纹（DAG cache 变体指纹） |
| `input_hash` | `audio_hash:config_hash:upstream_sig`，缓存精确匹配键 |
| `output_hash` | 产物 SHA256 |
| `duration_ms` | 执行耗时 |
| `model_scope` | 声纹模型范围（AB 测试跨模型缓存隔离） |
| `metrics_json` | 阶段执行汇总 |

### 4.4 Artifacts 表详解

| 字段 | 说明 |
|------|------|
| `job_key` | 关联 jobs |
| `stage_name` | 阶段名 |
| `artifact_type` | `"json"` / `"audio"` / `"binary"` |
| `data_json` | 小数据产物（JSON 序列化） |
| `file_path` | 大数据产物路径（npz、WAV 等） |
| `compression` | `"none"` / `"gzip"` |
| `checksum` | SHA256 校验 |
| `model_scope` | 声纹模型范围（`""`=共享，`"campplus"` 等） |

### 4.5 缓存机制

```
StageRunner.run_stage()
  ├── 1. 计算 input_hash = audio_hash : config_hash : upstream_sig
  ├── 2. 查询 stage_runs WHERE status='success' AND input_hash=...
  ├── 3. 命中 → load_artifact() → 反序列化 → 更新 context → 跳过执行
  └── 4. 未命中 → 执行 stage → save_artifact() → 记录 stage_runs
```

- **阶段 1-4**（denoise / vad / split / bridge）：跨模型共享缓存
- **阶段 5+**（embedding / layer1 / layer2 / bridge_val / dedup）：按 `model_scope` 隔离
- **`--force`**：版本号递增，跳过跨 job 缓存查找

### 4.6 Transcriptions 表（两段式）

| 字段 | 说明 |
|------|------|
| `job_key` | 与 jobs.job_key 一致 |
| `sentences_json` | `json.dumps([asdict(s) for s in sentences])` |
| `speaker_map_json` | 说话人映射 |
| `meta_json` | 会议元数据 |
| `sentence_count` | 句子数 |
| `speaker_count` | 唯一说话人数 |
| `total_chars` | 总字符数 |

---

## 5. 服务层（`services/`）

| 服务 | 模型 | 用途 |
|------|------|------|
| `MOSSService` | `MOSS-Transcribe-Diarize-Q6_K.gguf` (0.9B) | 会议转写 + 说话人分离 |
| `SileroService` | Silero VAD | 语音活动检测 |
| `FSMNService` | FSMN VAD | VAD 备用 |
| `LLMService` | OpenAI 兼容 API (llama.cpp) | 文本纠错、纪要生成、议题分割 |
| `Denoise` | MossFormerGAN-SE-16K (ONNX) | 音频去噪 |
| `CAM++ Embedding` | 192 维 | 说话人声纹嵌入（默认） |
| `ReDimNet2 Embedding` | 192 维 | 替代声纹模型 |
| `eres2net Embedding` | 512 维 | 替代声纹模型 |

---

## 6. 提示词系统（`prompts/`）

Jinja2 模板，通过 `prompts/loader.py` 加载。

| 模板 | 用途 |
|------|------|
| `system_common.j2` | LLM 系统提示（通用） |
| `user_correction_batch.j2` | 文本纠错（批量） |
| `user_topic_segment.j2` | 议题分割 |
| `user_topic_assign.j2` | 议题分配 |
| `user_opinion_summarize.j2` | 观点摘要 |
| `user_opinion_topic_summarize.j2` | 议题观点汇总 |
| `user_resolution.j2` | 决议/行动项提取 |
| `user_summary_generate.j2` | 全文摘要生成 |
| `user_timeline_summary.j2` | 时间线摘要 |
| `user_translate_batch.j2` | 批量翻译 |

---

## 7. 配置系统（`config.py`）

Pydantic `AppConfig` 类，从 `config.yaml` 加载和校验。当前 `config.yaml` 按 ASR / 共享基础设施 / REPORT 三段组织：

- ASR：`audio`, `denoise`, `silero_vad`, `split`, `moss`, `bridge`, `merge_adjacent_segments`, `embedding`（含 `campplus`, `redimnet2`, `eres2net`）, `layer2_cahc`, `output`
- 共享 / 基础设施：`language`, `performance`, `paths`, `logging`, `storage`, `retention`, `ab_test`, `run`, `quality`, `pipeline_types`
- REPORT：`llm`, `timeline`, `subtitles`, `report_templates`

旧管线配置（`fsmn_vad`, `overlap_separation`, `diarization`, `intersection`, `asr`, `aligner`, `enrichment` 等）已移除；MOSS-TD 是唯一转录管线。

---

## 8. 存储层（`storage/`）

| 模块 | 说明 |
|------|------|
| `db.py` | `PipelineStore` — SQLite 操作封装（CRUD + 迁移） |
| `artifact_store.py` | `ArtifactStore` — 产物文件存储（JSON / gz / audio / binary） |
| `speaker_store.py` | `SpeakerStore` — 说话人确认状态管理（confirmed > pending_review > fallback） |
| `cleanup.py` | 清理工具 |

---

## 9. API 层（`api/`）

FastAPI 应用，提供 HTTP 接口：

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/transcribe` | POST | 同步转录（短音频 < 5min） |
| `/transcribe/async` | POST | 异步转录（提交 job） |
| `/jobs` | GET | 列出所有任务 |
| `/jobs/{job_id}` | GET | 查询任务状态 |
| `/jobs/{job_id}/result` | GET | 获取任务结果 |
| `/speakers` | GET/POST/PUT/DELETE | 说话人管理 |

---

## 10. 数据流（简化）

```
AudioInput (waveform + sample_rate + path)
  │
  ▼ denoise
AudioInput (denoised or original)
  │
  ▼ vad_silence_derivation
silence_segments: list[SilenceSegment]
  │
  ▼ three_level_split
chunks: list, split_points: list[SplitPoint]
  │
  ▼ bridge_cache_builder
split_points (enriched with BridgeCache: left_emb, right_emb, sim, quality)
  │
  ▼ moss_raw
chunks (enriched with moss_segments: speaker_id, start, end, text)
  │
  ▼ segment_embedding_extractor
segment_embeddings: npz matrix + index
  │
  ▼ layer1_repair (DBSCAN + rule repair)
chunks (repaired intra-chunk speaker labels)
  │
  ▼ local_speaker_embedding
local_speaker_embeddings: per-speaker aggregated embeddings
  │
  ▼ layer2_cluster (cAHC)
cluster_mapping: dict[local_speaker → global_cluster_id]
  │
  ▼ bridge_validation
cluster_mapping (updated), bridge_conflicts: list
  │
  ▼ final_merge_dedup
final_segments: list[Sentence] (sorted, merged, deduplicated)
  │
  ▼ correction (LLM)
sentences (corrected, with text_original)
  │
  ▼ minutes (LLM + Jinja2)
MeetingReport (meta + topics + summary + markdown)
  │
  ▼ _finalize
_transcript.md, _raw_transcript.md, _minutes.md
```

---

## 11. 关键类型（`schemas.py`）

| 类型 | 用途 |
|------|------|
| `AudioInput` | 音频输入（waveform, sample_rate, path, duration） |
| `SpeechSegment` | VAD 语音区间（start, end, source, confidence） |
| `TranscribedSegment` | ASR 转写片段（speaker_id, text, start, end） |
| `Sentence` | 按说话人合并的句子（含纠错字段、声纹匹配字段） |
| `MeetingMeta` | 会议元信息（title, datetime, attendees, topics） |
| `TopicBlock` | 议题块（title, opinions, resolution） |
| `Opinion` | 发言（speaker, text） |
| `MeetingReport` | 最终报告（meta + topics + summary + markdown） |
| `MeetingResult` | 整体结果（vad_segments + sentences + report + markdown） |

---

## 12. 分支管理

```
git switch master && git pull
git switch -c <branch-prefix>/<short-desc>
  ├── feature/<描述>    — 新功能
  ├── fix/<描述>        — Bug 修复
  └── refactor/<描述>   — 重构 / chore
```

开发文档要求：
- **新功能**：`docs/<date>_<topic>/plan.md` + `spec.md` + `tasks.md`
- **Bug 修复**：无需文档，直接修复

质量门禁（合并前必须通过）：
1. `uv run pytest tests/ -v -m "not e2e"`
2. `uv run ruff check . --fix`
3. `uv run ruff format .`
4. `uv run pyright`
