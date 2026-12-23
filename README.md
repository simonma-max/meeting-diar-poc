# meeting-diar-poc

> **FunASR raw vs 我的说话人分离后处理管线**，在同一批 8 个中文会议数据集上对比。
>
> **定稿结果：标准 DER 34.90% → 24.22%；重叠感知 DER 24.61% → 15.72%。**

---

## 定稿结果

| 方法 | 标准 DER | 重叠感知 DER | Coverage |
|---|---:|---:|---:|
| **FunASR raw**（默认 diarization） | **34.90%** | **24.61%** | 91.39% |
| **FunASR raw + 我的程序** | **24.22%** | **15.72%** | 97.41% |

- 8 个数据集：R8001_M8004 / R8003_M8001 / R8007_M8010 / R8007_M8011 / R8008_M8013 / R8009_M8018 / R8009_M8019 / R8009_M8020；
- 标准 DER 在 8 个数据集上全部下降；
- 重叠感知 DER 7/8 下降，R8007_M8010 有一例轻微回退（35.36% → 36.81%），已在原始结果里保留；
- 逐数据集结果、配置和原始 JSON：[`docs/funasr-pipeline-8datasets.json`](docs/funasr-pipeline-8datasets.json) 与 [`docs/funasr-default-8datasets.json`](docs/funasr-default-8datasets.json)。

---

## 方法

### Baseline：FunASR raw

直接调用 FunASR 1.4.15 的 AutoModel 默认 diarization 路径，不使用本仓库的 VAD / 切分 / 聚类 / 桥接：

- ASR：`paraformer-zh`（FunASR 1.4.15 的 `name_maps_from_hub.py` 映射到 SeacoParaformer large）
- VAD：`fsmn-vad`（FSMN-VAD，非 Silero）
- PUNC：`ct-punc`
- SPK：`cam++`（`iic/speech_campplus_sv_zh-cn_16k-common`）
- `spk_mode=punc_segment`（默认）；`vad_kwargs={}`；`batch_size_s=300`；CPU，`ncpu=4`；
- 没有自定义聚类阈值，没有后处理。

运行：`scripts/funasr_default_baseline.py`。

### Treatment：我的程序（B）

保留完整管线的 stage 1–4 和 6–10，只把 stage 5 的 raw 转写换成 FunASR：

| 阶段 | 做法 |
|---|---|
| denoise | 关闭 |
| 1–2 VAD / 静音 | Silero VAD → silence segments |
| 3 切分 | 三级静音切分，目标 240s / 允许 120–240s |
| 4 bridge cache | 切分点缓存 |
| **5 raw** | **FunASR 1.4.15 默认 diarization，逐 chunk 转写** |
| 6 merge_adjacent | 合并相邻同 speaker |
| 7 embedding | redimnet2 |
| 8 layer2_cluster | 约束 AHC（共享 chunk 不可合并） |
| 9 bridge_validation | 切分点桥接验证 |
| 10 final_merge_dedup | 最终合并 / 去重 |

配置沿用原项目 2026-12-22 post-fix 验证配置：`denoise.enabled=false`、`bridge.enabled=false`、`embedding.service=redimnet2`。B 是完整管线（stage 1–4 + FunASR raw + stage 6–10），不是只做后处理的 toy。

> 注：MOSS-TD raw 不在这个 POC 的范围内；本仓库不比较 MOSS raw。

---

## 附录 A：同一份 chunk raw 的后处理消融

同一个 stage 5 的 FunASR raw 输出（按 chunk，local speaker 标签分别重置）在进入 stage 6–10 前后的对比：

| 输入 | 标准 DER | 重叠感知 DER | Coverage |
|---|---:|---:|---:|
| FunASR raw（按我的 chunk，stage 5 输出） | 95.77% | 94.88% | 93.69% |
| 再经过 stage 6–10 | 24.22% | 15.72% | 97.41% |

这组只隔离「stage 6–10」的后处理效果，因此 raw baseline 不是主表的整段 FunASR raw（34.90 / 24.61）；两组不能混着比较。**主表用整段 FunASR raw 作 baseline，附录 A 用作后处理增益的消融。**

---

## 复现

需要：

- 8 个音频 + TextGrid（来自原项目评估集，不随仓库分发）；
- 本地 FunASR 模型（默认模型名 / 本地镜像皆可）；
- 本地 redimnet2 ONNX 模型、Silero VAD。

命令示例：

```bash
# 1) FunASR raw baseline
python scripts/funasr_default_baseline.py \
  --gt-dir /path/to/ground_truth \
  --models-root /path/to/models \
  --out out/funasr_baseline

# 2) 我的程序（B）：用 config.yaml，stage 5 provider=funasr
python main.py /path/to/audio.wav --config config.yaml \
  --mode asr --type meeting_moss_v2 --force \
  --output-root outputs/funasr_raw

# 3) 指标
python scripts/eval_funasr_pipeline.py \
  --runs-root outputs/funasr_raw \
  --gt-dir /path/to/ground_truth \
  --raw-baseline docs/funasr-default-8datasets.json \
  --out docs/funasr-pipeline-8datasets.json
```

---

## 目录

```
main.py                         CLI 入口
src/meeting_minutes_agent/      完整管线源码（stage 5 支持 provider=funasr）
config.yaml                     provider=funasr 的实验配置
scripts/
  funasr_default_baseline.py    FunASR raw baseline
  eval_funasr_pipeline.py       B / 附录 A 指标
  metrics.py                    10ms 标准 DER / 重叠感知 DER / Coverage
docs/
  funasr-default-8datasets.json raw baseline 配置 + 逐数据集结果
  funasr-pipeline-8datasets.json B / 附录 A 结果
```

---

## 说明

- 这个仓库基于原完整管线代码，**只改 stage 5 的 raw provider（MOSS → FunASR）**；没有上传模型、音频、数据库和私有评估集；
- 主表是系统级对比：FunASR raw 在整段音频上跑，B 的 FunASR 在 120–240s chunk 上跑，再经 1–4、6–10 阶段；因此它回答的是「用 FunASR raw + 我的管线」的整体效果，不是单变量 ablation；
- 附录 A 才是同一份 chunk raw 的纯后处理消融；
- 当前 bridge 在配置中是 disabled（沿用 post-fix 验证配置）；启用 bridge 后的结果需另做实验。

---

## License

MIT
