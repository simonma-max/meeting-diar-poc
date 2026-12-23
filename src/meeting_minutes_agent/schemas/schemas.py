from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ============ Stage 8 数据结构 ============
@dataclass
class MeetingMeta:
    """会议元信息"""

    title: str
    datetime: str = ""
    location: str = ""
    attendees_present: list[str] = field(default_factory=list)
    attendees_absent: list[str] = field(default_factory=list)
    attendees_non_voting: list[str] = field(default_factory=list)  # 列席
    host: str = ""
    recorder: str = ""
    reviewers: str | None = None
    topics: list[str] = field(default_factory=list)  # 议题标题列表


@dataclass
class Opinion:
    """一条发言（按 speaker 聚合后的发言）"""

    speaker: str
    text: str
    segment_indices: list[int] = field(default_factory=list)  # 追踪原始句子索引
    resolutions: list[str] | None = None  # LLM 提取的决议/行动项


@dataclass
class TopicBlock:
    """一个议题的完整内容"""

    title: str
    introduction: str = ""  # 议题背景介绍（可选）
    opinions: list[Opinion] = field(default_factory=list)
    resolution: str = ""  # 决议（可选）
    resolution_confidence: float = 1.0  # 决议置信度 [0, 1]
    _sentences: list["Sentence"] = field(default_factory=list, repr=False)  # 内部字段，用于观点归属


# ============ 输入 ============
@dataclass
class AudioInput:
    path: str
    waveform: np.ndarray  # float32, [-1, 1]
    sample_rate: int  # 16000
    duration: float  # 秒


# ============ Stage 1/2 输出 ============
@dataclass
class SpeechSegment:
    """VAD 语音区间"""

    start: float
    end: float
    source: str = "silero"  # silero_main / silero_backup / fsmn
    confidence: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start


# ============ Stage 4 输出 ============
@dataclass
class SpeakerSegment:
    """pyannote 输出的说话人区间"""

    speaker_id: str
    start: float
    end: float


# ============ Stage 5 输出 ============
@dataclass
class AttributedSegment:
    """VAD ∩ Speaker 交集结果，准备送 ASR"""

    speaker_id: str
    start: float
    end: float
    is_short_fragment: bool = False  # 是否被碎片规则处理过
    assigned_by_rule: bool = False  # 是否由规则归属（非模型原生）
    # Phase 4.2: 声纹匹配字段（Stage 5.5 注入，透传到 Stage 6+）
    match_score: float | None = None
    match_method: str | None = None
    display_name: str | None = None


# ============ Stage 6 输出 ============
@dataclass
class TranscribedSegment:
    """ASR 识别后的片段

    入口规范化：所有构造点自动将 speaker_id / text / start / end
    转为正确类型，防止 int 类型的 speaker_id 在 downstream join() 中崩溃。
    """

    speaker_id: str | int | None
    start: float | int | None
    end: float | int | None
    text: str | None
    language: str | None = None
    confidence: float | None = None
    # 【可选】增强字段
    emotion: str | None = None
    events: list[str] = field(default_factory=list)
    word_timestamps: list[dict] | None = None  # ForcedAligner
    # Phase 4.2: 声纹匹配字段（Stage 5.5 注入）
    match_score: float | None = None
    match_method: str | None = None
    display_name: str | None = None
    # MOSS 管线：chunk 溯源字段
    chunk_idx: int | None = None  # chunk 序号，用于调试和审计

    def __post_init__(self) -> None:
        """强制类型规范化：speaker_id / text 必须是 str，start / end 必须是 float"""
        self.speaker_id = str(self.speaker_id) if self.speaker_id is not None else ""
        self.text = str(self.text) if self.text is not None else ""
        self.start = float(self.start) if self.start is not None else 0.0
        self.end = float(self.end) if self.end is not None else 0.0


# ============ Stage 7 输出 ============
@dataclass
class Sentence:
    """按 speaker 合并后的句子

    入口规范化：所有构造点自动将 speaker_id / display_name / text / start / end
    转为正确类型，防止 int 类型的 speaker_id 在 downstream join() 中崩溃。
    """

    speaker_id: str | int | None
    start: float | int | None
    end: float | int | None
    text: str | None
    segment_ids: list[int] = field(default_factory=list)
    # Stage 7.5 纠错字段
    text_original: str | None = None  # ASR 原始文本（纠错后填充，翻译用）
    correction_reason: str = ""  # 纠错原因
    # Phase 4.2: 声纹匹配字段（透传自 TranscribedSegment）
    match_score: float | None = None
    match_method: str | None = None
    display_name: str | int | None = None
    # 两段式新增可选字段
    confidence: float | None = None  # ASR 置信度（当前无来源）
    chunk_idx: int | None = None  # MOSS chunk 索引
    # v3.0 D-N5a：final_transcript.json 11-key 扩展字段
    source_local: str | None = None  # 来源 local speaker（如 "S01"）
    source_segment_idx: int | None = None  # 来源段序号
    speaker_type: str | None = None  # 说话人类型标注
    repair_history: list[dict] = field(default_factory=list)  # 修复历史

    def __post_init__(self) -> None:
        """强制类型规范化：speaker_id / display_name 必须是 str，start / end 必须是 float"""
        self.speaker_id = str(self.speaker_id) if self.speaker_id is not None else ""
        if self.display_name is None:
            self.display_name = self.speaker_id
        else:
            self.display_name = str(self.display_name)
        self.text = str(self.text) if self.text is not None else ""
        self.text_original = str(self.text_original) if self.text_original is not None else None
        self.start = float(self.start) if self.start is not None else 0.0
        self.end = float(self.end) if self.end is not None else 0.0

    def to_dict(self) -> dict:
        """输出 final_transcript.json 的 segment 形态（11 key 中的 10 个）。

        key 映射：speaker_id → global_speaker；chunk_idx → source_chunk。
        idx 由调用方按列表位置补（materialize 时 enumerate）。
        """
        return {
            "global_speaker": self.speaker_id,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "source_chunk": self.chunk_idx,
            "confidence": self.confidence,
            "source_local": self.source_local,
            "source_segment_idx": self.source_segment_idx,
            "speaker_type": self.speaker_type,
            "repair_history": self.repair_history,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Sentence":
        """从 final_transcript.json 的 segment dict 还原（idx 忽略，由列表位置决定）。"""
        return cls(
            speaker_id=data.get("global_speaker"),
            text=data.get("text"),
            start=data.get("start"),
            end=data.get("end"),
            chunk_idx=data.get("source_chunk"),
            confidence=data.get("confidence"),
            source_local=data.get("source_local"),
            source_segment_idx=data.get("source_segment_idx"),
            speaker_type=data.get("speaker_type"),
            repair_history=data.get("repair_history") or [],
        )


# ============ Stage 8 输出 ============
@dataclass
class MeetingMinutes:
    summary: str
    decisions: list[str] = field(default_factory=list)
    todos: list[dict] = field(default_factory=list)
    key_points: list[str] = field(default_factory=list)
    sentences: list[Sentence] = field(default_factory=list)


@dataclass
class MeetingReport:
    """最终报告结构，直接对应 Jinja2 模板"""

    meta: MeetingMeta
    topics: list[TopicBlock] = field(default_factory=list)
    summary: str = ""  # LLM 生成的摘要（纯文本）
    markdown: str = ""  # Stage 8 渲染后的 Markdown（write_all 落盘用）

    @classmethod
    def from_dict(cls, data: dict) -> "MeetingReport":
        """从 dict 还原 MeetingReport（与 asdict 序列化对称）。

        缓存命中 / artifact 反序列化后 report 会变成 dict 形态，
        下游 renderer.render(report) 访问 report.meta / report.topics
        会抛 AttributeError。此方法将 dict 还原为 MeetingReport 对象。

        Args:
            data: dict 形态的 report（含 meta, topics, summary, markdown）

        Returns:
            MeetingReport 对象
        """
        meta_data = data.get("meta", {}) or {}
        meta = MeetingMeta(
            title=meta_data.get("title", ""),
            datetime=meta_data.get("datetime", ""),
            location=meta_data.get("location", ""),
            attendees_present=meta_data.get("attendees_present", []),
            attendees_absent=meta_data.get("attendees_absent", []),
            attendees_non_voting=meta_data.get("attendees_non_voting", []),
            host=meta_data.get("host", ""),
            recorder=meta_data.get("recorder", ""),
            reviewers=meta_data.get("reviewers"),
            topics=meta_data.get("topics", []),
        )

        topics: list[TopicBlock] = []
        for tb in data.get("topics", []) or []:
            topics.append(
                TopicBlock(
                    title=tb.get("title", ""),
                    introduction=tb.get("introduction", ""),
                    resolution=tb.get("resolution", ""),
                    resolution_confidence=tb.get("resolution_confidence", 1.0),
                    opinions=[
                        Opinion(speaker=op.get("speaker", ""), text=op.get("text", ""))
                        for op in tb.get("opinions", []) or []
                    ],
                )
            )

        return cls(
            meta=meta,
            topics=topics,
            summary=data.get("summary", ""),
            markdown=data.get("markdown", ""),
        )


# ============ 整体结果 ============
@dataclass
class MeetingResult:
    vad_segments: list[SpeechSegment]
    speaker_segments: list[SpeakerSegment]
    attributed_segments: list[AttributedSegment]
    transcribed_segments: list[TranscribedSegment]
    sentences: list[Sentence]
    minutes: MeetingMinutes
    audio: AudioInput | None = None  # report 模式下可能为空
    report: MeetingReport | None = None  # Stage 8 结构化报告
    markdown: str = ""  # Stage 8 渲染后的 Markdown
    # MOSS 管线产物（已废弃，迁移至 meeting_moss_v2）
    moss_chunks: list[dict] | None = None  # MOSS chunk 列表
    moss_aligned: list[TranscribedSegment] | None = None  # MOSS 对齐结果
    comparison: dict | None = None  # baseline vs MOSS 对比结果
    # AB 测试：dual_produce 模式下附加所有 flow 的目录
    # {"moss": "/path/to/moss", "baseline": "/path/to/baseline"}
    extra_outputs: dict[str, str] = field(default_factory=dict)
    # Phase 6：真实计数摘要（VAD/chunk/归属段/句子/说话人/n_clusters）
    summary: dict[str, Any] = field(default_factory=dict)
