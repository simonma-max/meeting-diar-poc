"""
Stage 8: 结构化会议记录生成

设计要点：
- 元信息抽取：外部输入优先，LLM 补充缺失字段（title/host/recorder）
- 议题切分 + 决议抽取：合并为一次 LLM 调用
- 观点归属：规则处理，同 speaker 连续发言合并
- 模板渲染：Jinja2 填充正式公文模板
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import ClassVar

import jinja2
from jinja2 import Environment, FileSystemLoader

from meeting_minutes_agent.config import LLMConfig, Stage8Config
from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.prompts import load_prompt
from meeting_minutes_agent.schemas import (
    MeetingMeta,
    MeetingReport,
    Opinion,
    Sentence,
    SessionData,
    TopicBlock,
)
from meeting_minutes_agent.services.llm_service import LLMService

logger = logging.getLogger(__name__)


class MinutesStage:
    """结构化会议记录生成"""

    io: ClassVar[StageIO] = StageIO(
        depends_on=("correction",),
        output_fields=(),
        required_output_fields=(),
    )

    def __init__(self, config: LLMConfig, llm_service: LLMService):
        self.cfg = config
        self.llm = llm_service
        logger.info(
            "Stage8 init: model=%s, temperature=%.1f",
            config.model_name,
            config.temperature,
        )

    def run(
        self,
        sentences: list[Sentence],
        meta_input: dict | None = None,
        audio_stem: str | None = None,
        speaker_map: dict | None = None,
        job_id: str = "",
        store=None,  # SpeakerStore（避免循环导入）
        internal_dir: Path | None = None,
        session: SessionData | None = None,
    ) -> MeetingReport:
        """
        主入口

        Args:
            sentences: 阶段 7 输出的句子列表（按时间排序）
            meta_input: 外部传入的元信息（标题、时间、地点、参会人等）
            audio_stem: 音频文件名（不含扩展名），用作会议标题兜底
            speaker_map: speaker_id -> 真实姓名映射（fallback，Phase 4 前使用）
            job_id: 任务 ID（用于从 store 解析 speaker_map）
            store: SpeakerStore 实例（Phase 4+ 必需）
            internal_dir: 内部产物目录（用于保存 topics.json）
            session: SessionData（可选，写回解析后的 speaker_map）

        Returns:
            MeetingReport
        """
        if not sentences:
            logger.warning("Stage8: 无输入句子，返回空报告")
            meta = MeetingMeta(title="未命名会议")
            return MeetingReport(meta=meta)

        # 8.1 元信息
        meta = self._extract_meta(meta_input, audio_stem)

        # 8.2 解析 speaker_map：优先从 store 读取，外部参数作为 fallback
        effective_map = self._resolve_speaker_map(job_id, store, speaker_map)
        if session is not None:
            session.speaker_map = effective_map

        # 8.2 + 8.4 议题切分
        topic_blocks = self._segment_topics(sentences, meta_input)

        # 8.3 观点归属
        topic_blocks = self._assign_opinions(topic_blocks, effective_map)

        # 8.3.1 决议抽取（每个议题一次 LLM）
        self._attach_resolutions(topic_blocks)

        # 8.3.2 长观点 LLM 精简（可选）
        if self.cfg.stage8.summarize_long_opinions:
            for tb in topic_blocks:
                tb.opinions = [self._maybe_summarize(op) for op in tb.opinions]

        # 8.5 更新 meta.topics
        meta.topics = [tb.title for tb in topic_blocks]

        # 8.7 保存中间产物（internal/topics.json）
        if internal_dir is not None and topic_blocks:
            self._save_topics_json(
                internal_dir,
                topic_blocks,
                len(sentences),
                bool(meta_input and meta_input.get("topics")),
            )

        # 8.6 摘要生成（单独 LLM 调用）
        summary = self._generate_summary(sentences, topic_blocks)

        return MeetingReport(meta=meta, topics=topic_blocks, summary=summary)

    # --------------------------------------------------------
    # 8.2 Speaker 映射解析
    # --------------------------------------------------------

    def _resolve_speaker_map(
        self,
        job_id: str,
        store,
        fallback_map: dict | None = None,
    ) -> dict:
        """
        从 speaker_occurrences 表解析 speaker_id -> display_name 映射。

        优先级（v5 §8.2）：
        1. match_method = 'auto' / 'manual'（已确认匹配）
        2. match_method = 'pending_review'（疑似匹配，用 display_name）
        3. 无匹配记录（回退到 G0X 全局簇 ID 原样显示）

        Args:
            job_id: 任务 ID
            store: SpeakerStore 实例
            fallback_map: 外部传入的 speaker_map（store 不可用时使用）

        Returns:
            {speaker_id: display_name} 映射
        """
        if store is not None and job_id:
            try:
                # 1. 优先：auto / manual（已确认匹配）
                rows = store.get_confirmed_occurrences(job_id)
                if rows:
                    name_map = {}
                    for row in rows:
                        name_map[row["local_speaker_id"]] = row["display_name"]
                    logger.info(
                        "Stage8: 从 store 解析 speaker_map（confirmed）: %d speakers",
                        len(name_map),
                    )
                    return name_map

                # 2. 其次：pending_review（疑似匹配）
                rows = store.get_pending_occurrences(job_id)
                if rows:
                    name_map = {}
                    for row in rows:
                        name_map[row["local_speaker_id"]] = row["display_name"]
                    logger.info(
                        "Stage8: 从 store 解析 speaker_map（pending_review）: %d speakers",
                        len(name_map),
                    )
                    return name_map
            except Exception as e:
                logger.warning("Stage8: 从 store 解析 speaker_map 失败: %s", e)

        # 3. fallback：外部传入的 speaker_map 或空映射
        if fallback_map:
            logger.info("Stage8: 使用外部 speaker_map: %d speakers", len(fallback_map))
            return fallback_map

        logger.info("Stage8: 无可用 speaker_map，使用 G0X 全局簇 ID 原样显示（无已确认 speaker 映射）")
        return {}

    # --------------------------------------------------------
    # 8.1 元信息抽取
    # --------------------------------------------------------

    def _extract_meta(
        self,
        meta_input: dict | None,
        audio_stem: str | None = None,
    ) -> MeetingMeta:
        """
        元信息抽取：外部输入优先。

        事实性字段只接受人工输入（不做 LLM 推断）；title 缺失时按 audio_stem → "未命名会议" 兜底。

        Args:
            meta_input: 外部传入的元信息 dict
            audio_stem: 音频文件名（不含扩展名），用作 title 兜底

        Returns:
            MeetingMeta
        """
        if meta_input is None:
            meta_input = {}

        return MeetingMeta(
            title=meta_input.get("title") or audio_stem or "未命名会议",
            datetime=meta_input.get("datetime", ""),
            location=meta_input.get("location", ""),
            attendees_present=meta_input.get("attendees_present", []),
            attendees_absent=meta_input.get("attendees_absent", []),
            attendees_non_voting=meta_input.get("attendees_non_voting", []),
            host=meta_input.get("host", ""),
            recorder=meta_input.get("recorder", ""),
        )

    # --------------------------------------------------------
    # 8.2 + 8.4 议题切分 + 决议抽取
    # --------------------------------------------------------

    def _segment_topics(
        self,
        sentences: list[Sentence],
        meta_input: dict | None = None,
    ) -> list[TopicBlock]:
        """
        议题切分。

        如果 meta_input 已提供 topics（来自 meta.yaml），则调用 LLM
        将每个句子分配到最合适的议题。
        否则调用 LLM 自动切分。

        LLM 输出格式：JSON 数组（直接是 list，不包外层对象）。

        Args:
            sentences: 所有句子
            meta_input: 外部传入的元信息（含 topics）

        Returns:
            TopicBlock 列表
        """
        # 1. 外部已提供 topics：调用 LLM 分配句子
        user_topics = []
        if meta_input:
            user_topics = meta_input.get("topics", []) or []
        if user_topics:
            logger.info(
                "Stage8: 使用外部 topics（%d 个），调用 LLM 分配句子",
                len(user_topics),
            )
            raw_topics = self._assign_to_given_topics(sentences, user_topics)
            # 将 raw_topics 转为 TopicBlock（决议后续独立抽取）
            topic_blocks = []
            for rt in raw_topics:
                indices = rt.get("sentence_indices", [])
                valid_indices = [i for i in indices if 0 <= i < len(sentences)]
                topic_sentences = [sentences[i] for i in valid_indices]

                if not topic_sentences:
                    logger.warning(
                        "Stage8: 议题 '%s' 无有效句子，跳过",
                        rt.get("title", "未知"),
                    )
                    continue

                topic_blocks.append(
                    TopicBlock(
                        title=rt.get("title", "未命名议题"),
                        introduction=rt.get("introduction", ""),
                        resolution="",
                        _sentences=topic_sentences,
                    )
                )
            return topic_blocks

        # 2. 无外部 topics：调用 LLM 自动切分
        return self._llm_identify_topics(sentences)

    def _assign_to_given_topics(
        self,
        sentences: list[Sentence],
        given_topics: list[str],
    ) -> list[dict]:
        """
        将句子分配到已知议题（meta.yaml 分支）。

        Args:
            sentences: 所有句子
            given_topics: meta.yaml 提供的议题列表

        Returns:
            [{title, sentence_indices, introduction}, ...]
        """
        context_text = self._format_sentences(sentences)

        system = load_prompt("system_common")
        user = load_prompt(
            "user_topic_assign",
            topics=given_topics,
            context_text=context_text,
        )

        response = self.llm.chat(
            prompt=user,
            system_prompt=system,
            temperature=0.1,
            max_tokens=40960,
        )

        if not response:
            logger.warning("Stage8: LLM 议题分配响应为空")
            # fallback：所有句子归入第一个议题
            return [
                {
                    "title": given_topics[0] if given_topics else "未命名议题",
                    "sentence_indices": list(range(len(sentences))),
                    "introduction": "",
                }
            ]

        # 尝试解析 JSON
        topic_data = self._parse_json_response(response)
        if not isinstance(topic_data, list) or not topic_data:
            logger.warning("Stage8: LLM 议题分配返回无效 JSON")
            return [
                {
                    "title": given_topics[0] if given_topics else "未命名议题",
                    "sentence_indices": list(range(len(sentences))),
                    "introduction": "",
                }
            ]

        # 校验：所有句子是否都被分配
        assigned = set()
        for t in topic_data:
            assigned.update(t.get("sentence_indices", []))
        missing = set(range(len(sentences))) - assigned
        if missing:
            logger.warning(
                "Stage8: 有 %d 个句子未被分配：%s，追加到最后一个议题",
                len(missing),
                sorted(missing)[:10],
            )
            if topic_data:
                topic_data[-1]["sentence_indices"].extend(sorted(missing))

        return topic_data

    def _llm_identify_topics(self, sentences: list[Sentence]) -> list[TopicBlock]:
        """
        LLM 自动识别议题（无 meta.yaml topics 分支）。

        Args:
            sentences: 所有句子

        Returns:
            TopicBlock 列表
        """
        text_lines = []
        for i, sent in enumerate(sentences):
            text_lines.append(f"[{i}] [{sent.speaker_id}] {sent.text}")
        context_text = "\n".join(text_lines)

        system = load_prompt("system_common")
        user = load_prompt(
            "user_topic_segment",
            context_text=context_text,
        )

        response = self.llm.chat(
            prompt=user,
            system_prompt=system,
            temperature=0.1,
            max_tokens=40960,
        )

        if not response:
            logger.warning("Stage8: LLM 议题切分响应为空，返回空结果")
            return []

        topic_data = self._parse_json_response(response)
        if isinstance(topic_data, dict):
            topic_data = self._unwrap_topic_list(topic_data)
        if not isinstance(topic_data, list):
            logger.warning("Stage8: LLM 议题切分返回不是列表（raw[:300]=%r）", response[:300])
            return []

        topic_blocks = []
        for td in topic_data:
            indices = td.get("sentence_indices", [])
            valid_indices = [i for i in indices if 0 <= i < len(sentences)]
            topic_sentences = [sentences[i] for i in valid_indices]

            if not topic_sentences:
                logger.warning(
                    "Stage8: 议题 '%s' 无有效句子，跳过",
                    td.get("title", "未知"),
                )
                continue

            topic_blocks.append(
                TopicBlock(
                    title=td.get("title", "未命名议题"),
                    introduction=td.get("introduction", ""),
                    resolution=td.get("resolution", ""),
                    _sentences=topic_sentences,
                )
            )

        logger.info("Stage8: 切分出 %d 个议题", len(topic_blocks))
        return topic_blocks

    def _format_sentences(self, sentences: list[Sentence]) -> str:
        """格式化为 '[i] [spk_X] text'"""
        lines = []
        for i, s in enumerate(sentences):
            lines.append(f"[{i}] [{s.speaker_id}] {s.text}")
        return "\n".join(lines)

    @staticmethod
    def _parse_json_response(response: str) -> dict | list | None:
        """
        从 LLM 响应中解析 JSON。

        Args:
            response: LLM 原始响应文本

        Returns:
            解析后的 dict/list，失败返回 None
        """
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass

        # 尝试提取 JSON 代码块
        import re

        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # 提取裸 JSON：按首个出现的括号类型决定提取数组（[...]）还是对象（{...}）。
        # 若首个括号是 [（议题切分等返回裸数组的场景）先按数组提取；否则按对象提取。
        # 数组提取失败时仍回退到对象提取，反之亦然。
        bracket_idx = response.find("[")
        brace_idx = response.find("{")
        if bracket_idx == -1 and brace_idx == -1:
            return None

        if bracket_idx != -1 and (brace_idx == -1 or bracket_idx < brace_idx):
            end = response.rfind("]")
            if end != -1 and end > bracket_idx:
                try:
                    return json.loads(response[bracket_idx : end + 1])
                except json.JSONDecodeError:
                    pass

        if brace_idx != -1:
            end = response.rfind("}")
            if end != -1 and end > brace_idx:
                try:
                    return json.loads(response[brace_idx : end + 1])
                except json.JSONDecodeError:
                    pass

        return None

    @staticmethod
    def _unwrap_topic_list(data: dict) -> list | None:
        """从 dict 中解包议题列表（兼容 {"topics": [...]} 等包裹格式）。"""
        for key in ("topics", "议题", "items", "data"):
            if isinstance(data.get(key), list):
                return data[key]
        return next((v for v in data.values() if isinstance(v, list)), None)

    # --------------------------------------------------------
    # 8.3 决议抽取（每个议题一次 LLM）
    # --------------------------------------------------------

    def _extract_resolution(
        self,
        topic_title: str,
        opinions: list[Opinion],
    ) -> tuple[str, float]:
        """
        从观点列表中抽取决议。

        Args:
            topic_title: 议题标题
            opinions: 该议题的观点列表

        Returns:
            (resolution, confidence) 元组
        """
        opinions_list = [{"speaker": op.speaker, "text": op.text} for op in opinions]

        system = load_prompt("system_common")
        user = load_prompt(
            "user_resolution",
            topic_title=topic_title,
            opinions=opinions_list,
        )

        response = self.llm.chat(
            prompt=user,
            system_prompt=system,
            temperature=0.1,
            max_tokens=40960,
        )

        if not response:
            logger.warning("Stage8: LLM 决议抽取响应为空")
            return "", 0.0

        data = self._parse_json_response(response)
        if not isinstance(data, dict):
            logger.warning("Stage8: LLM 决议抽取返回无效 JSON")
            return "", 0.0

        resolution = data.get("resolution", "") or ""
        confidence = data.get("confidence", 1.0)
        if not isinstance(confidence, (int, float)):
            confidence = 1.0

        return resolution, confidence

    def _attach_resolutions(
        self,
        topic_blocks: list[TopicBlock],
    ) -> None:
        """
        为每个议题块抽取决议并附加低置信度标记。

        Args:
            topic_blocks: 议题块列表（opinions 已填充）
        """
        for tb in topic_blocks:
            if not tb.opinions:
                tb.resolution = ""
                tb.resolution_confidence = 1.0
                continue

            resolution, confidence = self._extract_resolution(tb.title, tb.opinions)
            tb.resolution = resolution
            tb.resolution_confidence = confidence

            # 低置信度标记
            threshold = self.cfg.stage8.resolution_confidence_threshold
            if resolution and confidence < threshold:
                tb.resolution += "  ⚠️（低置信度，请人工确认）"

            logger.info(
                "Stage8: 议题 '%s' 决议=%s, confidence=%.2f",
                tb.title,
                "有" if resolution else "无",
                confidence,
            )

    def _maybe_summarize(self, opinion: Opinion) -> Opinion:
        """
        如果观点超过 max_opinion_chars，用 LLM 精简到 100 字以内。

        Args:
            opinion: 原始观点

        Returns:
            精简后的 Opinion（speaker 不变，text 被替换）
        """
        max_chars = self.cfg.stage8.max_opinion_chars
        if len(opinion.text) <= max_chars:
            return opinion

        system = load_prompt("system_common")
        user = load_prompt(
            "user_opinion_summarize",
            opinion_text=opinion.text,
        )

        response = self.llm.chat(
            prompt=user,
            system_prompt=system,
            temperature=0.1,
            max_tokens=500,
        )

        if response and response.strip():
            logger.info(
                "Stage8: 观点精简 %d -> %d 字符",
                len(opinion.text),
                len(response.strip()),
            )
            return Opinion(
                speaker=opinion.speaker,
                text=response.strip(),
                segment_indices=opinion.segment_indices,
            )

        # LLM 失败，原样返回
        logger.warning("Stage8: 观点精简失败，保留原文")
        return opinion

    def _save_topics_json(
        self,
        internal_dir: Path,
        topic_blocks: list[TopicBlock],
        total_sentences: int,
        has_meta_topics: bool,
    ) -> None:
        """
        保存议题切分 + 观点提取的中间结果到 internal/topics.json。

        Args:
            internal_dir: 内部产物目录
            topic_blocks: 完整 TopicBlock 列表
            total_sentences: 总句子数
            has_meta_topics: 是否来自 meta.yaml
        """
        try:
            internal_dir.mkdir(parents=True, exist_ok=True)
            data = {
                "topics": [
                    {
                        "title": tb.title,
                        "introduction": tb.introduction,
                        "opinions": [{"speaker": op.speaker, "text": op.text} for op in tb.opinions],
                        "resolution": tb.resolution,
                        "resolution_confidence": tb.resolution_confidence,
                    }
                    for tb in topic_blocks
                ],
                "metadata": {
                    "source": "meta_yaml" if has_meta_topics else "llm",
                    "llm_calls": len(topic_blocks) + 1,  # 1次切分 + N次决议
                    "total_sentences": total_sentences,
                },
            }

            path = internal_dir / "topics.json"
            path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("Stage8: 中间产物已保存 %s", path)
        except Exception as e:
            logger.warning("Stage8: 保存中间产物失败: %s", e)

    # --------------------------------------------------------
    # 8.3 观点归属
    # --------------------------------------------------------

    def _group_by_speaker(
        self,
        sentences: list[Sentence],
    ) -> list[dict]:
        """
        同议题内同一 speaker 的连续发言合并为一组。

        Args:
            sentences: 议题下的句子列表

        Returns:
            分组后的发言列表，每个元素包含 speaker_id、texts、last_sentence
        """
        groups: list[dict] = []
        current_speaker: str | None = None
        current_texts: list[str] = []
        last_sentence: Sentence | None = None

        for sent in sentences:
            if sent.speaker_id != current_speaker:
                # 说话人切换，flush 之前的
                if current_speaker is not None:
                    groups.append(
                        {
                            "speaker_id": current_speaker,
                            "texts": current_texts,
                            "last_sentence": last_sentence,
                        }
                    )
                last_sentence = sent
                current_speaker = sent.speaker_id  # type: ignore[assignment]
                current_texts: list[str] = [sent.text or ""]  # type: ignore[list-item]
            else:
                current_texts.append(sent.text or "")  # type: ignore[arg-type]

        # flush 最后一条
        if current_speaker is not None:
            groups.append(
                {
                    "speaker_id": current_speaker,
                    "texts": current_texts,
                    "last_sentence": last_sentence,
                }
            )

        return groups

    def _grouped_to_opinions(
        self,
        grouped_speeches: list[dict],
        speaker_map: dict | None,
    ) -> list[Opinion]:
        """
        将分组后的发言转换为 Opinion 列表（原始规则聚合，用于降级路径）。

        Args:
            grouped_speeches: _group_by_speaker() 输出的分组数据
            speaker_map: speaker_id -> 真实姓名映射

        Returns:
            Opinion 列表
        """
        opinions: list[Opinion] = []
        for group in grouped_speeches:
            opinions.append(
                Opinion(
                    speaker=self._map_speaker(group["speaker_id"], speaker_map, group["last_sentence"]),
                    text="".join(group["texts"]).strip(),
                )
            )
        return opinions

    def _summarize_opinions(
        self,
        grouped_speeches: list[dict],
        topic_title: str,
        config: Stage8Config,
    ) -> list[Opinion]:
        """
        对分组后的发言调用 LLM 做总结，返回 Opinion 列表。

        Args:
            grouped_speeches: _group_by_speaker() 输出的分组数据
            topic_title: 议题标题（用于 prompt 上下文）
            config: Stage8Config 配置

        Returns:
            Opinion 列表（LLM 总结后），LLM 失败时降级为原始规则聚合结果
        """
        try:
            prompt = self._build_opinion_summarize_prompt(grouped_speeches, topic_title, config)
            response = self.llm.chat(prompt)
            if not response:
                raise ValueError("LLM 返回空响应")

            parsed = self._parse_json_response(response)
            if not isinstance(parsed, list):
                raise TypeError(f"LLM 返回非数组类型: {type(parsed)}")

            opinions: list[Opinion] = []
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                speaker = item.get("speaker", "")
                opinion_text = item.get("opinion", "")
                resolutions = item.get("resolutions")
                opinions.append(Opinion(speaker=speaker, text=opinion_text, resolutions=resolutions))

            if not opinions:
                raise ValueError("LLM 返回空数组")

            return opinions

        except Exception as e:  # noqa: BLE001
            logger.warning(f"观点总结失败，回退到原始文本: {e}")
            return self._grouped_to_opinions(grouped_speeches, None)

    def _build_opinion_summarize_prompt(
        self,
        grouped_speeches: list[dict],
        topic_title: str,
        config: Stage8Config,
    ) -> str:
        """
        构建观点总结 prompt。

        Args:
            grouped_speeches: 分组后的发言数据
            topic_title: 议题标题
            config: Stage8Config 配置

        Returns:
            渲染后的 prompt 字符串
        """
        prompt_dir = Path(__file__).resolve().parent.parent.parent / "prompts" / "defaults"
        env = Environment(
            loader=FileSystemLoader(str(prompt_dir)),
            undefined=jinja2.StrictUndefined,
        )
        template = env.get_template("user_opinion_topic_summarize.j2")
        return template.render(
            topic_title=topic_title,
            max_opinion_chars=config.max_opinion_chars,
            grouped_speeches=grouped_speeches,
        )

    def _assign_opinions(
        self,
        topic_blocks: list[TopicBlock],
        speaker_map: dict | None,
    ) -> list[TopicBlock]:
        """
        同议题内同一 speaker 的连续发言合并为 Opinion，并通过 LLM 总结清洗。

        两阶段流程：
        1. _group_by_speaker() — 规则分组
        2. _summarize_opinions() — LLM 总结（或 _grouped_to_opinions() 降级）

        Args:
            topic_blocks: 议题块列表
            speaker_map: speaker_id -> 真实姓名映射

        Returns:
            观点归属后的 TopicBlock 列表
        """
        stage8_config = self.cfg.stage8
        for tb in topic_blocks:
            # Step 1: 规则分组
            grouped = self._group_by_speaker(tb._sentences)

            # Step 2: 根据配置决定是否 LLM 总结
            if stage8_config.summarize_opinions:
                opinions = self._summarize_opinions(grouped, tb.title or "", stage8_config)
            else:
                opinions = self._grouped_to_opinions(grouped, speaker_map)

            tb.opinions = opinions

        return topic_blocks

    def _map_speaker(
        self,
        speaker_id: str,
        speaker_map: dict | None,
        sentence: Sentence | None = None,
    ) -> str:
        """
        speaker_id -> 真实姓名。

        优先级：
        1. speaker_map[speaker_id]
        2. sentence.display_name（如果不等于 speaker_id，说明是真实姓名）
        3. speaker_id 为纯数字 → "发言人{n}"（兜底，避免输出 **1：**）
        4. speaker_id（兜底）
        """
        if speaker_map and speaker_id in speaker_map:
            return speaker_map[speaker_id]
        if sentence:
            display = getattr(sentence, "display_name", None)
            # display_name 可能等于 speaker_id（__post_init__ 自动设置），
            # 此时说明没有真实姓名，需要继续兜底
            if display and display != speaker_id:
                return display
        # 兜底：纯数字 speaker_id 转为可读名称
        if speaker_id.lstrip("-").isdigit():
            return f"发言人{speaker_id}"
        return speaker_id

    # --------------------------------------------------------
    # 工具方法
    # --------------------------------------------------------

    # --------------------------------------------------------
    # 8.6 摘要生成
    # --------------------------------------------------------

    def _generate_summary(
        self,
        sentences: list[Sentence],
        topics: list[TopicBlock],
    ) -> str:
        """
        单独一次 LLM 调用生成摘要（纯文本，200 字以内）。

        失败时 fallback 空字符串，不影响 report.md 生成。

        Args:
            sentences: 所有句子
            topics: 议题块列表

        Returns:
            摘要文本（纯文本）
        """
        try:
            # 构造带议题结构的摘要上下文
            context_lines = []
            for i, tb in enumerate(topics, 1):
                context_lines.append(f"【议题{i}】{tb.title}")
                if tb.introduction:
                    context_lines.append(f"  背景：{tb.introduction}")
                for op in tb.opinions:
                    context_lines.append(f"  {op.speaker}：{op.text}")
                if tb.resolution:
                    context_lines.append(f"  决议：{tb.resolution}")
            context_text = "\n".join(context_lines)

            system = load_prompt("system_common")
            user = load_prompt(
                "user_summary_generate",
                context_text=context_text,
            )

            response = self.llm.chat(
                prompt=user,
                system_prompt=system,
                temperature=0.3,
                max_tokens=self.cfg.max_tokens,
            )
            result = (response or "").strip()
            logger.info("Stage8: 摘要生成完成，长度=%d", len(result))
            return result
        except Exception as e:
            logger.warning("Stage8: 摘要生成失败: %s", e, exc_info=True)
            return ""


class TemplateRenderer:
    """Jinja2 模板渲染器"""

    # 需要剥离的常见标题后缀（避免模板重复追加）
    _TITLE_SUFFIXES: ClassVar[list[str]] = ["会议记录", "会议纪要", "会议"]

    def __init__(self, template_dir: str | None = None):
        if template_dir is None:
            # 默认从 package 内读取模板 (stages/ -> meeting_minutes_agent/)
            _tmpl_dir = Path(__file__).resolve().parent.parent.parent / "templates"
        else:
            _tmpl_dir = template_dir
        self.env = Environment(
            loader=FileSystemLoader(str(_tmpl_dir)),
            trim_blocks=True,
            lstrip_blocks=True,
        )

    @staticmethod
    def _clean_title(title: str) -> str:
        """
        清理会议标题：去除尾部常见后缀，再由模板统一追加「会议记录」。

        避免 meta.yaml 中 title 已含「会议记录」时出现「20260913会议记录会议记录」。
        """
        if not title:
            return title
        for suffix in TemplateRenderer._TITLE_SUFFIXES:
            if title.endswith(suffix):
                title = title[: -len(suffix)]
                break
        return title

    def render(self, report: MeetingReport, template_name: str = "meeting_minutes.md.j2") -> str:
        """
        渲染模板。

        Args:
            report: MeetingReport 对象
            template_name: 模板文件名

        Returns:
            渲染后的 Markdown 字符串
        """
        # 清理标题防止重复追加「会议记录」
        report.meta.title = self._clean_title(report.meta.title)

        template = self.env.get_template(template_name)
        return template.render(
            meta=report.meta,
            topics=report.topics,
        )
