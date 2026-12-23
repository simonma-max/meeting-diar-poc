"""
Stage 7.5: LLM 纠错

Step 1（correction_enabled=false）：直接透传 sentences。
Step 2（correction_enabled=true）：LLM 纠错。

流程（v5 §7）：
1. 构建 prompt：按序号列出所有句子 + 白名单术语
2. 调用 LLM 返回 JSON 数组 [{index, corrected, reason}]
3. 应用纠错：设置 text_original, text, correction_reason
4. 产物影响：_raw_transcript.md 用 text_original，_transcript.md 用 text
"""

from __future__ import annotations

import json
import logging
import re
from typing import ClassVar

from meeting_minutes_agent.config import LLMConfig
from meeting_minutes_agent.orchestration.stage_io import StageIO
from meeting_minutes_agent.prompts import load_prompt
from meeting_minutes_agent.schemas import Sentence
from meeting_minutes_agent.services.llm_service import LLMService

logger = logging.getLogger(__name__)


class CorrectionStage:
    """阶段 7.5：LLM 纠错"""

    io: ClassVar[StageIO] = StageIO(
        depends_on=("final_merge_dedup",),
        output_fields=("sentences",),
        required_output_fields=("sentences",),
    )

    def __init__(self, config: LLMConfig, llm_service: LLMService):
        self.cfg = config
        self.llm = llm_service
        logger.info(
            "Stage7.5 init: enabled=%s, model=%s, batch_size=%d",
            config.correction_enabled,
            config.model_name,
            getattr(config, "correction_batch_size", 5),
        )

    def run(
        self,
        sentences: list[Sentence],
        job_id: str | None = None,
    ) -> list[Sentence]:
        """
        纠错。

        Step 1（correction_enabled=false）：直接透传 sentences。
        Step 2（correction_enabled=true）：LLM 纠错。

        Args:
            sentences: Stage 7 输出的句子列表
            job_id: 任务 ID（Step 2 用于追踪）

        Returns:
            纠错后的句子列表
        """
        if not self.cfg.correction_enabled:
            logger.info(
                "Stage7.5 skipped: correction_enabled=false (%d sentences)",
                len(sentences),
            )
            return sentences

        return self._correct(sentences)

    # ================================================================
    # Step 2: Full correction
    # ================================================================

    def _correct(self, sentences: list[Sentence]) -> list[Sentence]:
        """LLM 纠错流程"""
        if not sentences:
            return sentences

        batch_size = self.cfg.correction_batch_size

        # 分批处理（避免 prompt 过长）
        result = []
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i : i + batch_size]
            corrected_batch = self._correct_batch(batch)
            result.extend(corrected_batch)

        total_fixed = sum(1 for s in result if s.text_original and s.text_original != s.text)
        logger.info(
            "Stage7.5 correction complete: %d sentences, %d fixed",
            len(result),
            total_fixed,
        )
        return result

    def _correct_batch(self, batch: list[Sentence]) -> list[Sentence]:
        """
        对一批句子进行 LLM 纠错。

        Prompt（v5 §7.1）：
        - 修正同音字错误
        - 保护白名单术语
        - 口语顺滑（去除重复词、填充词）
        - 严格禁止改变原意、增删信息
        """

        # 构建 prompt
        def _text(sent):
            return sent["text"] if isinstance(sent, dict) else sent.text

        sentences_text = "\n".join(f"[{i}] {_text(sent)}" for i, sent in enumerate(batch))

        protected_terms = self.cfg.protected_terms
        protected_str = "、".join(protected_terms) if protected_terms else "（无）"

        prompt = load_prompt(
            "user_correction_batch",
            protected_str=protected_str,
            sentences_text=sentences_text,
        )

        # 调用 LLM（使用纠错专用参数）
        _model = getattr(self.cfg, "correction_model_name", "") or self.cfg.model_name
        temperature = getattr(self.cfg, "correction_temperature", 0.1)
        max_tokens = getattr(self.cfg, "correction_max_tokens", 4096)

        response = self.llm.chat(
            prompt=prompt,
            system_prompt=load_prompt("system_common"),
            temperature=temperature,
            max_tokens=max_tokens,
        )

        if not response:
            logger.warning("Stage7.5: LLM returned empty response, keeping original")
            return self._apply_default(batch)

        # 解析 JSON
        corrections = self._parse_corrections(response)

        # 应用纠错
        return self._apply_corrections(batch, corrections)

    def _parse_corrections(self, response: str) -> dict[int, dict]:
        """
        解析 LLM 返回的 JSON 数组。

        容错处理（按优先级）：
        1. 尝试直接解析
        2. 尝试提取 JSON 代码块（```json ... ```）
        3. 剥离 thinking text 后尝试找到 JSON 代码块
        4. 尝试找到第一个 [ 和最后一个 ]（兼容 thinking text 中的 {}）
        5. 尝试找到第一个 { 和最后一个 }
        """
        # 尝试直接解析
        try:
            data = json.loads(response)
            if isinstance(data, list):
                return {c["index"]: c for c in data}
        except (json.JSONDecodeError, KeyError):
            pass

        # 尝试提取 JSON 代码块
        json_match = re.search(
            r"```(?:json)?\s*\n?(.*?)\n?```",
            response,
            re.DOTALL,
        )
        if json_match:
            try:
                data = json.loads(json_match.group(1).strip())
                if isinstance(data, list):
                    return {c["index"]: c for c in data}
            except json.JSONDecodeError:
                pass

        # 剥离 thinking/analysis 文本（常见 LLM thinking markers）
        cleaned = self._strip_thinking_text(response)

        # 在清理后的文本中尝试提取 JSON 代码块
        if cleaned != response:
            json_match2 = re.search(
                r"```(?:json)?\s*\n?(.*?)\n?```",
                cleaned,
                re.DOTALL,
            )
            if json_match2:
                try:
                    data = json.loads(json_match2.group(1).strip())
                    if isinstance(data, list):
                        return {c["index"]: c for c in data}
                except json.JSONDecodeError:
                    pass

        # 尝试找到第一个 [ 和最后一个 ]（优先于 {}，兼容 thinking text 中的 {}）
        bracket_start = cleaned.find("[")
        bracket_end = cleaned.rfind("]")
        if bracket_start != -1 and bracket_end != -1 and bracket_end > bracket_start:
            try:
                data = json.loads(cleaned[bracket_start : bracket_end + 1])
                if isinstance(data, list):
                    return {c["index"]: c for c in data}
            except json.JSONDecodeError:
                pass

        # 尝试找到第一个 { 和最后一个 }
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                data = json.loads(cleaned[start : end + 1])
                if isinstance(data, list):
                    return {c["index"]: c for c in data}
            except json.JSONDecodeError:
                pass

        logger.error("Stage7.5: failed to parse LLM response: %s", response[:200])
        return {}

    @staticmethod
    def _strip_thinking_text(response: str) -> str:
        """
        剥离 LLM thinking/analysis 文本，保留结构化输出。

        常见 thinking markers：
        - "Here's a thinking process:"
        - "Thinking process:"
        - "分析过程："
        - "思考过程："
        - "<thinking>...</thinking>"
        - 连续多行纯文本后出现 "---" 分隔线

        Args:
            response: LLM 原始响应

        Returns:
            剥离 thinking text 后的文本
        """
        # 1. 移除 <thinking>...</thinking> 标签
        thinking_tag = re.search(
            r"<thinking>.*?</thinking>\s*",
            response,
            re.DOTALL,
        )
        if thinking_tag:
            return response[thinking_tag.end() :]

        # 2. 匹配常见 thinking 引导语 + 分隔线
        #    例如: "Here's a thinking process:\n...\n---\n[JSON]"
        separator_match = re.search(
            r"(?:Here'?s\s+(?:a\s+)?(?:thinking|analysis|thought)\s*(?:process)?:|"
            r"思考过程[：:]|分析过程[：:]|思路[：:])\s*\n.*?"
            r"(?:^[-=]{3,}$|^\.\.\.$)\s*\n",
            response,
            re.MULTILINE | re.DOTALL,
        )
        if separator_match:
            candidate = response[separator_match.end() :]
            # 验证分隔线后确实有 JSON 内容
            if candidate.lstrip().startswith(("[{", "``")):
                return candidate

        # 3. 匹配 "Here's thinking:" 后紧跟纯文本块，然后出现 JSON 数组
        #    使用启发式：找到第一个 [ 出现在 "---" 或 "---" 风格分隔线之后
        dash_sep = re.search(r"^[-=]{3,}\s*$", response, re.MULTILINE)
        if dash_sep:
            after_dash = response[dash_sep.end() :].lstrip()
            if after_dash.startswith(("[", "```")):
                return after_dash

        # 4. 未识别到 thinking text，返回原文
        return response

    def _apply_corrections(
        self,
        batch: list,
        corrections: dict[int, dict],
    ) -> list:
        """
        应用纠错结果（v5 §7.2）。

        对每个句子：
        - 如果有修正：设置 text_original, text, correction_reason
        - 如果无需修正：设置 text_original = text, reason = ""
        """
        for i, sent in enumerate(batch):
            is_dict = isinstance(sent, dict)

            # 始终记录原文
            orig_text = sent["text"] if is_dict else sent.text
            sent["text_original"] if is_dict else setattr(sent, "text_original", orig_text)

            if i in corrections:
                corrected = corrections[i].get("corrected", orig_text)
                reason = corrections[i].get("reason", "")
                if is_dict:
                    sent["text"] = corrected
                    sent["correction_reason"] = reason
                else:
                    sent.text = corrected
                    sent.correction_reason = reason
                if corrected != orig_text:
                    logger.debug(
                        "Stage7.5: [%d] '%s' -> '%s' (%s)",
                        i,
                        orig_text,
                        corrected,
                        reason,
                    )
            else:
                if is_dict:
                    sent["correction_reason"] = ""
                else:
                    sent.correction_reason = ""

        return batch

    def _apply_default(
        self,
        batch: list,
    ) -> list:
        """LLM 失败时的默认处理：保留原文"""
        for sent in batch:
            is_dict = isinstance(sent, dict)
            orig_text = sent["text"] if is_dict else sent.text
            if is_dict:
                sent["text_original"] = orig_text
                sent["correction_reason"] = ""
            else:
                sent.text_original = orig_text
                sent.correction_reason = ""
        return batch
