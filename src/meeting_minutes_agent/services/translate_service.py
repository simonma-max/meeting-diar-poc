"""翻译服务：句级翻译，保留时间戳。

从 LLM 获取句级翻译结果，将翻译文本写入 Sentence.text，原文写入
Sentence.text_original，时间戳不变。
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

from meeting_minutes_agent.schemas import Sentence

logger = logging.getLogger(__name__)

# 翻译批量大小（硬编码，不暴露配置）
TRANSLATE_BATCH_SIZE = 10


def translate_batch(
    sentences: list[Sentence],
    source_language: str,
    target_language: str,
    llm_service,
    max_workers: int = 4,
    timeout_sec: int = 60,
) -> list[Sentence]:
    """批量翻译 sentences，保留时间戳。

    Args:
        sentences: Sentence 列表
        source_language: 源语言（如 ``"en"``）
        target_language: 目标语言（如 ``"zh"``）
        llm_service: LLM 服务实例（已有 ``chat()`` 方法）
        max_workers: 并发 LLM 调用数
        timeout_sec: 单块 LLM 调用超时（秒）

    Returns:
        Sentence 列表，``text`` 是翻译后，``text_original`` 是原文
    """
    if not sentences:
        return []

    logger.info(
        "翻译 %d 句：%s -> %s",
        len(sentences),
        source_language,
        target_language,
    )

    # 1. 分批
    batches = [sentences[i : i + TRANSLATE_BATCH_SIZE] for i in range(0, len(sentences), TRANSLATE_BATCH_SIZE)]

    # 2. 并发翻译
    translated_texts: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _translate_one_batch,
                batch,
                source_language,
                target_language,
                llm_service,
            ): (i, batch)
            for i, batch in enumerate(batches)
        }

        for future in as_completed(futures):
            batch_idx, batch = futures[future]
            start_idx = batch_idx * TRANSLATE_BATCH_SIZE
            try:
                batch_result = future.result(timeout=timeout_sec)
                for j, text in enumerate(batch_result):
                    translated_texts[start_idx + j] = text
            except Exception as e:
                logger.error("翻译批次 %d 失败：%s", batch_idx, e)
                # 失败时保留原文
                for j, s in enumerate(batch):
                    translated_texts[start_idx + j] = s.text or ""

    # 3. 应用翻译
    result = []
    for i, sent in enumerate(sentences):
        zh_text = translated_texts.get(i, sent.text)
        result.append(
            replace(
                sent,
                text=zh_text,
                text_original=sent.text,
            )
        )

    return result


def _translate_one_batch(
    batch: list[Sentence],
    source_language: str,
    target_language: str,
    llm_service,
) -> list[str]:
    """一批句子一次 LLM 调用。

    Args:
        batch: 待翻译的句子批次
        source_language: 源语言
        target_language: 目标语言
        llm_service: LLM 服务实例

    Returns:
        翻译后的文本列表（与 batch 一一对应）
    """
    from meeting_minutes_agent.prompts import load_prompt
    from meeting_minutes_agent.utils.json_extract import extract_json

    sentences_text = "\n".join(f"[{i}] {s.text}" for i, s in enumerate(batch))

    user_prompt = load_prompt(
        "user_translate_batch",
        target_language=target_language,
        sentences_text=sentences_text,
    )
    system_prompt = load_prompt("system_common")

    raw = llm_service.chat(
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.1,
    )

    data = extract_json(raw)
    if not isinstance(data, list):
        raise ValueError(f"期望 list，实际 {type(data)}")

    # 按 index 排序，补齐缺失
    result = [""] * len(batch)
    for item in data:
        idx = item.get("index")
        if idx is not None and 0 <= idx < len(batch):
            result[idx] = item.get("translation", "")

    # 缺失的用原文
    for i, text in enumerate(result):
        if not text:
            result[i] = batch[i].text or ""

    return result
