"""LLM 服务封装（OpenAI 兼容 API）

基于 llama.cpp server / Ollama / OpenAI 等 OpenAI 兼容接口。
参考实现：temp/test_llm_correction.py
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


class LLMService:
    """LLM 服务封装（OpenAI 兼容 API）"""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str = "not-needed",
        timeout_sec: int = 120,
        max_retries: int = 1,
    ):
        """
        Args:
            base_url: API 基础地址（如 http://localhost:18081/v1）
            model_name: 模型名称
            api_key: API Key（llama.cpp server 可传 "not-needed"）
            timeout_sec: 单请求超时秒数（含思考时间）
            max_retries: 失败重试次数（默认 1，避免长时间挂起）
        """
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._api_key = api_key
        self._timeout_sec = timeout_sec
        self._max_retries = max_retries
        self._client = None
        logger.info(
            "LLMService init: url=%s, model=%s, timeout=%ds, max_retries=%d",
            base_url,
            model_name,
            timeout_sec,
            max_retries,
        )

    def _get_client(self):
        """懒加载 OpenAI 客户端

        注意：httpx（OpenAI client 底层）与 llama.cpp server 存在
        HTTP/2 兼容性问题，会导致 ConnectError。
        通过传入自定义 httpx.Client 禁用 HTTP/2 来解决。

        重试策略：
        - max_retries=1 防止 LLM 服务不可用时无限挂起
        - timeout_sec 控制单请求超时（含 thinking 时间）
        """
        if self._client is None:
            import httpx
            from openai import OpenAI

            httpx_client = httpx.Client(
                http1=True,
                http2=False,
                timeout=httpx.Timeout(self._timeout_sec, connect=10.0),
                trust_env=False,  # 避免 Windows 系统代理设置干扰
            )
            self._client = OpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                http_client=httpx_client,  # type: ignore[reportArgumentType]
                max_retries=self._max_retries,
            )
        return self._client

    def chat(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        """
        发送聊天请求，返回 LLM 响应文本。

        Args:
            prompt: 用户消息内容
            system_prompt: 系统提示（可选）
            temperature: 温度参数
            max_tokens: 最大生成 token 数

        Returns:
            LLM 响应文本
        """
        client = self._get_client()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            message = response.choices[0].message
            # llama.cpp 思考模型（thinking model）将全部输出放在 reasoning_content 中，
            # content 字段为空。普通模型的输出在 content 中。
            text = message.content or ""
            if not text:
                reasoning = getattr(message, "reasoning_content", None) or ""
                text = reasoning.strip() if reasoning else ""
            logger.debug("LLM chat response: %d chars", len(text))
            return text
        except Exception as e:
            logger.error("LLM chat failed: %s", e)
            return ""

    def chat_json(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 4096,
    ) -> dict:
        """
        发送请求并解析 JSON 响应。

        Args:
            prompt: 用户消息内容
            system_prompt: 系统提示（可选）
            temperature: 温度参数（JSON 模式建议低温度）
            max_tokens: 最大生成 token 数

        Returns:
            解析后的 dict，失败时返回空 dict
        """
        text = self.chat(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if not text:
            logger.error("LLM chat_json: empty response")
            return {}

        import json

        try:
            # 先尝试直接解析
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 尝试提取 JSON 代码块
        json_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # 尝试找到第一个 { 和最后一个 }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError as e:
                logger.error("LLM chat_json: failed to extract JSON: %s", e)

        logger.error("LLM chat_json: could not parse JSON from response: %s", text[:200])
        return {}
