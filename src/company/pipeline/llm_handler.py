from __future__ import annotations

import logging
import re
from typing import Any, Iterator

from openai import OpenAI
from rich.console import Console

from company.base_handler import BaseHandler
from company.pipeline.messages import END_OF_RESPONSE

console = Console()
logger = logging.getLogger(__name__)

# 中英文句末标点，用于把流式文本切分成完整句子，尽快送交 TTS
_SENTENCE_END_RE = re.compile(r"[。！？!?；;…~]+")


def split_complete_sentences(text: str) -> tuple[list[str], str]:
    """把流式累积的文本切分为（完整句子列表, 剩余片段）。"""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(text):
        sentence = text[start : match.end()].strip()
        if sentence:
            sentences.append(sentence)
        start = match.end()
    return sentences, text[start:]


class OpenAILLMHandler(BaseHandler[str, Any]):
    """大语言模型：调用远程 OpenAI 兼容接口（chat.completions），流式输出。

    输入为 ASR 识别出的用户文本；流式生成回复并按完整句子逐个产出，
    一轮回复结束后产出 ``END_OF_RESPONSE`` 哨兵，供下游 TTS 对齐轮次。
    对话历史按 ``chat_size`` 条用户消息为上限进行截断。
    """

    def setup(
        self,
        base_url: str,
        api_key: str,
        model: str,
        system_prompt: str = "",
        chat_size: int = 20,
        temperature: float = 0.7,
        request_timeout_s: float = 60.0,
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=request_timeout_s)
        self.model = model
        self.system_prompt = system_prompt
        self.chat_size = chat_size
        self.temperature = temperature
        self.history: list[dict[str, str]] = []
        logger.info("LLM 已配置: %s (%s)", model, base_url)

    def _build_messages(self) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(self.history)
        return messages

    def _trim_history(self) -> None:
        # 每条用户消息对应一轮（user + assistant），超出上限时丢弃最早的轮次
        max_messages = self.chat_size * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def process(self, text: str) -> Iterator[Any]:
        self.history.append({"role": "user", "content": text})
        messages = self._build_messages()
        # 把即将送入大模型的全量消息（system + 历史 + 本轮 user）打到日志里，
        # 便于排查提示词拼接、上下文截断和角色错乱等问题；终端仅保留 user 行。
        logger.info("LLM 请求消息 (共 %d 条): %s", len(messages), messages)

        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                stream=True,
            )
        except Exception as e:
            self.history.pop()  # 请求失败，回滚本轮用户消息
            logger.error("LLM 请求失败: %s: %s", type(e).__name__, e)
            console.print("[red]AI 接口暂时不可用，请稍后再试。")
            yield END_OF_RESPONSE
            return

        full_reply: list[str] = []
        buffer = ""
        try:
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if not delta:
                    continue
                full_reply.append(delta)
                buffer += delta
                sentences, buffer = split_complete_sentences(buffer)
                for sentence in sentences:
                    yield sentence
        except Exception as e:
            logger.error("LLM 流式生成中断: %s: %s", type(e).__name__, e)
        finally:
            stream.close()

        # 流结束后把残余文本（最后一句）送出
        remainder = buffer.strip()
        if remainder:
            yield remainder

        reply = "".join(full_reply).strip()
        if reply:
            logger.info("LLM 完整回复: %s", reply)
            console.print(f"[bold green]AI: {reply}")
            self.history.append({"role": "assistant", "content": reply})
            self._trim_history()
        else:
            logger.warning("LLM 本轮未返回任何文本，已回滚本轮用户消息")
            self.history.pop()  # 空回复，回滚本轮用户消息

        yield END_OF_RESPONSE

    @property
    def timing_log_level(self) -> int:
        return logging.INFO
