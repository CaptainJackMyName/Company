from __future__ import annotations

import base64
import json
import logging
from typing import Any, Iterator

from websockets.exceptions import ConnectionClosed
from websockets.sync.client import ClientConnection, connect

from company.base_handler import BaseHandler
from company.pipeline.messages import AUDIO_RESPONSE_DONE, END_OF_RESPONSE

logger = logging.getLogger(__name__)

STREAM_ENDPOINT = "/v1/audio/speech/stream"

# _drain_current_utterance 单次调用的最大等待时间（秒），
# 防止服务端异常不发送 session.done 导致 handler 线程永久阻塞。
_UTTERANCE_TIMEOUT_S = 30.0


def _to_ws_url(base_url: str) -> str:
    """把服务地址（http/https/ws/wss 均可）规范化为流式合成的 WebSocket URL。"""
    base_url = base_url.rstrip("/")
    if base_url.startswith("https://"):
        base_url = "wss://" + base_url[len("https://") :]
    elif base_url.startswith("http://"):
        base_url = "ws://" + base_url[len("http://") :]
    if not base_url.endswith(STREAM_ENDPOINT):
        base_url += STREAM_ENDPOINT
    return base_url


class QwenTTSHandler(BaseHandler[Any, Any]):
    """语音合成（TTS）：vllm-omni 部署的 Qwen3-TTS 流式语音合成（WebSocket）。

    输入为 LLM 产出的完整句子文本；每收到一句便发送 ``input.text`` +
    ``input.done`` 触发合成，并把服务端流式返回的 PCM 音频块
    （24kHz / int16 / 单声道）逐个产出给播放器。收到 ``END_OF_RESPONSE``
    时产出 ``AUDIO_RESPONSE_DONE``，表示本轮回复的音频全部送达。

    支持 WebSocket 断线自动重连，避免因连接意外断开导致后续句子
    全部静默丢弃。
    """

    def setup(
        self,
        url: str = "http://10.68.46.2:28091",
        model: str = "Qwen3-TTS-12Hz-1.7B-CustomVoice",
        voice: str = "Vivian",
        language: str = "Auto",
        task_type: str = "CustomVoice",
        speed: float = 1.0,
        connect_timeout_s: float = 10.0,
    ) -> None:
        self._base_url = url
        self._model = model
        self._voice = voice
        self._language = language
        self._task_type = task_type
        self._speed = speed
        self._connect_timeout_s = connect_timeout_s
        self.ws_url = _to_ws_url(url)
        self.ws: ClientConnection | None = None
        self._connect()

    def _connect(self) -> None:
        """建立（或重建）WebSocket 连接并发送 session.config。"""
        # 先尝试关闭旧连接
        if self.ws is not None:
            try:
                self.ws.close()
            except Exception:
                pass

        self.ws = connect(self.ws_url, open_timeout=self._connect_timeout_s)
        config = {
            "type": "session.config",
            "model": self._model,
            "voice": self._voice,
            "task_type": self._task_type,
            "language": self._language,
            "response_format": "pcm",
            "stream_audio": True,
            "speed": self._speed,
        }
        self.ws.send(json.dumps(config))
        logger.info(
            "Qwen TTS 会话已建立: %s (%s, voice=%s)",
            self.ws_url, self._model, self._voice,
        )

    def process(self, item: Any) -> Iterator[Any]:
        if item is END_OF_RESPONSE:
            logger.info("[TTS] 收到 END_OF_RESPONSE，产出 AUDIO_RESPONSE_DONE")
            yield AUDIO_RESPONSE_DONE
            return

        text = str(item).strip()
        if not text:
            logger.info("[TTS] 收到空文本，跳过")
            return

        logger.info("[TTS] 收到合成请求，文本: %s", text[:80])

        assert self.ws is not None, "TTS WebSocket 未初始化"

        # 发送合成请求，遇到任何 WebSocket 连接异常都尝试重连后重试一次
        for attempt in range(2):
            try:
                self.ws.send(json.dumps({"type": "input.text", "text": text}))
                self.ws.send(json.dumps({"type": "input.done"}))
                logger.info("[TTS] 已发送 input.text + input.done")
                break
            except ConnectionClosed as e:
                logger.warning(
                    "Qwen TTS 连接已关闭 (attempt %d/2): %s", attempt + 1, e,
                )
                if attempt == 0:
                    try:
                        self._connect()
                    except Exception as reconnect_err:
                        logger.error("Qwen TTS 重连失败: %s", reconnect_err)
                        return
                else:
                    logger.error("Qwen TTS 重试后仍失败，丢弃句子: %s", text[:50])
                    return
            except Exception as e:
                logger.error("Qwen TTS 发送请求异常: %s: %s", type(e).__name__, e)
                return

        logger.info("[TTS] 开始接收音频块...")
        chunk_count = 0
        for chunk in self._drain_current_utterance():
            chunk_count += 1
            if chunk_count == 1:
                logger.info("[TTS] 收到首个音频块 (%dB)，yield 到队列", len(chunk))
            yield chunk
        logger.info("[TTS] 本句音频接收完毕，共 %d 个音频块", chunk_count)

    def _drain_current_utterance(self) -> Iterator[bytes]:
        """产出本次 input.done 触发的所有音频块，直到 session.done 或超时。"""
        assert self.ws is not None, "TTS WebSocket 未初始化"
        import time
        started = time.monotonic()
        while not self.stop_event.is_set():
            # 超时保护：避免服务端异常不发送 session.done 导致永久阻塞
            if time.monotonic() - started > _UTTERANCE_TIMEOUT_S:
                logger.error(
                    "TTS _drain_current_utterance 超时 (%.0fs)，强制结束当前句子",
                    _UTTERANCE_TIMEOUT_S,
                )
                return

            try:
                message = self.ws.recv(timeout=0.1)
            except TimeoutError:
                continue
            except ConnectionClosed as e:
                logger.warning("TTS 接收音频时连接关闭: %s", e)
                return

            if isinstance(message, bytes):  # 二进制帧即 PCM 音频块
                logger.info("[TTS] 收到二进制音频块 (%dB)", len(message))
                yield message
                continue

            try:
                msg = json.loads(message)
            except json.JSONDecodeError:
                logger.warning("TTS 收到非 JSON 文本消息: %s", str(message)[:100])
                continue

            msg_type = msg.get("type")
            if msg_type == "audio.chunk":
                audio = base64.b64decode(msg["audio_b64"])
                if audio:  # 跳过纯时间戳的空音频尾帧
                    logger.info("[TTS] audio.chunk 解码后 %dB", len(audio))
                    yield audio
                else:
                    logger.info("[TTS] audio.chunk 为空尾帧，跳过")
            elif msg_type == "audio.start":
                logger.info("[TTS] audio.start: %s", msg.get("sentence_text", "")[:80])
            elif msg_type == "audio.done":
                if msg.get("error"):
                    logger.error("TTS 句子合成失败: %s", msg)
                else:
                    logger.info("[TTS] audio.done")
            elif msg_type == "session.done":
                logger.info("[TTS] session.done，本句结束")
                return
            elif msg_type == "error":
                logger.error("TTS 合成错误: %s", msg.get("message", msg))
                return
            else:
                logger.info("[TTS] 未知消息类型: %s", msg_type)

    def cleanup(self) -> None:
        logger.debug("Stopping QwenTTSHandler")
        try:
            if self.ws is not None:
                self.ws.send(json.dumps({"type": "session.close"}))
                self.ws.close()
        except Exception as e:
            logger.warning("关闭 Qwen TTS 会话失败: %s", e)
