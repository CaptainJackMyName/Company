from __future__ import annotations

import logging
import time

from pathlib import Path
from threading import Event
from collections.abc import Iterator

import numpy as np

from company.base_handler import BaseHandler
from company.pipeline.vad_iterator import OnnxVADIterator
from company.utils.audio import int2float

logger = logging.getLogger(__name__)


class VADHandler(BaseHandler[bytes, np.ndarray]):
    """语音活动检测。

    输入为 16kHz / int16 / 单声道 PCM 字节流，按 ``window_size_samples``
    （16kHz 下 512 样本 / 32ms）切窗送入 Silero VAD；检测到一段完整语音
    后以 float32 numpy 数组下交给 ASR，并清除 ``should_listen`` 事件，
    避免在 AI 回复期间继续采集环境音。

    算法规约与 ``speech_to_speech.VAD.vad_iterator.VADIterator`` 对齐：
      1. 概率超过 ``threshold`` 进入触发态；
      2. 触发后保留最近 ``speech_pad_ms`` 的预缓冲，吐出语音段首无遗漏；
      3. 低于 ``threshold - 0.15`` 持续 ``min_silence_ms`` 关闭当前段；
      4. 对过短的整段 / 活跃语音段直接丢弃，避免噪声或句中停顿误触发 ASR。
    """

    def setup(
        self,
        should_listen: Event,
        model_path: str | Path,
        threshold: float = 0.5,
        sample_rate: int = 16000,
        min_silence_ms: int = 500,
        min_speech_ms: int = 250,
        speech_pad_ms: int = 30,
    ) -> None:
        self.should_listen = should_listen
        self.sample_rate = sample_rate
        self.min_speech_ms = min_speech_ms
        self.iterator = OnnxVADIterator(
            model_path,
            threshold=threshold,
            sampling_rate=sample_rate,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        # 缓冲来自麦克风的 16-bit PCM 整数采样点，按窗口大小切片喂给 iterator。
        self._pending = np.empty(0, dtype=np.int16)
        self._last_monitor_log = 0.0
        logger.info(
            "VAD 模型加载完成: %s (阈值 %.2f, 最短静音 %dms, 最短语音 %dms, "
            "speech pad %dms, 窗口 %d 样本)",
            model_path, threshold, min_silence_ms, min_speech_ms,
            speech_pad_ms, self.iterator.window_size_samples,
        )

    _MONITOR_INTERVAL_S = 2.0

    def process(self, audio_chunk: bytes) -> Iterator[np.ndarray]:
        # 非监听状态下丢弃音频并清掉任何半残留的触发状态：
        # 等下次 should_listen 重新置位时就直接进入一个干净的 turn。
        if not self.should_listen.is_set():
            if self._pending.size or self.iterator.triggered:
                self._pending = np.empty(0, dtype=np.int16)
                self.iterator.reset_states()
            return

        pcm = np.frombuffer(audio_chunk, dtype=np.int16)
        if self._pending.size:
            self._pending = np.concatenate((self._pending, pcm))
        else:
            self._pending = pcm

        window = self.iterator.window_size_samples
        # 先收集本轮所有检测到的语音段，避免 yield 提前结束 generator
        # 导致 _pending 中剩余数据丢失。
        utterances: list[np.ndarray] = []
        while self._pending.size >= window:
            chunk = self._pending[:window]
            self._pending = self._pending[window:]
            utterance = self.iterator(int2float(chunk))
            self._log_monitor(chunk)
            if utterance is None:
                continue

            # 同时按"整段长度"和"活跃语音长度"做门限，避免长静音里夹一小段
            # 语音触发误识别；utterance 已包含 speech_pad 回填的预触发音频，
            # 所以这里只看 iterator 暴露的活跃样本数。
            total_ms = len(utterance) / self.sample_rate * 1000
            active_ms = (
                self.iterator.last_utterance_active_speech_samples
                / self.sample_rate
                * 1000
            )
            if total_ms < self.min_speech_ms or active_ms < self.min_speech_ms:
                logger.debug(
                    "VAD: 丢弃过短语音段 (总长 %.0fms, 活跃 %.0fms, 阈值 %dms)",
                    total_ms, active_ms, self.min_speech_ms,
                )
                continue

            logger.info(
                "检测到语音结束 (总长 %.0fms, 活跃 %.0fms), 暂停监听等待 AI 回复",
                total_ms, active_ms,
            )
            utterances.append(utterance)

        # 循环结束后统一 yield，确保所有数据都被处理
        for utterance in utterances:
            self.should_listen.clear()
            yield utterance

    def _log_monitor(self, chunk: np.ndarray) -> None:
        """周期性输出麦克风音量与 VAD 概率，便于排查“检测不到语音”问题。

        - RMS 接近 0：麦克风无信号输入（设备选错/被静音/采集线程异常）；
        - RMS 正常但概率始终远低于阈值：环境太安静或阈值偏高；
        - 概率超过阈值：应同步出现“检测到语音开始”的日志（首次触发时）。
        """
        now = time.monotonic()
        if now - self._last_monitor_log < self._MONITOR_INTERVAL_S:
            return
        self._last_monitor_log = now
        rms = float(np.sqrt(np.mean(int2float(chunk) ** 2)))
        logger.info(
            "VAD 监听中: 音量 RMS=%.4f, 语音概率=%.2f (阈值 %.2f)%s",
            rms,
            self.iterator.last_prob,
            self.iterator.threshold,
            ", 说话中..." if self.iterator.triggered else "",
        )

    def cleanup(self) -> None:
        """handler 线程退出时调用，释放 ONNX 会话并复位中间缓冲。"""
        try:
            self.iterator.cleanup()
        except Exception as e:  # 防御性：清理失败不应阻塞 pipeline 关闭
            logger.debug("VAD iterator cleanup 异常: %s", e)
        self._pending = np.empty(0, dtype=np.int16)
        logger.debug("Stopping VADHandler")

    @property
    def min_time_to_debug(self) -> float:
        return 0.00001
