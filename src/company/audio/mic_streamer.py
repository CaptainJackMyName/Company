from __future__ import annotations

import logging
import time
from queue import Queue
from threading import Event

import sounddevice as sd

from company.utils.audio import MicResampler

logger = logging.getLogger(__name__)


class MicStreamer:
    """麦克风采集：以设备原生参数（如 48kHz / 双声道）采集，实时重采样为
    16kHz / int16 / 单声道后，按 32ms（512 采样点）块入队。

    仅在 ``should_listen`` 置位且未在播放 AI 语音（``speaking`` 未置位）时
    才把音频块放入队列，避免扬声器播放的 TTS 声音回灌进识别管线。
    """

    def __init__(
        self,
        stop_event: Event,
        output_queue: Queue,
        should_listen: Event,
        speaking: Event,
        sample_rate: int = 16000,
        chunk_size: int = 512,
        mic_sample_rate: int | None = None,
        mic_channels: int = 1,
    ) -> None:
        self.stop_event = stop_event
        self.output_queue = output_queue
        self.should_listen = should_listen
        self.speaking = speaking
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.mic_sample_rate = mic_sample_rate or sample_rate
        self.mic_channels = mic_channels
        self.resampler = (
            MicResampler(self.mic_sample_rate, sample_rate)
            if (self.mic_sample_rate, self.mic_channels) != (sample_rate, 1)
            else None
        )
        # 输入块大小与输出块按采样率对齐：48kHz 下 1536 采样点 -> 16kHz 下 512 采样点
        self.blocksize = chunk_size * self.mic_sample_rate // sample_rate
        self._first_block_logged = False
        self._last_drop_log = 0.0

    def run(self) -> None:
        def callback(indata, frames, time_info, status):
            if status:
                logger.warning("音频输入状态异常: %s", status)
            if self.stop_event.is_set():
                return
            if not self.should_listen.is_set() or self.speaking.is_set():
                now = time.monotonic()
                if now - self._last_drop_log >= 5.0:
                    self._last_drop_log = now
                    logger.warning(
                        "麦克风音频被丢弃: should_listen=%s, speaking=%s",
                        self.should_listen.is_set(),
                        self.speaking.is_set(),
                    )
                return
            pcm = indata.copy() if self.resampler is None else self.resampler(indata)
            self.output_queue.put(pcm.tobytes())
            if not self._first_block_logged:
                self._first_block_logged = True
                logger.info("麦克风首个音频块已入队，采集链路正常")

        if self.resampler is not None:
            logger.info(
                "麦克风采集已启动 (设备 %dHz/%dch -> %dHz 单声道, 输入块=%d)",
                self.mic_sample_rate, self.mic_channels, self.sample_rate, self.blocksize,
            )
        else:
            logger.info("麦克风采集已启动 (%dHz, chunk=%d)", self.sample_rate, self.chunk_size)
        with sd.InputStream(
            samplerate=self.mic_sample_rate,
            channels=self.mic_channels,
            dtype="int16",
            blocksize=self.blocksize,
            callback=callback,
        ):
            while not self.stop_event.is_set():
                time.sleep(0.05)
        logger.debug("MicStreamer stopped")
