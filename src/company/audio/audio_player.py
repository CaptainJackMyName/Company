from __future__ import annotations

import logging
from queue import Empty, Queue
from threading import Event
from typing import Any

import numpy as np
import sounddevice as sd

from company.pipeline.messages import AUDIO_RESPONSE_DONE, PIPELINE_END

logger = logging.getLogger(__name__)


class AudioPlayer:
    """扬声器播放：消费 TTS 产出的 PCM 音频块（24kHz / int16 / 单声道）。

    - 收到首个音频块时置位 ``speaking`` 事件（UI 切换到 speak 视频）；
    - 收到 ``AUDIO_RESPONSE_DONE`` 时：等待底层音频缓冲区排空后，
      再清除 ``speaking`` 并重新置位 ``should_listen``，恢复监听。
      这样可以避免视频过早切回 idle、以及扬声器残留音频被麦克风回灌。
    """

    def __init__(
        self,
        stop_event: Event,
        input_queue: Queue,
        should_listen: Event,
        speaking: Event,
        sample_rate: int = 24000,
    ) -> None:
        self.stop_event = stop_event
        self.input_queue = input_queue
        self.should_listen = should_listen
        self.speaking = speaking
        self.sample_rate = sample_rate

    def run(self) -> None:
        logger.info("音频播放器已启动 (%dHz)", self.sample_rate)
        with sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="int16") as stream:
            while not self.stop_event.is_set():
                try:
                    item: Any = self.input_queue.get(timeout=0.1)
                except Empty:
                    continue

                if item is PIPELINE_END:
                    logger.info("[AudioPlayer] 收到 PIPELINE_END，退出")
                    break

                if item is AUDIO_RESPONSE_DONE:
                    logger.info("[AudioPlayer] 收到 AUDIO_RESPONSE_DONE，等待排空后恢复监听")
                    # 等待底层音频缓冲区排空，确保扬声器播放完毕
                    # 再清除 speaking 事件，避免视频过早切换
                    try:
                        sd.sleep(100)  # 给硬件一点时间处理最后的音频
                    except Exception:
                        pass
                    self.speaking.clear()
                    self.should_listen.set()
                    logger.info("[AudioPlayer] speaking 已清除，should_listen 已置位")
                    continue

                if isinstance(item, (bytes, bytearray)) and item:
                    if not self.speaking.is_set():
                        self.speaking.set()
                        logger.info("[AudioPlayer] 首个音频块 (%dB)，speaking 已置位", len(item))
                    pcm = np.frombuffer(bytes(item), dtype=np.int16)
                    logger.info("[AudioPlayer] 播放音频块 %d 采样点 (%.0fms)",
                                len(pcm), len(pcm) / self.sample_rate * 1000)
                    stream.write(pcm)
                else:
                    logger.info("[AudioPlayer] 收到非音频数据: type=%s", type(item).__name__)
