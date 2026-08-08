from __future__ import annotations

import io
import logging
import wave
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any

import numpy as np
import sounddevice as sd

from company.pipeline.flashhead_client import stream_lipsync_frames
from company.pipeline.messages import (
    AUDIO_RESPONSE_DONE,
    PIPELINE_END,
    VIDEO_STREAM_END,
    VIDEO_STREAM_START,
)

logger = logging.getLogger(__name__)


class AudioPlayer:
    """消费 TTS 产出的 PCM 音频块（24kHz / int16 / 单声道），驱动口型对齐视频播放。

    工作流程（每轮回复）：

    1. 缓存本轮所有音频块（期间置位 ``speaking``，屏蔽麦克风防回灌）；
    2. 收到 ``AUDIO_RESPONSE_DONE`` 后，把完整音频封装为 WAV，与条件图片
       一起 POST 给 SoulX-FlashHead 的 ``/generate/stream`` 接口；
    3. 将返回的 MJPEG 视频帧（以 ``VIDEO_STREAM_START`` / ``VIDEO_STREAM_END``
       包裹）推入 ``frame_queue`` 供 VideoPlayer 逐帧显示；
    4. 首帧到达时同步开始播放本轮音频——服务端按 tgt_fps 限速推帧，
       音视频共用首帧时间轴，天然保持同步；
    5. 视频流与音频均播放完毕后，清除 ``speaking``、置位 ``should_listen``，
       VideoPlayer 切回 idle 循环，VAD 恢复监听。

    若 FlashHead 服务不可用，回退为直接播放音频（VideoPlayer 按旧的
    ``speaking`` 事件逻辑切换 speak / idle 视频）。
    """

    def __init__(
        self,
        stop_event: Event,
        input_queue: Queue,
        frame_queue: Queue,
        should_listen: Event,
        speaking: Event,
        sample_rate: int = 24000,
        flashhead_url: str = "http://127.0.0.1:8100",
        flashhead_image: str | Path = "",
        flashhead_seed: int = 9999,
        flashhead_use_face_crop: bool = False,
        flashhead_connect_timeout_s: float = 10.0,
        flashhead_read_timeout_s: float = 180.0,
    ) -> None:
        self.stop_event = stop_event
        self.input_queue = input_queue
        self.frame_queue = frame_queue
        self.should_listen = should_listen
        self.speaking = speaking
        self.sample_rate = sample_rate
        self.flashhead_url = flashhead_url
        self.flashhead_image = Path(flashhead_image)
        self.flashhead_seed = flashhead_seed
        self.flashhead_use_face_crop = flashhead_use_face_crop
        self.flashhead_connect_timeout_s = flashhead_connect_timeout_s
        self.flashhead_read_timeout_s = flashhead_read_timeout_s

    def run(self) -> None:
        logger.info("音频播放器已启动 (%dHz)", self.sample_rate)
        with sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="int16") as stream:
            pending = bytearray()  # 本轮回复的 PCM 缓存
            while not self.stop_event.is_set():
                try:
                    item: Any = self.input_queue.get(timeout=0.1)
                except Empty:
                    continue

                if item is PIPELINE_END:
                    logger.info("[AudioPlayer] 收到 PIPELINE_END，退出")
                    break

                if item is AUDIO_RESPONSE_DONE:
                    pcm = bytes(pending)
                    pending.clear()
                    if pcm:
                        self._play_response(pcm, stream)
                    else:
                        logger.warning("[AudioPlayer] 收到 AUDIO_RESPONSE_DONE 但无音频数据")
                        self.speaking.clear()
                        self.should_listen.set()
                    continue

                if isinstance(item, (bytes, bytearray)) and item:
                    if not self.speaking.is_set():
                        self.speaking.set()
                        logger.info("[AudioPlayer] 首个音频块 (%dB)，speaking 已置位", len(item))
                    pending.extend(item)
                else:
                    logger.info("[AudioPlayer] 收到非音频数据: type=%s", type(item).__name__)

    # ------------------------------------------------------------------ 内部

    def _play_response(self, pcm: bytes, stream: sd.OutputStream) -> None:
        """把一整轮回复的音频发给 FlashHead 生成口型视频，并同步播放音视频。"""
        duration_s = len(pcm) / 2 / self.sample_rate
        logger.info("[AudioPlayer] 本轮音频 %.1fs，请求 FlashHead 生成口型视频", duration_s)

        first_frame = Event()  # 首帧到达 = 音视频共同的时间轴零点
        audio_thread = Thread(
            target=self._play_audio_synced,
            args=(stream, pcm, first_frame),
            daemon=True,
        )
        streaming = False
        try:
            audio_thread.start()
            frame_count = 0
            for jpeg in stream_lipsync_frames(
                self.flashhead_url,
                self.flashhead_image,
                self._to_wav(pcm),
                seed=self.flashhead_seed,
                use_face_crop=self.flashhead_use_face_crop,
                stop_event=self.stop_event,
                connect_timeout_s=self.flashhead_connect_timeout_s,
                read_timeout_s=self.flashhead_read_timeout_s,
            ):
                if frame_count == 0:
                    streaming = True
                    self.frame_queue.put(VIDEO_STREAM_START)
                    first_frame.set()  # 首帧到达，音频从此刻同步播放
                    logger.info("[FlashHead] 首帧到达，音视频同步开始")
                frame_count += 1
                self.frame_queue.put(jpeg)
            if not streaming:
                logger.warning("[FlashHead] 未收到任何视频帧，直接播放音频")
                first_frame.set()
        except Exception as e:
            logger.error("[FlashHead] 视频生成失败: %s，回退为仅播放音频", e)
            first_frame.set()  # 释放音频线程，立即播放
        finally:
            # 等待音频播完再恢复监听，避免视频过早切回 idle、扬声器余音回灌
            join_timeout = 2.0 if self.stop_event.is_set() else duration_s + 10.0
            audio_thread.join(timeout=join_timeout)
            self.speaking.clear()
            self.should_listen.set()
            if streaming:
                self.frame_queue.put(VIDEO_STREAM_END)
            logger.info("[AudioPlayer] 播放结束，speaking 已清除，should_listen 已置位")

    def _play_audio_synced(self, stream: sd.OutputStream, pcm: bytes, first_frame: Event) -> None:
        """等待首帧信号后一次性写出整段 PCM（阻塞至播放完毕）。"""
        # 超时兜底：异常路径若未置位事件，避免线程永久悬挂
        if not first_frame.wait(timeout=self.flashhead_connect_timeout_s
                                + self.flashhead_read_timeout_s + 30.0):
            logger.warning("[AudioPlayer] 等待首帧超时，放弃播放本轮音频")
            return
        try:
            stream.write(np.frombuffer(pcm, dtype=np.int16))
        except Exception as e:
            logger.warning("[AudioPlayer] 音频播放中断: %s", e)

    def _to_wav(self, pcm: bytes) -> bytes:
        """把 16bit 单声道 PCM 封装为 WAV 字节（FlashHead 接口要求文件格式）。"""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm)
        return buf.getvalue()
